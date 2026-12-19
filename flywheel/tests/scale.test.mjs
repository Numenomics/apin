import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import { describe, it } from "node:test";

import { ARENAS, HARDWARE_PROFILES } from "../src/config.ts";
import { ADMIN_KEY, makeEnv, reqJson } from "./helpers.mjs";

function seedMany(sqlite, count) {
  const stmt = sqlite.prepare(
    `INSERT INTO submissions (
       id, arena, output_contract, access_contract, workload, hardware_profile, suite, release_id,
       method, method_family, role, language, method_summary, delta_summary, decision,
       author, author_tier, claimed_primary_score, primary_score, s_exploratory, s_standard, s_precision,
       score_se, wall_s_median, state, verified_by, verified_at, frontier_step, created_at, updated_at
     ) VALUES (?, ?, ?, ?, ?, ?, ?, 'v3-arena-v1', ?, ?, 'contender', 'Python', ?, ?, 'keep',
       ?, 'contributor', ?, ?, ?, ?, ?, 0.02, ?, 'verified', 'verifier', ?, ?, ?, ?)`
  );
  sqlite.exec("BEGIN");
  for (let i = 0; i < count; i += 1) {
    const arena = ARENAS[i % ARENAS.length];
    const profile = HARDWARE_PROFILES[Math.floor(i / ARENAS.length) % HARDWARE_PROFILES.length];
    const suite = arena === "amortized" ? "pfn_ppd" : arena === "sbi" ? "sbi_lighthouse" : "frontier";
    const output = "distribution";
    const workload = arena === "amortized" || arena === "sbi" ? "repeated(1000)" : "single";
    const score = arena === "amortized" || arena === "sbi" ? Number((1.0 - (i % 50) * 0.015).toFixed(4)) : Number(((i % 100) / 100).toFixed(3));
    const ts = new Date(Date.UTC(2026, 0, 1) + i * 1000).toISOString();
    stmt.run(
      `scale:${i}`,
      arena,
      output,
      arena === "sbi" ? "simulator" : "blackbox",
      workload,
      profile,
      suite,
      `method_${i % 25}`,
      `family_${i % 25}`,
      `Standalone elevator pitch for method_${i % 25} on ${arena}/${suite}.`,
      `Incremental improvement #${i} tuning step size.`,
      `author_${i % 40}`,
      score,
      score,
      arena === "amortized" || arena === "sbi" ? null : score,
      arena === "amortized" || arena === "sbi" ? null : score,
      arena === "amortized" || arena === "sbi" ? null : score * 0.5,
      0.01 + (i % 50) * 0.005,
      ts,
      i % 100 === 0 ? 1 : 0,
      ts,
      ts
    );
  }
  sqlite.exec("COMMIT");
}

async function measureMs(fn) {
  const t0 = performance.now();
  const res = await fn();
  return { ms: performance.now() - t0, res };
}

describe("Flywheel v3 bounded-read scale check (5,000 submissions)", () => {
  it("keeps overview, leaderboard, progression, pareto, yardstick-fidelity, and search fast at 5,000 rows", async () => {
    const { env, sqlite } = makeEnv({ apiKey: ADMIN_KEY });
    seedMany(sqlite, 5000);

    const checks = [
      ["/api/health", () => reqJson(env, "GET", "/api/health")],
      ["/api/overview", () => reqJson(env, "GET", "/api/overview")],
      ["/api/leaderboard (exact view)", () => reqJson(env, "GET", "/api/leaderboard?arena=posterior&profile=cpu-1&suite=frontier&limit=50")],
      ["/api/progression", () => reqJson(env, "GET", "/api/progression?arena=posterior&profile=cpu-1&suite=frontier&limit=200")],
      ["/api/submissions", () => reqJson(env, "GET", "/api/submissions?arena=posterior&limit=50")],
      ["/api/pareto", () => reqJson(env, "GET", "/api/pareto?arena=posterior&profile=cpu-1&suite=frontier")],
      ["/api/yardstick-fidelity", () => reqJson(env, "GET", "/api/yardstick-fidelity?arena=posterior&profile=cpu-1&suite=frontier")],
      ["/api/search", () => reqJson(env, "GET", "/api/search?q=elevator&arena=posterior")],
      ["/api/featured", () => reqJson(env, "GET", "/api/featured")],
      ["/api/contributors", () => reqJson(env, "GET", "/api/contributors?arena=posterior")],
      ["/api/pick-task", () => reqJson(env, "GET", "/api/pick-task?arena=posterior&profile=cpu-1")],
      ["/api/verify/queue (all suites)", () => reqJson(env, "GET", "/api/verify/queue?arena=posterior&profile=cpu-1&status=open&limit=100")],
      ["/api/verify/queue (exact suite)", () => reqJson(env, "GET", "/api/verify/queue?arena=posterior&profile=cpu-1&suite=frontier&status=open&limit=100")],
      ["/api/check-frontier (default)", () => reqJson(env, "GET", "/api/check-frontier?arena=posterior&profile=cpu-1&suite=frontier")],
      ["/api/check-frontier (include_ledger=1)", () => reqJson(env, "GET", "/api/check-frontier?arena=posterior&profile=cpu-1&suite=frontier&include_ledger=1")],
      ["/api/sample-parents", () => reqJson(env, "GET", "/api/sample-parents?arena=posterior&profile=cpu-1&suite=frontier&seed=scale")],
    ];

    for (const [label, run] of checks) {
      const { ms, res } = await measureMs(run);
      assert.equal(res.status, 200, `${label} failed with ${res.status}: ${JSON.stringify(res.json)}`);
      assert.ok(ms < 250, `${label} took ${ms.toFixed(1)} ms (expected < 250 ms)`);
    }

    // Empty verify_queue polls must drive from idx_verify_queue_open, never scanning submissions.
    for (const [sql, params] of [
      [
        `EXPLAIN QUERY PLAN
         SELECT q.submission_id FROM verify_queue q JOIN submissions s ON s.id = q.submission_id
         WHERE q.status IN (?, ?) AND s.state NOT IN ('verified', 'retracted')
           AND s.decision <> 'exploratory' AND q.arena = ? AND q.hardware_profile = ? AND q.suite = ?
         ORDER BY COALESCE(s.claimed_paired_log_ratio_ci_lo, -1e9) DESC, q.created_at ASC LIMIT 100`,
        ["queued", "leased", "posterior", "cpu-1", "frontier"],
      ],
      [
        `EXPLAIN QUERY PLAN
         SELECT q.submission_id FROM verify_queue q JOIN submissions s ON s.id = q.submission_id
         WHERE q.status IN (?, ?) AND s.state NOT IN ('verified', 'retracted')
           AND s.decision <> 'exploratory' AND q.arena = ? AND q.hardware_profile = ?
         ORDER BY COALESCE(s.claimed_paired_log_ratio_ci_lo, -1e9) DESC, q.created_at ASC LIMIT 100`,
        ["queued", "leased", "posterior", "cpu-1"],
      ],
    ]) {
      const plan = sqlite.prepare(sql).all(...params);
      const firstStep = String(plan[0]?.detail ?? "");
      assert.match(firstStep, /SEARCH q USING INDEX idx_verify_queue_open/, `unexpected plan: ${JSON.stringify(plan)}`);
    }

    const attPlan = sqlite
      .prepare("EXPLAIN QUERY PLAN SELECT parent_id, pod_id FROM attempts WHERE arena = ? AND outcome = 'working' AND parent_id = ?")
      .all("posterior", "sub:1");
    assert.match(
      String(attPlan[0]?.detail ?? ""),
      /SEARCH attempts USING INDEX idx_attempts_parent_working/,
      `unexpected attempts plan: ${JSON.stringify(attPlan)}`
    );
  });
});
