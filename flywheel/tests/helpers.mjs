import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { AsyncLocalStorage } from "node:async_hooks";
import { DatabaseSync } from "node:sqlite";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import { handleRequest, REAL_GATE } from "../src/index.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SCHEMA_SQL = fs.readFileSync(path.resolve(__dirname, "../schema.sql"), "utf8");
const MIGRATIONS_DIR = path.resolve(__dirname, "../migrations");
const MIGRATIONS_SQL = fs
  .readdirSync(MIGRATIONS_DIR)
  .filter((f) => f.endsWith(".sql"))
  .sort()
  .map((f) => fs.readFileSync(path.join(MIGRATIONS_DIR, f), "utf8"));
/** The flag backfill of the latest release migration (0009, release v2-real-sbc-v3), for trials written straight into SQLite (as seed.sql does). */
const BACKFILL_SQL = fs
  .readFileSync(path.join(MIGRATIONS_DIR, "0009_release_v2_real_sbc_v3.sql"), "utf8")
  .split("-- BACKFILL BEGIN")[1]
  .split("-- BACKFILL END")[0];
/**
 * A passing verdict under the current release, as a verifier or a maintainer posts it: every
 * required model, SBC, invariance and paired bootstrap ci_low > 1.0. verified_speedup comes with it separately.
 */
const GATE_PASS = {
  real_gate: REAL_GATE.id, real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required, real_models_passed: [...REAL_GATE.requiredModels],
  sbc_passed: true, invariance_passed: true, verified_ci_low: 1.15, eval_digest: "v2fp-0123456789abcdef", panel_version: "v2-panel-1",
};
/** The release's yardstick: the active yardstick of every posterior-frontier lane. */
const Y = REAL_GATE.yardstick;
/** The body of a passing verify result: a verified speed-up and every gate passed. */
const PASS_VERDICT = { verified_speedup: 1.5, ...GATE_PASS };
/** The release fields of GET /api/health. */
const V2_HEALTH = {
  real_gate: "v2-real-sbc-v3",
  real_gate_required: 5,
  real_gate_models: ["blr", "eight_schools_noncentered", "gp_regr", "garch11", "low_dim_gauss_mix"],
  yardstick: "v2-real-sbc-v3",
  step_margin: 1.2,
  step_base: 1,
  verifier_owned_scoring: true,
  v2_lanes: ["O", "C1", "C2", "C3", "S"],
  v2_algo_lanes: ["O", "C1", "C2", "C3"],
};
/**
 * What the deployed database holds beyond today's 0001 to 0004: the indexes of 0003 and the
 * indexes and triggers of 0004 as they were first applied, before 0005 replaced them.
 */
const DEPLOYED_BEFORE_0005 = `
CREATE INDEX IF NOT EXISTS idx_nodes_reviewed_eff ON nodes (lane, soft_min_eff)
  WHERE state IN ('replicated', 'verified') AND source_sha IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_nodes_frontier_pick ON nodes
  (lane, soft_min_eff DESC, verified DESC, (coalesce(real_stan_passed, -1)) DESC, created_at DESC, id DESC)
  WHERE state NOT IN ('retracted', 'disputed') AND (verified = 1 OR decision IN ('keep', 'keep_baseline', 'keep_simpler'));
CREATE INDEX IF NOT EXISTS idx_nodes_frontier_any ON nodes
  (lane, soft_min_eff DESC, verified DESC, (coalesce(real_stan_passed, -1)) DESC, created_at DESC, id DESC)
  WHERE state NOT IN ('retracted', 'disputed');
CREATE INDEX IF NOT EXISTS idx_nodes_lane_standard ON nodes (lane, standard, created_at, id);
CREATE INDEX IF NOT EXISTS idx_nodes_steps ON nodes (lane, created_at, id) WHERE frontier_step = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_steps_created ON nodes (created_at, id) WHERE frontier_step = 1;
CREATE INDEX IF NOT EXISTS idx_nodes_reviewed_std ON nodes (lane, soft_min_eff)
  WHERE state IN ('replicated', 'verified') AND source_sha IS NOT NULL AND standard = 1;
CREATE INDEX IF NOT EXISTS idx_lane_stats_dirty ON lane_stats (lane) WHERE steps_dirty = 1;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_ai AFTER INSERT ON nodes
WHEN new.standard = 1 OR new.frontier_step = 1
BEGIN
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET standard = standard + new.standard, steps = steps + new.frontier_step
  WHERE lane = new.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_ad AFTER DELETE ON nodes
WHEN old.standard = 1 OR old.frontier_step = 1
BEGIN
  UPDATE lane_stats SET standard = standard - old.standard, steps = steps - old.frontier_step
  WHERE lane = old.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_lane_flags_au AFTER UPDATE OF lane, standard, frontier_step ON nodes
WHEN old.lane IS NOT new.lane OR old.standard IS NOT new.standard OR old.frontier_step IS NOT new.frontier_step
BEGIN
  UPDATE lane_stats SET standard = standard - old.standard, steps = steps - old.frontier_step
  WHERE lane = old.lane;
  INSERT INTO lane_stats (lane) SELECT new.lane
    WHERE NOT EXISTS (SELECT 1 FROM lane_stats WHERE lane = new.lane);
  UPDATE lane_stats SET standard = standard + new.standard, steps = steps + new.frontier_step
  WHERE lane = new.lane;
END;
CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_au
AFTER UPDATE OF lane, standard, soft_min_eff, decision, verified, state, created_at ON nodes
WHEN (old.frontier_step = 1
    OR (new.standard = 1 AND new.soft_min_eff > 0 AND new.state NOT IN ('retracted', 'disputed')
      AND (new.verified = 1 OR new.decision IN ('keep', 'keep_baseline', 'keep_simpler'))))
  AND NOT coalesce(
    old.standard = 1 AND old.soft_min_eff > 0 AND old.state NOT IN ('retracted', 'disputed')
      AND (old.verified = 1 OR old.decision IN ('keep', 'keep_baseline', 'keep_simpler'))
    AND new.standard = 1 AND new.soft_min_eff > 0 AND new.state NOT IN ('retracted', 'disputed')
      AND (new.verified = 1 OR new.decision IN ('keep', 'keep_baseline', 'keep_simpler'))
    AND old.lane IS new.lane AND old.created_at IS new.created_at AND old.soft_min_eff IS new.soft_min_eff, 0)
BEGIN
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane IN (old.lane, new.lane) AND steps_dirty = 0;
END;
CREATE TRIGGER IF NOT EXISTS nodes_steps_dirty_ad AFTER DELETE ON nodes
WHEN old.frontier_step = 1
BEGIN
  UPDATE lane_stats SET steps_dirty = 1 WHERE lane = old.lane AND steps_dirty = 0;
END;
`;

/**
 * Minimal in-memory Cloudflare D1Database shim backed by node:sqlite.
 */
function createD1Shim(preMigration) {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(SCHEMA_SQL);
  if (preMigration) sqlite.exec(preMigration);
  for (const sql of MIGRATIONS_SQL) sqlite.exec(sql);
  return { sqlite, db: d1Over(sqlite) };
}

/** A D1Database over an open node:sqlite database. */
function d1Over(sqlite) {
  function makeStatement(query, boundValues = []) {
    return {
      bind(...values) {
        return makeStatement(query, values);
      },
      async first(colName) {
        const stmt = sqlite.prepare(query);
        const row = stmt.get(...boundValues);
        if (!row) return null;
        if (colName) return row[colName] ?? null;
        return { ...row };
      },
      async all() {
        const stmt = sqlite.prepare(query);
        const rows = stmt.all(...boundValues).map((r) => ({ ...r }));
        return { results: rows, success: true, meta: {} };
      },
      async run() {
        const stmt = sqlite.prepare(query);
        const info = stmt.run(...boundValues);
        return {
          results: [],
          success: true,
          meta: { changes: Number(info.changes ?? 0) },
        };
      },
      // Synchronous execution for batch(): rows (RETURNING or SELECT) and the change count.
      execSync() {
        const rows = sqlite.prepare(query).all(...boundValues).map((r) => ({ ...r }));
        const changes = Number(sqlite.prepare("SELECT changes() AS c").get().c);
        return { results: rows, success: true, meta: { changes } };
      },
    };
  }

  return {
    prepare(query) {
      return makeStatement(query);
    },
    // Like D1: one transaction, no other request interleaves, all or nothing.
    async batch(statements) {
      sqlite.exec("BEGIN");
      try {
        const results = statements.map((stmt) => stmt.execSync());
        sqlite.exec("COMMIT");
        return results;
      } catch (err) {
        sqlite.exec("ROLLBACK");
        throw err;
      }
    },
  };
}

function makeEnv(options = {}) {
  const { sqlite, db } = createD1Shim(options.preMigration);
  const assets = {
    async fetch(req) {
      const url = new URL(req.url);
      return new Response(`STATIC:${url.pathname}`, {
        status: 200,
        headers: { "Content-Type": "text/plain" },
      });
    },
  };
  return {
    sqlite,
    env: {
      DB: db,
      ASSETS: assets,
      FLYWHEEL_API_KEY: options.apiKey,
      // Tests without an API key act as the local maintainer, which needs the explicit opt-in.
      FLYWHEEL_DEV_OPEN_ADMIN: options.apiKey || options.closed ? undefined : "1",
    },
  };
}

async function reqJson(env, method, pathname, body = undefined, headers = {}) {
  const init = {
    method,
    headers: { ...headers },
  };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await handleRequest(new Request(`https://flywheel.test${pathname}`, init), env);
  const text = await resp.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = text;
  }
  return { status: resp.status, headers: resp.headers, json };
}


// ---------------------------------------------------------------------------
// Research objects: open registration, sources, parents, notes, state, search,
// verification queue, abuse limits.
// ---------------------------------------------------------------------------

const ADMIN = { Authorization: "Bearer root-admin-secret" };
const bearer = (token) => ({ Authorization: `Bearer ${token}` });
const fromIp = (ip) => ({ "CF-Connecting-IP": ip });

async function register(env, handle, extra = {}, ip = "198.51.100.7") {
  return reqJson(env, "POST", "/api/register", { handle, ...extra }, fromIp(ip));
}

async function registerToken(env, handle, ip) {
  const res = await register(env, handle, {}, ip ?? `203.0.113.${Math.floor(Math.random() * 250) + 1}`);
  assert.equal(res.status, 201, JSON.stringify(res.json));
  return res.json.token;
}

/**
 * A graded trial on the release's yardstick, as an author posts it: with a claimed speed-up that
 * follows soft_min_eff (0.001 is Stan NUTS, 1.0x), and no verdict, which an author may not send.
 */
function trial(id, extra = {}) {
  const [lane, run_id, trial_id] = id.split(":");
  return { id, lane, run_id, trial_id, decision: "keep", soft_min_eff: 0.001, dims: [6, 20], yardstick: Y, claimed_speedup: speedupOf(extra.soft_min_eff ?? 0.001), ...extra };
}

/**
 * A trial with a stored passing verdict, as a maintainer seeds it: verified (state 'verified'),
 * a verified_speedup that follows soft_min_eff unless given, and every gate passed. A step when
 * it clears the bar.
 */
function verifiedTrial(id, extra = {}) {
  const base = trial(id, extra);
  return { ...base, verified: true, verified_speedup: speedupOf(extra.soft_min_eff ?? 0.001), ...GATE_PASS, ...extra };
}

function speedupOf(eff) {
  return typeof eff === "number" && eff > 0 ? eff * 1000 : null;
}

async function rawPost(env, pathname, bodyText, headers = {}) {
  const resp = await handleRequest(
    new Request(`https://flywheel.test${pathname}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: bodyText,
    }),
    env
  );
  return { status: resp.status, json: await resp.json() };
}

async function streamedPost(env, pathname, bodyText, headers = {}) {
  const bytes = new TextEncoder().encode(bodyText);
  const stream = new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 4096) controller.enqueue(bytes.slice(i, i + 4096));
      controller.close();
    },
  });
  const resp = await handleRequest(
    new Request(`https://flywheel.test${pathname}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: stream,
      duplex: "half",
    }),
    env
  );
  return { status: resp.status, json: await resp.json() };
}


/** Runs `hook` once, right after the first statement whose SQL matches `pattern` has executed. */
function injectAfter(env, pattern, hook) {
  const db = env.DB;
  let fired = false;
  const fire = async (q) => {
    if (!fired && pattern.test(q)) {
      fired = true;
      await hook();
    }
  };
  const wrap = (q, stmt) => ({
    q,
    bind: (...v) => wrap(q, stmt.bind(...v)),
    first: async (c) => { const r = await stmt.first(c); await fire(q); return r; },
    all: async () => { const r = await stmt.all(); await fire(q); return r; },
    run: async () => { const r = await stmt.run(); await fire(q); return r; },
    execSync: () => stmt.execSync(),
  });
  env.DB = {
    prepare: (q) => wrap(q, db.prepare(q)),
    async batch(stmts) {
      const r = await db.batch(stmts);
      for (const st of stmts) await fire(st.q);
      return r;
    },
  };
}

/** Makes every statement whose SQL matches `pattern` throw, as a failed D1 write would. */
function failOn(env, pattern) {
  const db = env.DB;
  const wrap = (q, stmt) => {
    const boom = () => { throw new Error("D1_ERROR: simulated write failure"); };
    const bad = pattern.test(q);
    return {
      q,
      bind: (...v) => wrap(q, stmt.bind(...v)),
      first: bad ? async () => boom() : (c) => stmt.first(c),
      all: bad ? async () => boom() : () => stmt.all(),
      run: bad ? async () => boom() : () => stmt.run(),
      execSync: bad ? boom : () => stmt.execSync(),
    };
  };
  env.DB = { prepare: (q) => wrap(q, db.prepare(q)), batch: (stmts) => db.batch(stmts) };
}


const TRIAL_COLUMNS = [
  "id", "parent_id", "lane", "run_id", "trial_id", "agent_model", "author", "author_tier", "title", "hypothesis",
  "decision", "soft_min_eff", "claimed_speedup", "verified_speedup", "yardstick", "real_stan_passed", "real_stan_total", "real_gate",
  "real_models_passed", "sbc_passed", "invariance_passed", "verified_ci_low", "real_gate_by", "eval_digest", "panel_version", "verified", "state", "codex_refs",
  "metrics_json", "dims", "created_at",
];

/** The stored form of GATE_PASS, for rows written straight into SQLite. */
const GATE_PASS_ROW = {
  real_gate: REAL_GATE.id, real_stan_passed: REAL_GATE.required, real_stan_total: REAL_GATE.required,
  real_models_passed: JSON.stringify([...REAL_GATE.requiredModels].sort()), sbc_passed: 1, invariance_passed: 1, verified_ci_low: 1.15, real_gate_by: "verifier",
  eval_digest: GATE_PASS.eval_digest, panel_version: GATE_PASS.panel_version,
};

/**
 * Inserts trials straight into SQLite (triggers keep run_stats current), then backfills the step
 * flags. With `gate`, a kept row that gives no real_stan_total gets a passing verdict
 * (GATE_PASS_ROW) and is 'replicated', as an independent verifier leaves it, so it can be a step;
 * without it, no seeded trial has a verdict. verified_speedup follows soft_min_eff.
 */
function seedTrials(sqlite, rows, { gate = false } = {}) {
  const stmt = sqlite.prepare(
    `INSERT INTO nodes (${TRIAL_COLUMNS.join(", ")}) VALUES (${TRIAL_COLUMNS.map(() => "?").join(", ")})`
  );
  sqlite.exec("BEGIN");
  for (const r of rows) {
    const [lane, run_id, trial_id] = r.id.split(":");
    const row = {
      parent_id: null, lane, run_id, trial_id, agent_model: "model-x", author: `${run_id}-author`, author_tier: null,
      title: `${trial_id}: ${r.hypothesis ?? "idea"}`, hypothesis: "idea", decision: "discard_no_gain",
      soft_min_eff: null, real_stan_passed: null, real_stan_total: null, verified: 0, state: "unverified",
      ...(gate && !("real_stan_total" in r) && String(r.decision ?? "").startsWith("keep") ? { ...GATE_PASS_ROW, state: "replicated" } : {}),
      codex_refs: "[]", metrics_json: '{"loc":10}', dims: "[6,20]", yardstick: Y,
      claimed_speedup: speedupOf(r.soft_min_eff), verified_speedup: speedupOf(r.soft_min_eff), ...r,
    };
    stmt.run(...TRIAL_COLUMNS.map((c) => row[c] ?? null));
  }
  sqlite.exec("COMMIT");
  sqlite.exec(BACKFILL_SQL);
}

const ts = (i) => new Date(Date.UTC(2026, 0, 1) + i * 60_000).toISOString();

/** Stores a passing verdict on trials an author posted (as a verifier would) and recomputes the flags. */
function passGate(sqlite, ids) {
  const stmt = sqlite.prepare(
    `UPDATE nodes SET state = 'replicated', verified_speedup = coalesce(verified_speedup, claimed_speedup, 1.5),
       verified_ci_low = coalesce(verified_ci_low, 1.15), real_gate = ?,
       real_stan_passed = ${REAL_GATE.required}, real_stan_total = ${REAL_GATE.required}, real_models_passed = ?, sbc_passed = 1, invariance_passed = 1, real_gate_by = 'verifier',
       eval_digest = 'v2fp-0123456789abcdef', panel_version = 'v2-panel-1'
     WHERE id = ?`
  );
  for (const id of ids) stmt.run(REAL_GATE.id, GATE_PASS_ROW.real_models_passed, id);
  sqlite.exec(BACKFILL_SQL);
}


export {
  __dirname,
  AsyncLocalStorage,
  DatabaseSync,
  SCHEMA_SQL,
  MIGRATIONS_DIR,
  MIGRATIONS_SQL,
  BACKFILL_SQL,
  GATE_PASS,
  Y,
  PASS_VERDICT,
  V2_HEALTH,
  DEPLOYED_BEFORE_0005,
  createD1Shim,
  d1Over,
  makeEnv,
  reqJson,
  handleRequest,
  REAL_GATE,
  ADMIN,
  bearer,
  fromIp,
  register,
  registerToken,
  trial,
  verifiedTrial,
  speedupOf,
  rawPost,
  streamedPost,
  injectAfter,
  failOn,
  TRIAL_COLUMNS,
  GATE_PASS_ROW,
  seedTrials,
  ts,
  passGate,
};
