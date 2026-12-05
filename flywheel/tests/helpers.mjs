import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

import { handleRequest } from "../src/index.ts";
import { V3_RELEASE_ID } from "../src/config.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SCHEMA_SQL = fs.readFileSync(path.resolve(__dirname, "../schema.sql"), "utf8");
const PUBLIC_DIR = path.resolve(__dirname, "../public");

function createD1Shim() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(SCHEMA_SQL);
  return { sqlite, db: d1Over(sqlite) };
}

function d1Over(sqlite) {
  function makeStatement(query, boundValues = []) {
    return {
      bind(...values) {
        return makeStatement(query, values);
      },
      async first(colName) {
        const row = sqlite.prepare(query).get(...boundValues);
        if (!row) return null;
        if (colName) return row[colName] ?? null;
        return { ...row };
      },
      async all() {
        const rows = sqlite.prepare(query).all(...boundValues).map((r) => ({ ...r }));
        return { results: rows, success: true, meta: {} };
      },
      async run() {
        const info = sqlite.prepare(query).run(...boundValues);
        return { results: [], success: true, meta: { changes: Number(info.changes ?? 0) } };
      },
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
  const { sqlite, db } = createD1Shim();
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
      FLYWHEEL_INVITE_CODE: options.inviteCode,
      FLYWHEEL_DEV_OPEN_ADMIN: options.apiKey || options.closed ? undefined : "1",
      ...options.vars,
    },
  };
}

async function reqJson(env, method, pathname, body = undefined, headers = {}) {
  const init = { method, headers: { ...headers } };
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

const ADMIN_KEY = "root-admin-secret";
const ADMIN = { Authorization: `Bearer ${ADMIN_KEY}` };
const bearer = (token) => ({ Authorization: `Bearer ${token}` });

async function mintKey(env, handle, role = "contributor") {
  const res = await reqJson(env, "POST", "/api/admin/keys", { handle, role, hourly_limit: 500 }, ADMIN);
  assert.equal(res.status, 201, JSON.stringify(res.json));
  return res.json.token;
}

function sampleSubmission(overrides = {}) {
  return {
    id: "sub:posterior:test1",
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "frontier",
    method: "bayessort_v2",
    method_family: "bayessort",
    language: "Python",
    harlequin_id: "102_bayessort",
    method_summary: "Parallel tempered particle ensemble with rank-ordered resampling and local HMC rejuvenation across modes.",
    delta_summary: "Switched local rejuvenation to adaptive step-size HMC, boosting Standard reliability on 4D mixtures.",
    source: "def solve(oracle, rng):\n    return {'draws': []}\n",
    claimed_primary_score: 0.75,
    claimed_wall_s: 0.04,
    ...overrides,
  };
}

export {
  __dirname,
  ADMIN,
  ADMIN_KEY,
  PUBLIC_DIR,
  SCHEMA_SQL,
  V3_RELEASE_ID,
  bearer,
  createD1Shim,
  d1Over,
  handleRequest,
  makeEnv,
  mintKey,
  reqJson,
  sampleSubmission,
};
