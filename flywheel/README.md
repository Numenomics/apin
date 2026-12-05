# apin Flywheel v3 & Website

This directory holds the self-hosted **apin v3** research DAG, universal arena leaderboards, verification queue, DuoDiscover yardstick-fidelity monitor, negative-memory store, MCP server, and project website. It runs on the Cloudflare Workers Free plan ($0/mo: Workers, D1 SQLite, and Static Assets).

## Website (`public/`)

Plain HTML, CSS, and JavaScript with no build step, sharing `public/assets/site.css` and `public/assets/site.js`.

| URL | File | What it shows | Data |
| --- | --- | --- | --- |
| `/` | `public/index.html` | apin v3 overview, 6 arena cards, live stats, and interactive mode-hopping vs. per-run $S(b, r)$ browser demo | `/api/overview`, `data/v3_baseline.json` |
| `/arenas/` | `public/arenas/index.html` | Strictly unpooled per-`(arena, hardware_profile, suite)` leaderboards for `posterior`, `evidence`, `repeated`, `audit`, `optimum`, and `pde` with inline elevator pitches, Pareto / $K$-crossover / TPR-vs-FPR charts, separated negative controls, SciML diagnostics, and ancestor lineage drawer | `/api/leaderboard`, `/api/submissions/:id`, `data/v3_baseline.json` |
| `/autoresearch/` | `public/autoresearch/index.html` | Chronological frontier progression charts labeled by `delta_summary`, frontier leader card with standalone `method_summary`, DuoDiscover yardstick fidelity widget, searchable submissions, notes, negative memory, and active claims | `/api/overview`, `/api/progression`, `/api/submissions`, `/api/notes`, `/api/negative-memory`, `/api/claims`, `/api/yardstick-fidelity` |

## Deploy (Cloudflare Free Plan)

Because Flywheel is a clean-slate schema with a single `schema.sql` (no legacy migrations), initialize a fresh D1 database and seed the verified Slice 1–6 + SOTA baselines:

```bash
cd flywheel
npm ci --ignore-scripts
npx wrangler d1 execute apin-flywheel --remote --yes --file=./schema.sql
uv run python ./seed_v3.py
npx wrangler d1 execute apin-flywheel --remote --yes --file=./seed.sql
npx wrangler deploy
# If upgrading an existing DB with community rows, recompute all view frontiers canonically:
# curl -X POST -H "Authorization: Bearer $FLYWHEEL_API_KEY" https://apin-flywheel.m0hawk.workers.dev/api/admin/recompute-frontiers
uv run python ../scripts/verify_flywheel_deploy.py --url https://apin-flywheel.m0hawk.workers.dev
```

## Local Dev & Tests

```bash
# Local Worker dev server (with seeded v3 baseline data)
cd flywheel
npx wrangler d1 execute apin-flywheel --local --file=./schema.sql
uv run python ./seed_v3.py
npx wrangler d1 execute apin-flywheel --local --file=./seed.sql
npx wrangler dev --local --var FLYWHEEL_API_KEY:devkey

# Typecheck + unit tests + bounded-read scale tests (in-memory node:sqlite)
cd flywheel && npm run typecheck && npm test && npm run test:scale
```

## API Reference

Reads are public (edge-cached 30 s under canonical query keys). Writes require `Authorization: Bearer <token>`.

### Public Reads

| Method & Path | What it returns |
| --- | --- |
| `GET /api/health` | `{ ok, api_version: "v3", release_id, verifier_owned_scoring, arenas, hardware_profiles, submissions, verified, claimed, frontier_steps, active_views, active_claims }` |
| `GET /api/overview` | Bounded O(views) summary from `view_stats` + `flywheel_counters` with top verified leaders per `(arena, hardware_profile, suite)` and active claims |
| `GET /api/leaderboard` | Unpooled ranked leaderboards per `(arena, hardware_profile, suite)`, separating `negative_control` rows. Filters: `arena`, `profile`, `suite`, `access_contract`, `output_contract`, `workload`, `role`, `certified`, `harlequin_id`, `provenance=verified\|all`, `latest_per_family=1`, `limit` (≤ 200) |
| `GET /api/progression` | Chronological progression points (`arena`, `profile`, `suite`, `after`, `limit ≤ 1000`) with `frontier_step`, `delta_summary`, `method_summary`, verified & claimed scores |
| `GET /api/submissions` | Bounded newest-first list filtered by `arena`, `profile`, `suite`, `method_family`, `role`, `state`, `author`, `harlequin_id`, `step=1`, `q`, `limit`, `offset` |
| `GET /api/submissions/:id` | Full submission + `parents` + `children` + bounded recursive `lineage` (depth ≤ 32) + citing `notes` + `verification` queue state |
| `GET /api/submissions/:id/source` | Content-addressed source body + SHA-256 + `artifact_ref` |
| `GET /api/pareto` | Arena-specific multi-objective Pareto frontier per `(arena, hardware_profile, suite)` |
| `GET /api/negative-memory` | Structured v3 dead ends (disputed/retracted/failed/discarded submissions + v3 failure modes) & refuted hypotheses |
| `GET /api/yardstick-fidelity` | Server-computed DuoDiscover noise-filtered exact Kendall's $\tau$ over claimed-vs-verified pairs |
| `GET /api/claims` | Active task claim leases (`arena`, `profile`, `suite`) |
| `GET /api/notes` / `GET /api/notes/:id` | Hypotheses & insights scoped to `(arena, hardware_profile, suite)` |
| `GET /api/search?q=…` | Bounded search across submissions (`method`, `method_summary`, `delta_summary`, `hypothesis`, `author`, `harlequin_id`, `codex_refs`) and notes |
| `GET /api/verify/queue` | Open/queued/leased/done submissions prioritized by `claimed_primary_score` |

### Writes & Verification

| Method & Path | Who | What |
| --- | --- | --- |
| `POST /api/register` | Anyone | Open self-registration (`provisional`, or `contributor` with invite code) |
| `POST /api/submissions` | Any token | Create/update a v3 submission. Requires `method_summary` (≤ 600 chars); supports `delta_summary` (≤ 280 chars), `parent_ids`, inline `source` (≤ 256 KiB), `artifact_ref`, `claimed_primary_score`. Non-admins sending verifier-owned fields get `403 verifier_owned_fields`. Reproducible claimed submissions auto-enter `verify_queue` |
| `POST /api/submissions/:id/state` | Author / Contributor / Admin | Author: `retracted` on own submission. Contributor: `needs-verification` or `disputed` (reason required; never on `verified`/`retracted`) |
| `POST /api/verify/claim` | Contributor / Admin | Atomically lease next queued submission (never your own), bound to `(source_sha, artifact_ref)` |
| `POST /api/verify/:id/result` | Lease holder / Admin | Post `{ lease_token, passed, ... }` enforcing all 6 arenas' mathematical score invariants (`primary_score == s_standard` on runged arenas, `0` when `cert_violations > 0`, cold timing on `gpu-T4`). Never overwrites an already-verified or retracted submission |
| `POST /api/claims` / `PATCH /api/claims/:id` | Any token | Atomic task claim leases scoped to `(arena, hardware_profile, suite)` |
| `POST /api/notes` / `PATCH /api/notes/:id` | Any token | Hypotheses and insights linked to `submission_ids` |
| `POST /api/mcp` | Read public, write token | JSON-RPC 2.0 MCP v3 server exposing all read, write, verification, Pareto, negative-memory, and yardstick-fidelity tools |

### Maintainer Routes (`admin` token)

- `GET /api/admin/keys`, `POST /api/admin/keys`, `DELETE /api/admin/keys/:id`
- `POST /api/admin/handles/:handle/(promote|revoke|purge)` — `purge` atomically revokes keys, deletes the handle's submissions/edges/notes/claims/sources, AND clears/requeues any verifications that handle posted, recomputing affected frontiers
- `POST /api/admin/submissions/:id/verify` — maintainer verify/unverify with full invariant validation
- `DELETE /api/admin/submissions/:id` — delete submission and recompute its view's frontier
- `POST /api/admin/recompute-frontiers` — recompute `frontier_step` across all views after a seed or baseline upgrade
