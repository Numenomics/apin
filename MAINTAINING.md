# Maintainer guide (`MAINTAINING.md`)

Operations runbook for the repository owner: Flywheel administration, verifying contributor submissions, rebuilding references and cost weights, and managing upstream fork submodules. Contributors should read [CONTRIBUTING.md](CONTRIBUTING.md) instead.

## 1. Flywheel administration (`https://apin-flywheel.m0hawk.workers.dev`)

Your Cloudflare secret `FLYWHEEL_API_KEY` is the root admin Bearer token. Export it locally as `APIN_FLYWHEEL_ADMIN_KEY` (never commit it).

### Mint, list, and revoke contributor keys
```bash
# Mint a personal revocable contributor key (returns raw `apfw_...` token ONCE)
curl -fsS -X POST https://apin-flywheel.m0hawk.workers.dev/api/admin/keys \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"handle":"contributor-github-handle","role":"contributor","hourly_limit":120}'

# List issued keys (metadata only; hashes are never exposed)
curl -fsS https://apin-flywheel.m0hawk.workers.dev/api/admin/keys \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"

# Revoke a key immediately
curl -fsS -X DELETE https://apin-flywheel.m0hawk.workers.dev/api/admin/keys/<key_id> \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"
```

### Open registration: promote, revoke and purge handles
Anyone can register a handle with `apin autoresearch register`. It starts as `provisional` (100 new trials a day, marked "new" on the site).
```bash
H=https://apin-flywheel.m0hawk.workers.dev
AUTH="Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"
curl -fsS "$H/api/admin/keys?role=provisional" -H "$AUTH"                 # who registered
curl -fsS -X POST "$H/api/admin/handles/<handle>/promote" -H "$AUTH"      # provisional -> contributor
curl -fsS -X POST "$H/api/admin/handles/<handle>/revoke" -H "$AUTH"       # stop the handle, keep its trials
curl -fsS -X POST "$H/api/admin/handles/<handle>/purge" -H "$AUTH"        # stop it and delete everything it posted
```
An invite code lets a new handle skip the provisional stage:
```bash
cd flywheel
npx wrangler secret put FLYWHEEL_INVITE_CODE      # set or rotate
npx wrangler secret delete FLYWHEEL_INVITE_CODE   # no invite codes; registration stays open and provisional
npx wrangler secret put FLYWHEEL_REGISTRATIONS_PER_DAY   # enter 0 to close registration entirely
```

### Verify a reproduced submission or remove spam
```bash
# Mark a submission verified after reproducing it (a state-only request keeps stored verifier measurements)
curl -fsS -X POST "https://apin-flywheel.m0hawk.workers.dev/api/admin/submissions/$(python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1], safe=""))' 'v3:posterior:cpu-1:core:my_method')/verify" \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"verified":true}'
# Sending any verdict field (verified_primary_score, verified_s_standard, verified_s_exploratory,
# verified_s_precision, verified_wall_s, cert_violations, eval_digest, panel_version) replaces the stored
# verdict under your handle; see flywheel/README.md for the field list.

# Delete a spam/invalid submission
curl -fsS -X DELETE "https://apin-flywheel.m0hawk.workers.dev/api/admin/submissions/<url-encoded-submission-id>" \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"
```

### Deploy the website and Flywheel, and keep costs at zero
One deploy ships both the Flywheel v3 API Worker and the whole website (`flywheel/public/`: overview, arenas, autoresearch, agent benchmark).
```bash
cd flywheel
npm ci --ignore-scripts
npm run typecheck && npm test && npm run test:scale
npx wrangler d1 export apin-flywheel --remote --output=../backup-$(date +%F).sql   # backup first (keep it out of git)
npx wrangler d1 execute apin-flywheel --remote --yes --file=./schema.sql          # clean v3 schema
uv run python ./seed_v3.py                                                        # writes flywheel/seed.sql (gitignored)
npx wrangler d1 execute apin-flywheel --remote --yes --file=./seed.sql            # idempotent upsert of verified baseline runs
npx wrangler deploy
uv run python ../scripts/verify_flywheel_deploy.py                                # v3 canary: /api/health, /api/overview, /api/leaderboard, join.txt
```
- **Single first-principles schema (`flywheel/schema.sql`).** Flywheel v3 uses a single unified `submissions` schema (no legacy migration chain). `seed_v3.py` generates an idempotent `INSERT ... ON CONFLICT DO UPDATE` seed from `flywheel/public/data/v3_baseline.json` (never commit `flywheel/seed.sql`).
- **Do not add virtual tables (FTS5).** D1 cannot export a database that has them, and the export above is the backup.
- **Abuse limits** (registration caps, provisional write and submission caps) are listed in `flywheel/README.md`. Change one with `npx wrangler secret put FLYWHEEL_<NAME>`. `FLYWHEEL_REGISTRATIONS_PER_DAY=0` closes open registration. Set `FLYWHEEL_IP_SALT` once to any random string.
- **Publishing a benchmark sweep:** run `uv run python scripts/collect_harbor_results.py --jobs jobs/` (adds the new runs to `flywheel/public/data/benchmark.json` and keeps earlier releases), commit it, then deploy.
- **Reads are bounded. Keep them that way.** No read loads the whole `submissions` table into the Worker. The site uses `/api/overview`, `/api/leaderboard`, `/api/progression`, `/api/submissions`, `/api/submissions/:id`, `/api/pareto`, `/api/yardstick-fidelity`, `/api/notes`, `/api/claims`, and `/api/search`. Run `npm run test:scale` after changing a read. Counts come from `view_stats` and `flywheel_counters`, maintained by triggers on `submissions`. Never write submissions with `INSERT OR REPLACE`: it deletes rows without firing the delete trigger and drifts counters.
- **One v3 release ID across Worker and scripts.** `V3_RELEASE_ID` in `flywheel/src/config.ts` and `scripts/check_repo_integrity.py` must match.
- **Arena descriptions** on the site live in `flywheel/public/assets/site.js` (`ARENAS`, `PROFILES`).
- **Cost ceiling:** Keep Flywheel on the Cloudflare Workers Free plan ($0/mo). The free plan enforces hard fail-closed limits (100k req/day, 5M D1 reads/day, 100k D1 writes/day, 10ms CPU/req) and cannot incur overage charges. Public `GET` routes also carry a 30-second anti-cache-bust edge cache.

## 2. Reviewing and promoting contributor PRs

1. Validate the record schema, imports, licence allowlist and, for C2, the involutive `invariance.md`:
   ```bash
   uv run apin records validate records/<release>/<lane>/<date>_<slug>
   ```
2. Check that the trial has an independent verifier's passing verdict on the Flywheel under the current gate id (`/api/nodes/<id>`: `verified_speedup`, `real_gate`, every required model passed, `sbc_passed`, and `invariance_passed` on C2), and that its source SHA-256 matches `submission.py`.
3. Reproduce it on your own machine, on the official panel and at the hidden Harbor panel seed:
   ```bash
   uv run apin autoresearch gate --submission records/<release>/<lane>/<date>_<slug>/submission.py --lane <LANE>
   uv run python harbor/verify.py optimize --lane <LANE> \
     --submission records/<release>/<lane>/<date>_<slug>/submission.py --out-dir /tmp/apin-record-check
   ```
4. Merge the PR and call `POST /api/admin/nodes/<id>/verify` (above) to set `verified = 1` on the Flywheel.

## 3. Rebuilding references and calibrated cost weights

```bash
export CMDSTAN=/path/to/cmdstan
uv run apin reference build --models pilots        # rebuild local 20-chain reference summaries
uv run apin costs build --models all               # re-measure r_grad weights into models/costs.json
CMDSTAN=/path/to/cmdstan uv run pytest -m slow     # full end-to-end tests on real models
```

A rebuilt reference or cost weight of a panel model changes the v2 release fingerprint, so every frozen denominator goes stale: refreeze (section 5).

## 4. Upstream submodules and fork patch workflow (lane S, engine)

Submodules are pinned to owner fork branches (`upstream/STATUS.md`). Check out only what you need:
```bash
git submodule update --init upstream/math upstream/stan
```
1. Branch inside `upstream/<name>/` from the upstream base commit (`origin` is your fork).
2. Follow `upstream/<name>.md` for clean rebuilds (do not mix ISA or SIMD builds, see `W-27`).
3. Verify with `uv run apin autoresearch eval-s engine --upstream <name> ...` (clean rebuild, finite-difference gradient parity and the byte-identical draw canary of the R-009 systems waiver; `autoresearch/lanes/S/engine/program.md`).
4. Record measurements in `results/records/`, push the fork branch (or tag `apin/<name>-<label>` if detached), update the submodule pin and `upstream/STATUS.md`.
5. Only the owner submits upstream PRs to `stan-dev`, `flatironinstitute`, `pymc-devs` or `cmdstanr`. Agents never do.

## 5. Running a Benchmark Sweep (Harbor, release `bench-v2.0.0`)

The tasks need Harbor 0.27.0 or later and a Docker host where Harbor's egress-control sidecar works (it needs nftables, without it Harbor fails the trial instead of running it unrestricted). [harbor/README.md](harbor/README.md) explains what the container holds and the network policy of each phase.

```bash
git pull                                               # a plain checkout is enough; no submodules
uv tool install harbor==0.27.0
uv run python scripts/build_harbor_base.py --tasks     # sealed base (prebuilt panel models) + the 4 task images
uv run pytest -q tests/test_harbor.py tests/test_harbor_seal.py   # add -m slow to inspect the built images
eval "$(grep -E '^export ZAI_API_KEY=' ~/.bashrc)"     # load the key without printing it
harbor run -p harbor/tasks -a opencode-v2 -m zai-coding-plan/glm-5.3-flash \
  --ak reasoning_effort=high --api-key-name ZAI_API_KEY --allow-agent-host api.z.ai \
  --job-name bench-v2.0.0-glm-5.3-flash-high     # the release prefix is how the collector tags trials
uv run python scripts/collect_harbor_results.py --jobs jobs/
```

The agent may run for 24 h per task, so start sweeps in the background. Rebuild the base image after any change to `harness/`, the lane documents, a lane's `start.py`, `autoresearch/real_gate.json`, a panel model, its reference or its shipped data. A stale image still runs but measures the old code.

### Refreezing the scores

Every speed-up divides by the starting code's score on the same panel. Two kinds are frozen so that a run does not have to score `start.py` again: each lane's public yardstick (`autoresearch/lanes/<LANE>/yardstick.json`, the official public panel, read by `apin autoresearch eval` and `verify-next`) and the benchmark's hidden-panel denominators (`harbor/tasks/<task>/tests/frozen_scores.json`, roles `start`, `reference` and `frontier`). Each record is keyed by lane, release fingerprint (`eval_digest`, `harness/v2_fingerprint.py::release_fingerprint`), panel and file SHA-256. After any change to a fingerprinted module, panel model, reference, cost weight, the panel itself or a lane's `start.py`, the records go stale on their own and are no longer trusted: the trial loop and the verifier then score `start.py` live, which costs hours. Refreeze:

```bash
uv run python scripts/sync_harbor_tests.py                      # copy start.py and verify.py into harbor/tasks/ (--check reports drift)
uv run python scripts/freeze_harbor_references.py --check       # list stale or missing records, no runs
uv run python scripts/freeze_harbor_references.py --public      # hidden-panel denominators and public yardsticks
uv run python scripts/freeze_harbor_references.py --lanes C2 --frontier C2=path/to/verified_frontier.py
```

`--lanes` limits the freeze to some lanes, `--public-only` writes only the public yardsticks, and `--frontier LANE=PATH` copies a lane's verified frontier to `tests/frontier.py` before freezing (otherwise the frontier is `start.py`). Every evaluation runs one after another under the host's FIFO lock, and one lane on the full panel takes hours on two cores: do not freeze on a shared small host while others evaluate. Commit the new `frozen_scores.json` and `yardstick.json` files with the change that made them stale.

The single source of a lane's starting code is `autoresearch/lanes/<LANE>/start.py`. The sync script writes it to `environment/baseline.py`, `tests/baseline.py` and `tests/reference.py` of the task (in v2 the Stan NUTS reference is the starting code). A new release rotates `HIDDEN_PANEL_SEED` in `harbor/verify.py` and lists the retired one in the comment above it.
