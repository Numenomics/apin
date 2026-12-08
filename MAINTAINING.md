# Maintainer guide (`MAINTAINING.md`)

Operations runbook for the repository owner: Flywheel v3 administration, verifying contributor submissions, deploying the Cloudflare Worker + D1 database, and managing upstream fork submodules. Contributors should read [CONTRIBUTING.md](CONTRIBUTING.md) instead.

## 1. Flywheel v3 administration (`https://apin-flywheel.m0hawk.workers.dev`)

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

### Open registration: promote, revoke, and purge handles
Anyone can register a handle with `uv run apin register --handle <handle>`. It starts as `provisional` (100 new submissions a day, marked provisional on the site).
```bash
H=https://apin-flywheel.m0hawk.workers.dev
AUTH="Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"
curl -fsS "$H/api/admin/keys?role=provisional" -H "$AUTH"                 # who registered
curl -fsS -X POST "$H/api/admin/handles/<handle>/promote" -H "$AUTH"      # provisional -> contributor
curl -fsS -X POST "$H/api/admin/handles/<handle>/revoke" -H "$AUTH"       # stop the handle, keep its submissions
curl -fsS -X POST "$H/api/admin/handles/<handle>/purge" -H "$AUTH"        # stop it, delete its posts, and revert/requeue its verifications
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
# Mark a submission verified after reproducing it (supply verdict measurements if none are stored yet)
curl -fsS -X POST "https://apin-flywheel.m0hawk.workers.dev/api/admin/submissions/$(python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1], safe=""))' 'v3:posterior:cpu-1:core:my_method')/verify" \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"verified":true,"primary_score":0.85,"s_standard":0.85,"eval_digest":"v3-arena-v1"}'

# Delete a spam/invalid submission (recomputes its view's frontier)
curl -fsS -X DELETE "https://apin-flywheel.m0hawk.workers.dev/api/admin/submissions/<url-encoded-submission-id>" \
  -H "Authorization: Bearer $APIN_FLYWHEEL_ADMIN_KEY"
```

### Automated Verification Worker on Google Colab Ultra (CPU)
You can turn Google Colab Ultra CPU compute units into an automated machine judge for the OS-confined Rust `apin-broker` Stan lanes (`posterior / cpu-1 / stan_core` and `posterior / cpu-N / stan_core`) via atomic leases (`POST /api/verify/claim` → OS-confined `apin-broker` → trusted host `score_benchmark` → `POST /api/verify/:id/result`):

```bash
# Inside a Google Colab CPU runtime (with Rust + uv installed):
git clone https://github.com/Numenomics/apin.git && cd apin
uv sync && uv run apin fetch-data
export APIN_FLYWHEEL_TOKEN="apfw_..."   # contributor or admin token (never commit)

# Inspect queue without claiming:
uv run python scripts/colab_verify_worker.py --profile cpu-1 --dry-run

# Drain up to 25 queued Stan-core submissions:
uv run python scripts/colab_verify_worker.py --profile cpu-1 --suite stan_core --max-jobs 25

# Or run continuously on a background Colab CPU runtime:
uv run python scripts/colab_verify_worker.py --profile cpu-1 --poll-seconds 30
```
- **Security boundary:** Only the untrusted submission runs inside the OS-confined Rust `apin-broker` (Landlock + seccomp + clean env). Reference scoring and authenticated Flywheel API calls remain strictly in the trusted parent process, and verdicts bind the downloaded `source_sha256` to the lease.
- **Supported lanes:** Currently automates `posterior / cpu-1 / stan_core` and `posterior / cpu-N / stan_core`. Unsupported lanes and artifact-only submissions are skipped without posting false disputes so they remain available for manual or GPU (`scripts/run_slice2_gpu.py`) verifiers.

### Deploy the website and Flywheel v3, and keep costs at zero
One deploy ships both the Flywheel v3 API Worker and the whole website (`flywheel/public/`: overview, arenas, autoresearch).
```bash
cd flywheel
npm ci --ignore-scripts
npm run typecheck && npm test && npm run test:scale
npx wrangler d1 export apin-flywheel --remote --output=/tmp/backup-apin-flywheel-$(date +%F).sql
npx wrangler d1 execute apin-flywheel --remote --yes --file=./schema.sql
uv run python ./seed_v3.py                                                        # writes flywheel/seed.sql (gitignored)
npx wrangler d1 execute apin-flywheel --remote --yes --file=./seed.sql            # idempotent upsert of verified baseline runs
rm -f ./seed.sql
npx wrangler deploy
uv run python ../scripts/verify_flywheel_deploy.py --url https://apin-flywheel.m0hawk.workers.dev
```
- **Single first-principles schema (`flywheel/schema.sql`).** Flywheel v3 uses a single unified `submissions` schema (no legacy migration chain). `seed_v3.py` generates an idempotent `INSERT ... ON CONFLICT DO UPDATE` seed from `flywheel/public/data/v3_baseline.json` (never commit `flywheel/seed.sql`).
- **Do not add virtual tables (FTS5).** D1 cannot export a database that has them, and the export above is the backup.
- **Abuse limits** (registration caps, provisional write and submission caps) are documented in `flywheel/README.md`. Change one with `npx wrangler secret put FLYWHEEL_<NAME>`. Set `FLYWHEEL_IP_SALT` once to any random string.
- **Reads are bounded. Keep them that way.** No read loads the whole `submissions` table into the Worker. Run `npm run test:scale` after changing a read. Counts come from `view_stats` and `flywheel_counters`, maintained by triggers on `submissions`. Never write submissions with `INSERT OR REPLACE`: it deletes rows without firing the delete trigger and drifts counters.
- **One v3 release ID across Worker and scripts.** `V3_RELEASE_ID` in `flywheel/src/config.ts`, `flywheel/public/data/v3_baseline.json`, and `scripts/verify_flywheel_deploy.py` must match (checked by `scripts/check_repo_integrity.py`).
- **Cost ceiling:** Keep Flywheel on the Cloudflare Workers Free plan ($0/mo). The free plan enforces hard fail-closed limits (100k req/day, 5M D1 reads/day, 100k D1 writes/day, 10ms CPU/req) and cannot incur overage charges. Public `GET` routes also carry a 30-second anti-cache-bust edge cache.

## 2. Regenerating verified v3 baseline snapshots & Stan reference summaries

When updating Slice 1–6 baseline measurements in `flywheel/public/data/v3_baseline.json`:
```bash
uv run python scripts/export_v3_site_data.py
uv run python scripts/check_repo_integrity.py
uv run pytest -m "not slow"
```

When regenerating Stan reference posterior summaries (`models/reference/<model>.json` and `models/reference/halves/<model>.json`):
```bash
git submodule update --init upstream/posteriordb
uv run apin reference build --models all   # posteriordb-backed models
```
For locally sampled models (`reference.source == "local"`), sample long chains `(draws, chains)` and persist both files via `harness.reference.summarise(draws, lp=..., model=name, source="local")` followed by `harness.reference.write(ref)`.

## 3. Upstream submodules

Submodules are pinned in `upstream/STATUS.md`. Check out only what you need:
```bash
git submodule update --init upstream/math upstream/stan
```
Only the owner submits upstream PRs to `stan-dev`, `flatironinstitute`, `pymc-devs`, or `cmdstanr`. Agents never do.
