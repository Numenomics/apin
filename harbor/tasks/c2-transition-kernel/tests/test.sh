#!/usr/bin/env bash
# Runs in a clean verifier container (task.toml: [verifier] environment_mode = "separate").
# Harbor restores only the agent's submission file, at the path below; the harness, the
# interpreter and the prebuilt Stan libraries ($APIN_PREBUILT_DIR) come from the image, the
# denominators and frozen scores from /tests. No network is needed.
set -euo pipefail
cd /app
exec /app/.venv/bin/python -I /tests/verify.py optimize \
  --lane C2 \
  --submission /app/autoresearch/lanes/C2/submission.py \
  --tests-dir /tests \
  --out-dir /logs/verifier
