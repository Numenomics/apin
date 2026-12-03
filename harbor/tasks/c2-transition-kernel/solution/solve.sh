#!/usr/bin/env bash
# Oracle solution for a pipeline check: restore the lane's starting code (start.py), which the
# verifier scores at a speed-up of 1.0 over itself when it passes the gate on the hidden panel.
set -euo pipefail
cp /app/harbor_baseline.py /app/autoresearch/lanes/C2/submission.py
