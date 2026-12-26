"""Suite-wide fixtures."""

import os

import pytest

# Prevent BLAS/OpenMP thread oversubscription when tests or concurrent workers run in parallel.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


@pytest.fixture(autouse=True)
def _no_real_flywheel_credentials(monkeypatch, tmp_path):
    """Keep every test off the live Flywheel.

    A machine that has run `apin register` holds a real token in the user's
    config directory (or in the environment). Without this, any test that scores a trial
    would post it to the shared record. Tests that need a token set their own.
    """
    monkeypatch.delenv("APIN_FLYWHEEL_TOKEN", raising=False)
    monkeypatch.setenv("APIN_FLYWHEEL_TOKEN_FILE", str(tmp_path / "no_flywheel_token"))
