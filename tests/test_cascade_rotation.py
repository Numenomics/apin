import numpy as np
import pytest

from research.design import DESIGN
from research.rotation.run import METHODS, reference, rotations, summarize


def test_rotations_and_fallback_criterion():
    transforms = dict(rotations())
    assert len(transforms) == 3
    x = np.arange(10.0)
    rows = []
    for label, q in transforms.items():
        np.testing.assert_allclose(q @ (q.T @ x), x, atol=1e-12)
        for mode in ("centered", "noncentered"):
            for method in METHODS:
                for seed in DESIGN["seeds"]:
                    identity = label == "identity"
                    rows.append(
                        {
                            "case": label + "_" + mode,
                            "method": method,
                            "seed": seed,
                            "status": "ok",
                            "draws_sha256": "same",
                            "seconds": 0.1,
                            "accurate": identity,
                            "errors": dict.fromkeys(
                                reference.LIMITS, 0.0 if identity else 10.0
                            ),
                        }
                    )
    assert summarize(rows)["effects"]["guided"]["fallback_priority"]
    for row in rows:
        if row["method"] == "quadratic":
            row["draws_sha256"] = "different"
    assert not summarize(rows)["effects"]["guided"]["fallback_priority"]
    with pytest.raises(ValueError):
        summarize(rows[:-1])
