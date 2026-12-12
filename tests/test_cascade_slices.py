import numpy as np
import pytest

from research.schools.reference import LIMITS, reference
from research.slices.review import unverified_fallbacks, verify
from research.slices.run import METHODS, SECOND, jobs, physical_scores


def test_design_reference_and_second_group():
    cases, seeds = jobs()
    assert len(cases) == 10 and len(seeds) == 3
    new, other = jobs(bytes(range(32)))
    assert len(new) == 6 and len(set(other)) == 8 and not set(other) & set(seeds)
    for data in list(cases.values()) + list(new.values()):
        q = np.array(data["rotation"])
        np.testing.assert_allclose(q.T @ q, np.eye(data["d"]), atol=2e-14)
    regular = reference()
    np.testing.assert_allclose(
        regular["mean"][:2], [6.5456207627508505, 3.2762441700597047], rtol=1e-10
    )
    assert abs(regular["small_tau"] - 0.19221284013890133) < 1e-12
    old = reference(historical=True)
    assert 0 < old["small_tau"] < 1 and old["mean"] != regular["mean"]
    data = cases["two_scales"]
    refs = [regular, reference(SECOND)]
    result = physical_scores(np.zeros((600, 20)), data, refs)
    assert not result["accurate"] and len(result["blocks"]) == 2
    with pytest.raises(ValueError):
        physical_scores(np.zeros((600, 10)), data, refs)


def test_failed_rows_kept_and_fallback_cannot_drift():
    rows = [
        {"case": "c", "seed": 1, "method": m, "status": "crash", "accurate": False}
        for m in METHODS
    ]
    assert len(verify(rows, ["c"], [1])) == len(METHODS)
    with pytest.raises(ValueError, match="incomplete"):
        verify(rows[1:], ["c"], [1])
    for r in rows:
        if r["method"] in ("pooled", "oblique"):
            errors = dict.fromkeys(LIMITS, 0.0)
            r.update(
                status="ok",
                accurate=True,
                errors=errors,
                blocks=[{"errors": errors}],
                raw_sha256=r["method"],
                oracle={"batch_calls": 2497, "n_grad": 19976, "n_density": 0},
            )
    with pytest.raises(ValueError, match="fallback stream"):
        verify(rows, ["c"], [1])
    parent = next(r for r in rows if r["method"] == "pooled")
    parent.update(status="timeout", accurate=False)
    parent.pop("raw_sha256")
    missing = unverified_fallbacks(verify(rows, ["c"], [1]))
    assert missing == [["c", 1, "oblique"]]


def test_infinite_diagnostic_survives_strict_json():
    import json

    from contenders_cascade.trial import archive_metrics

    original = {"ratios": [{"spread": float("inf"), "mean": 0.1}], "passed": False}
    encoded = json.dumps(archive_metrics(original), allow_nan=False)
    assert json.loads(encoded) == {
        "ratios": [{"spread": "inf", "mean": 0.1}],
        "passed": False,
    }
    assert original["ratios"][0]["spread"] == float("inf")


def test_frontier_pair_keys_round_trip():
    import json

    from contenders_cascade.trial import archive_metrics

    pairs = [{"gained": [("example", 2)], "lost": []}]
    assert archive_metrics(pairs) == json.loads(json.dumps(pairs))
    assert archive_metrics(pairs) != [{"gained": [["example", 1]], "lost": []}]
