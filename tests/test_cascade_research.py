import numpy as np
import pytest

from research.design import DESIGN, cases, independent, metrics, schools
from research.run import paired, schedule, summarize


def test_known_law_and_score():
    for _, data in cases(DESIGN["generation"]):
        draws = independent(data, 7, DESIGN["draws"])
        scores = metrics(data, draws)
        assert set(scores) == set(DESIGN["limits"])
        assert all(v >= 0 and np.isfinite(v) for v in scores.values())
        with pytest.raises(ValueError):
            metrics(data, draws[:-1])
        assert metrics(data, np.zeros_like(draws))["scale"] > 0.95


def test_schools_against_marginal_posterior():
    m, a = schools()
    v = np.array([15, 10, 16, 11, 9, 11, 10, 18]) ** 2 + 25
    variance = 1 / (0.01 + np.sum(1 / v))
    np.testing.assert_allclose(np.linalg.inv(a.T @ a)[0, 0], variance)
    np.testing.assert_allclose(
        m[0], variance * np.sum(np.array([28, 8, -3, 7, -1, 1, 18, 12]) / v)
    )


def test_deadlines_and_failed_pairs():
    names = ["correlated"]
    rows = [
        {
            "case": case,
            "method": m,
            "seed": s,
            "seconds": 1.0,
            "status": "ok",
            "errors": dict.fromkeys(DESIGN["limits"], 0.0),
        }
        for case, _, s, m in schedule([("correlated", {})])
    ]
    first = next(r for r in rows if r["method"] == "refresh")
    first.update(status="timeout", seconds=15, errors={})
    slow = next(
        r for r in rows if r["method"] == "quadratic" and r["seed"] != first["seed"]
    )
    slow["seconds"] = 2.0
    result = summarize(rows, names)
    assert result["15"]["refresh"]["pass"] == 2
    assert result["15"]["refresh"]["capped_seconds"] == pytest.approx(17 / 3)
    at_one = paired(rows, "quadratic", "refresh", 1)
    assert len(at_one["lost"]) == len(at_one["gained"]) == 1
    assert paired(rows, "quadratic", "refresh", 15)["gained"] == []
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:-1], names)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], names)
    slow["errors"]["mean"] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        summarize(rows, names)
