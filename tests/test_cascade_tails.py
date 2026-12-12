import numpy as np
import pytest

from research.tails import reference as ref


def test_reference_identities():
    for _, data in ref.cases(ref.GENERATION):
        x = ref.independent(data, 2901, 25000)
        delta, _, r = ref.components(data, x)
        np.testing.assert_allclose(r.sum(1), 1, atol=1e-12)
        np.testing.assert_allclose(r.mean(0)[0], data["weight"], atol=0.012)
        sign = ((delta > 0) * r[:, :, None]).sum(0) / r.sum(0)[:, None]
        np.testing.assert_allclose(sign, 0.5, atol=0.03)
        u = ref.fdtr(data["d"], data["nu"], (delta**2).sum(2) / data["d"])
        for p in ref.QUANTILES:
            np.testing.assert_allclose(((u <= p) * r).sum(0) / r.sum(0), p, atol=0.03)


def test_wrong_shape_collapse_and_nonfinite():
    _, data = next(ref.cases(ref.GENERATION))
    x = ref.independent(data, 2)
    assert not ref.score(data, np.repeat(x[:1], len(x), axis=0))["accurate"]
    with pytest.raises(ValueError):
        ref.score(data, x[1:])
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        ref.score(data, x)


def test_scorer_respects_transform():
    _, data = next(ref.cases(ref.GENERATION))
    _, other = next(ref.cases(ref.GENERATION + 1))
    first = ref.score(data, ref.independent(data, 120))
    second = ref.score(other, ref.independent(other, 120))
    assert first["errors"] == pytest.approx(second["errors"])


def test_paired_summary_keeps_failures_and_rejects_bad_records():
    from research.tails.run import CANDIDATE, DESIGN, PARENT, summarize

    methods = [PARENT, CANDIDATE]
    rows = [
        {
            "case": "case",
            "method": method,
            "seed": seed,
            "status": "ok",
            "accurate": True,
            "seconds": 0.1,
            "n_draws": ref.N,
            "errors": dict.fromkeys(ref.LIMITS, 0.0),
        }
        for seed in DESIGN["seeds"]
        for method in methods
    ]
    rows[0].update(status="timeout", accurate=False)
    rows[-1].update(seconds=2.0)
    result = summarize(rows, ["case"], methods, ref.LIMITS)
    assert result["failures"] == {PARENT: 1}
    assert len(result["paired"][0]["lost"]) == 1
    assert len(result["paired"][-1]["gained"]) == 1
    assert result["paired"][-1]["lost"] == []
    with pytest.raises(ValueError):
        summarize(rows[:-1], ["case"], methods, ref.LIMITS)
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], ["case"], methods, ref.LIMITS)
    rows[1]["errors"]["mass"] = np.nan
    with pytest.raises(ValueError):
        summarize(rows, ["case"], methods, ref.LIMITS)


def test_separate_validation_seed(tmp_path):
    from research.tails.run import generation_seed

    output = tmp_path / "report"
    private = tmp_path / "seed"
    assert generation_seed(output, None) == ref.GENERATION
    with pytest.raises(ValueError):
        generation_seed(output, output / "private")
    generation_seed(output, private)
    assert private.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        generation_seed(output, private)


def test_gate_requires_heterogeneous_gain_and_preserves_every_deadline():
    from research.tails.review import issues
    from research.tails.run import CANDIDATE, DESIGN, PARENT

    pairs = [
        {"seconds": d, "base": PARENT, "candidate": CANDIDATE, "lost": [], "gained": []}
        for d in DESIGN["deadlines"]
    ]
    pairs[-1]["gained"] = [("shared_gap6_mass0.2", 147)]
    assert issues("tails", [], pairs)
    pairs[-1]["gained"] = [("different_gap6_mass0.2", 147)]
    assert not issues("tails", [], pairs)
    assert issues("tails", [{"method": "iid", "accurate": False}], pairs)
    pairs[0]["lost"] = [("shared_gap12_mass0.5", 369)]
    assert issues("tails", [], pairs)
    with pytest.raises(ValueError):
        issues("tails", [], pairs[:-1])
