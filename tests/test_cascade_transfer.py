import numpy as np
import pytest

from harness import reference
from research.transfer import CASES, columns, errors, peers, summarize


def test_external_names_and_reference_projections():
    ref = reference.load("low_dim_gauss_mix")
    values = {
        "mu": np.tile([-1.0, 2.0], (1, peers.N, 1)),
        "sigma": np.tile([0.7, 0.8], (peers.N, 1)),
        "theta": np.full(peers.N, 0.3),
    }
    draws = columns(values, ref.names)
    np.testing.assert_array_equal(draws[0], [-1.0, 2.0, 0.7, 0.8, 0.3])
    with pytest.raises(ValueError):
        columns(values, ["mu"])
    for case in CASES:
        ref = reference.load(case)
        draws = np.tile(ref.loc[: len(ref.names)], (peers.N, 1))
        result = errors(ref, draws)
        assert set(result["spread"]) == set(ref.series) - {"lp__"}
        np.testing.assert_allclose(list(result["spread"].values()), 1)
        np.testing.assert_allclose(
            list(result["mean"].values())[: len(ref.names)],
            np.abs(ref.stats["m1"][: len(ref.names)]),
        )
        with pytest.raises(ValueError):
            errors(ref, draws[:-1])


def test_incomplete_transfer_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        summarize([])
