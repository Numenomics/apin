from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from apin_eval import colab_orchestrator as co
from apin_eval.baselines._meter import _trace_phase_costs
from apin_eval.baselines.nutpie_adapter import run_nutpie_blackbox, run_nutpie_whitebox_stan


def test_native_nutpie_arguments_and_chain_count():
    sample = Mock(return_value=SimpleNamespace(posterior={"x": SimpleNamespace(values=np.zeros((6, 12, 1)))}))
    module = SimpleNamespace(sample=sample, compiled_pyfunc=SimpleNamespace(
        from_pyfunc=lambda ndim, make_logp_func, make_expand_func, types, shapes, names: object()))
    kw = dict(case_id="toy", chains=None, tune=None, draws=None, nutpie_module=module)
    for sub, stats in (
        run_nutpie_blackbox(dim=1, logp_grad=lambda x: (0.0, x), **kw),
        run_nutpie_whitebox_stan(stan_file="", timing_policy="warm", precompiled_model=object(), **kw),
    ):
        assert sub.status == "ok", sub.error
        assert stats.n_chains == 6 and stats.n_draws == 72
    for call in sample.call_args_list:
        assert set(call.kwargs) == {"cores", "seed", "progress_bar"}
    assert _trace_phase_costs(SimpleNamespace(sample_stats={"perf_counter_diff": [np.nan]})) == {}


def test_seed_alignment_when_middle_seed_failed():
    ref = SimpleNamespace(calibration_var=np.ones(1), functionals=SimpleNamespace(groups=["test"]))
    refs = SimpleNamespace(get=lambda cid: ref, block_references=lambda cid: np.zeros((2, 3, 1)))
    groups = {("toy", "peer"): [
        {"seed": 12, "status": "ok", "functional_means": [2.]},
        {"seed": 11, "status": "timeout"},
        {"seed": 10, "status": "ok", "functional_means": [1.]},
    ]}
    cell = {"status": {"ok": 2, "timeout": 1}, "reliability": "ok"}
    co._score_blocks({"base_seed": 10, "n_draws": 100}, refs, groups, {"toy": {"peer": cell}})
    assert cell["seed_bias_ess"] == [1., None, .25]
