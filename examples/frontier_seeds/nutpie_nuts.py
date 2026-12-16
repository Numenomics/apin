"""Black-box nutpie adaptive NUTS baseline under single-core oracle metering."""
import inspect
import numpy as np
import nutpie
from nutpie.compiled_pyfunc import from_pyfunc


def approximate(oracle, budget, rng):
    dim = int(oracle.dim)

    def _logp_grad(x):
        lp, grad = oracle.log_density_gradient(np.asarray(x, dtype=np.float64))
        return float(lp), np.ascontiguousarray(grad, dtype=np.float64)

    base_seed = int(rng.integers(1, 2**31 - 1))

    def _make_logp():
        return lambda x, **_kw: _logp_grad(x)

    def _make_expand(*_a, **_kw):
        return lambda x, **_k: {"x": np.ascontiguousarray(x, dtype=np.float64).copy()}

    def _init_fn(seed=None):
        s = base_seed if seed is None else (int(seed) ^ base_seed) & 0x7FFFFFFF
        pt = np.random.default_rng(s).normal(0.0, 0.5, size=dim)
        if np.all(pt == 0.0):
            pt[0] = 0.25
        return np.ascontiguousarray(pt, dtype=np.float64)

    sig = inspect.signature(from_pyfunc).parameters
    kw = {"ndim": dim}
    if "make_logp_fn" in sig:
        kw["make_logp_fn"] = _make_logp
    elif "make_logp_func" in sig:
        kw["make_logp_func"] = _make_logp
    if "make_expand_fn" in sig:
        kw["make_expand_fn"] = _make_expand
    elif "make_expand_func" in sig:
        kw["make_expand_func"] = _make_expand
    if "expanded_dtypes" in sig:
        kw["expanded_dtypes"] = [np.dtype("float64")]
    elif "types" in sig:
        kw["types"] = [np.dtype("float64")]
    if "expanded_shapes" in sig:
        kw["expanded_shapes"] = [(dim,)]
    elif "shapes" in sig:
        kw["shapes"] = [(dim,)]
    if "expanded_names" in sig:
        kw["expanded_names"] = ["x"]
    elif "names" in sig:
        kw["names"] = ["x"]
    if "coords" in sig:
        kw["coords"] = {"d": np.arange(dim)}
    if "dims" in sig:
        kw["dims"] = {"x": ("d",)}
    if "make_initial_point_fn" in sig:
        kw["make_initial_point_fn"] = _init_fn

    compiled = from_pyfunc(**kw)
    seed_int = int(rng.integers(1, 2**31 - 1))
    # The broker owns the limits. Never change the package schedule or gradient.
    trace = nutpie.sample(compiled, cores=1, seed=seed_int, progress_bar=False)
    arr = np.asarray(trace.posterior["x"].values, dtype=np.float64).reshape(-1, dim)
    max_d = int(getattr(budget, "max_draws", 8000))
    if len(arr) > max_d:
        idx = np.linspace(0, len(arr) - 1, max_d).astype(int)
        arr = arr[idx]
    return arr, None
