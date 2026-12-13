"""Independent, precompiled peers for APIN's known-law development study."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from research.design import DESIGN, SIGMA, Y, independent

N, W = DESIGN["draws"], DESIGN["warmup"]
LIMIT = max(DESIGN["deadlines"])


def cmdstan(folder, data, seed, *, dense=False):
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "draws.csv"
        model = Path(tmp) / "data.json"
        model.write_text(json.dumps(data))
        command = [
            str(folder / "posterior"),
            "sample",
            f"num_samples={N}",
            f"num_warmup={W}",
            "adapt",
            "delta=0.8",
            "algorithm=hmc",
            "engine=nuts",
            "metric=dense_e" if dense else "metric=diag_e",
            "data",
            f"file={model}",
            "random",
            f"seed={seed}",
            "output",
            f"file={csv}",
            "refresh=0",
            "sig_figs=17",
        ]
        subprocess.run(command, capture_output=True, timeout=LIMIT, check=True)
        lines = [l for l in csv.read_text().splitlines() if l and not l.startswith("#")]
        labels = lines[0].split(",")
        rows = np.loadtxt(lines[1:], delimiter=",")
        return rows[:, [labels.index(f"x.{i + 1}") for i in range(data["d"])]], {
            "divergences": int(rows[:, labels.index("divergent__")].sum()),
            "sampling_steps": int(rows[:, labels.index("n_leapfrog__")].sum()),
        }


def prepare_nutpie(folder):
    import nutpie
    from nutpie import _lib
    from nutpie.compile_stan import CompiledStanModel

    compiled = CompiledStanModel(
        code=(folder / "posterior.stan").read_text(),
        library=_lib.StanLibrary(str(folder / "posterior_model.so")),
        dims={},
        _coords={},
        model_name="posterior",
        model=None,
        data=None,
    )

    def sample(data, seed):
        model = compiled.with_data(seed=seed, **data)
        trace = nutpie.sample(
            model,
            chains=1,
            cores=1,
            tune=W,
            draws=N,
            seed=seed,
            progress_bar=False,
            save_warmup=False,
            target_accept=0.8,
        )
        draws = np.asarray(trace.posterior["x"].values).reshape(N, data["d"])
        stats = trace.sample_stats
        extra = {"divergences": int(stats["diverging"].values.sum())}
        if "n_steps" in stats:
            extra["sampling_steps"] = int(stats["n_steps"].values.sum())
        return draws, extra

    return sample


def blackjax_density(data):
    import jax.numpy as jnp

    def density(x):
        z = jnp.asarray(data["transform"]) @ (x - jnp.asarray(data["center"]))
        kind = data["kind"]
        if kind == 1:
            return -0.5 * (5 + len(x)) * jnp.log1p(z @ z / 5)
        if kind == 2:
            p = data["weight"]
            return jnp.logaddexp(
                jnp.log(p) - 0.5 * (z[0] + 4) ** 2,
                jnp.log1p(-p) - 0.5 * (z[0] - 4) ** 2,
            ) - 0.5 * (z[1:] @ z[1:])
        if kind == 3:
            return -0.5 * (
                (z[0] / 3) ** 2 + (len(x) - 1) * z[0] + jnp.exp(-z[0]) * (z[1:] @ z[1:])
            )
        if kind == 4:
            z = z.at[1].add(-0.8 * (z[0] ** 2 - 1))
        if kind == 5:
            return -0.5 * (
                (x[0] / 10) ** 2
                + jnp.sum(((x[1:] - x[0]) / 5) ** 2)
                + jnp.sum(((Y - x[1:]) / SIGMA) ** 2)
            )
        return -0.5 * (z @ z)

    return density


def check_density(folder, data, logp):
    import bridgestan
    import jax
    import jax.numpy as jnp

    model = bridgestan.StanModel(
        str(folder / "posterior_model.so"), data=json.dumps(data)
    )
    offset = None
    for point in independent(data, 839, 4):
        lp, g = model.log_density_gradient(np.ascontiguousarray(point))
        other, grad = jax.value_and_grad(logp)(jnp.array(point))
        np.testing.assert_allclose(grad, g, atol=1e-7, rtol=1e-8)
        if offset is None:
            offset = lp - float(other)
        np.testing.assert_allclose(lp - float(other), offset, atol=1e-7, rtol=1e-8)


def prepare_blackjax(folder, data):
    import blackjax
    import jax

    jax.config.update("jax_enable_x64", True)
    logp = blackjax_density(data)
    check_density(folder, data, logp)
    warm = blackjax.window_adaptation(blackjax.nuts, logp, target_acceptance_rate=0.8)

    def trajectory(key):
        a, b, c = jax.random.split(key, 3)
        (state, params), _ = warm.run(
            a, jax.random.uniform(b, (data["d"],), minval=-2.0, maxval=2.0), num_steps=W
        )
        kernel = blackjax.nuts(logp, **params)

        def step(state, k):
            state, info = kernel.step(k, state)
            return state, (
                state.position,
                info.is_divergent,
                info.num_integration_steps,
            )

        return jax.lax.scan(step, state, jax.random.split(c, N))[1]

    compiled = jax.jit(trajectory).lower(jax.random.PRNGKey(0)).compile()

    def sample(data, seed):
        x, div, steps = compiled(jax.random.PRNGKey(seed))
        return np.asarray(x), {
            "divergences": int(np.asarray(div).sum()),
            "sampling_steps": int(np.asarray(steps).sum()),
        }

    return sample


def rust(folder, method, data, seed):
    from apin_eval.broker import run_native_executable_via_broker

    binary = (
        Path(__file__).resolve().parents[1]
        / "target"
        / "cascade"
        / "release"
        / "numenomics-worker"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.json"
        path.write_text(json.dumps(data))
        out = run_native_executable_via_broker(
            binary,
            extra_args=("{fd}", "{dim}", "--arm", method),
            so_path=folder / "posterior_model.so",
            data_path=path,
            max_draws=N,
            max_evaluations=DESIGN["evaluations_cascade"],
            max_seconds=LIMIT,
            seed=seed,
            strict_sandbox=False,
        )
        return out.draws, {
            "status": out.status,
            "reason": out.error,
            "oracle": out.oracle_counts,
            "broker_seconds": out.wall_seconds,
        }
