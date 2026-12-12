# Eight Schools with unknown heterogeneity

This standalone research check uses one observed dataset in two coordinate systems. It leaves the fixed-scale study and official scoring unchanged. Three seeds per parameterization provide limited evidence about sampler reliability.

## Prepared Colab run

Use the existing research Python environment, runtime library paths and trusted checkout at `/content/apin`. The release broker must be current and the three Cascade executables must be under `target/cascade/release`. Run from a separate directory containing this folder's `posterior.stan`, its CmdStan executable `posterior` and its BridgeStan library `posterior_model.so`. Both binaries must have been built from this source. File hashes record identity but cannot establish build provenance. Choose a fresh output directory.

```bash
PYTHONPATH=/content/apin OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m research.schools.run --output /content/schools-results
```

The runner pins itself to the first available CPU and rotates the starting method. Each of v03, refresh, transport, CmdStan diagonal and dense NUTS, and nutpie sees the same Stan model. BlackJAX is omitted because the shared adapter defines a separate density for the fixed-scale model.

## Model and reference

The observations and known standard errors come from `research.design`. The model uses independent priors μ ~ Normal(0, 10) and τ ~ HalfNormal(5), with scales expressed as SDs. Each θ follows Normal(μ, τ) and each observation follows Normal(θ, σ). Raw columns are μ, log τ and either eight θ values or eight standard normals z with θ = μ + τz. Stan adds log τ for the change of variables. The half-normal normalization contributes only a constant.

Integrating out θ gives observation variances σ² + τ² conditional on μ. Completing the square in μ supplies its conditional moments and the marginal density of log τ. The reference integrates bin masses and first and second moments using 64-point Gauss–Legendre quadrature per interval from −35 to log 60. A second calculation conditions the joint Gaussian by matrix solves and integrates adaptively over τ from zero to infinity. The run stops if any bin integral differs by more than 1e-7 after matching constants and dividing by total mass.

## Reading the results

Expect 36 rows in `records.jsonl`. Keep errors and timeouts in the denominator. Each accurate row requires successful execution, 600 finite draws and all of these inclusive limits.

- Maximum absolute mean error in reference SD units ≤ 0.18 across μ, τ and θ₁ through θ₈.
- Maximum relative sample SD error ≤ 0.18 across the same ten quantities.
- Maximum absolute CDF error at log τ = −2, −1, 0, 1, 2 ≤ 0.06.
- Absolute error in P(τ < 1) ≤ 0.05.

These exploratory thresholds check selected marginals. Inspect divergences separately even on passing runs. A null count means unavailable. Each returned raw array is saved as a hashed NumPy file, including partial arrays when available. The manifest contains the reference, limits, seeds, setup time and SHA-256 hashes. Discard runs interrupted before all rows or with changed artifacts.

Wall seconds include worker startup where applicable, adaptation, sampling and extraction. They exclude scoring, file archival and nutpie setup. CmdStan and nutpie use one chain with 400 warmup iterations. The shared adapters apply a 15-second process limit to CmdStan and a 15-second budget with 100,000 evaluations to the Rust broker. Resident nutpie has no hard timeout. Accuracy is independent of elapsed time. Compare matched rows with those timing differences in mind.
