"""Protocol-tagged `Turing.jl` (`AdvancedHMC`) NUTS peer baseline adapter.

Runs Julia's `AdvancedHMC` (Turing.jl's HMC/NUTS engine) in an isolated Julia subprocess with:
- Exact timing split: Julia startup + JIT precompilation (`compile_seconds`) separated cleanly
  from per-chain adaptation (`warmup_seconds`) and post-warmup sampling (`sampling_seconds`).
- Ground-truth evaluation metering via `libapin_meter.so` (`Libdl.dlopen` calling BridgeStan's
  C ABI directly with zero Python callback overhead), plus AdvancedHMC's own leapfrog step counts,
  numerical-error divergence counts, and max-treedepth hit telemetry.
- Deterministic per-chain seeding, uniform `[-init_radius, init_radius]` initialization,
  `cpu-1` vs `cpu-N` thread pinning (`--threads=min(chains, cpu_cores_pinned)` with single-threaded
  BLAS to avoid N x N oversubscription), and child peak RSS (`max_rss_mb`) via `wait4`.
- Graceful prerequisite detection (`check_turing_prerequisites`, `is_turing_available`) so CI
  environments without Julia or Turing.jl skip cleanly with actionable install hints.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import RunSubmission
from ..rusage import run_with_rusage, valid_rss_mb
from . import BaselineProtocolMetadata, TimingPolicy, cpu_pin_env
from ._meter import MeterUnavailableError, compile_real_model, default_meter_path, envelope_json, read_data
from .numenomics_adapter import _read_meter_counts_ledger

_ORIG_SUBPROCESS_RUN = subprocess.run

TURING_REQUIRED_PACKAGES: tuple[str, ...] = ("AdvancedHMC", "LogDensityProblems")
TURING_OPTIONAL_PACKAGES: tuple[str, ...] = ("Turing",)

_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def derive_turing_chain_seeds(run_seed: int, n_chains: int) -> tuple[int, ...]:
    """Derive independent, deterministic positive 63-bit per-chain seeds via SplitMix64.

    Avoids adjacent-run seed collisions (e.g. `seed + c - 1` where run_seed=1 and run_seed=2
    would share 75% of chain seeds) while remaining 100% deterministic for `(run_seed, c)`.
    """
    n = max(1, int(n_chains))
    base = int(run_seed) & _MASK64
    seeds: list[int] = []
    for c in range(n):
        mixed = _splitmix64((base ^ ((c + 1) * 0xD6E8FEB86659FD93)) & _MASK64)
        mixed = _splitmix64((mixed ^ (base * 0xA0761D6478BD642F + c)) & _MASK64)
        val = (mixed & _MASK63) or 1
        seeds.append(int(val))
    return tuple(seeds)


class TuringUnavailableError(RuntimeError):
    """Raised when Julia or required Turing.jl / AdvancedHMC packages are unavailable."""


@dataclass(frozen=True)
class TuringPrerequisites:
    """Result of probing the host for a usable Julia + Turing/AdvancedHMC environment."""

    available: bool
    julia_bin: str | None
    julia_version: str | None
    julia_project: str | None
    packages: dict[str, str | None]
    reason: str | None = None

    @property
    def package_version(self) -> str:
        turing_v = self.packages.get("Turing")
        ahmc_v = self.packages.get("AdvancedHMC")
        parts = []
        if self.julia_version:
            parts.append(f"julia-{self.julia_version}")
        if turing_v:
            parts.append(f"Turing-{turing_v}")
        if ahmc_v:
            parts.append(f"AdvancedHMC-{ahmc_v}")
        return "+".join(parts) if parts else "unknown"


def discover_julia_binary(julia_bin: str | Path | None = None) -> Path | None:
    """Locate the `julia` executable from explicit path, `$APIN_JULIA_BIN`, `$JULIA_BIN`, or `$PATH`."""
    candidates: list[str] = []
    if julia_bin is not None:
        candidates.append(str(julia_bin))
    for env_key in ("APIN_JULIA_BIN", "JULIA_BIN"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            candidates.append(val)
    found = shutil.which("julia")
    if found:
        candidates.append(found)
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        resolved = shutil.which(raw)
        if resolved:
            return Path(resolved).resolve()
    return None


def resolve_julia_project(julia_project: str | Path | None = None) -> Path | None:
    """Locate an optional Julia project directory from explicit arg or `$APIN_TURING_JULIA_PROJECT`."""
    raw = julia_project if julia_project is not None else (os.environ.get("APIN_TURING_JULIA_PROJECT") or "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    return p if p.exists() else None


def check_turing_prerequisites(
    *,
    julia_bin: str | Path | None = None,
    julia_project: str | Path | None = None,
    require_turing_pkg: bool = False,
    timeout_seconds: float = 20.0,
) -> TuringPrerequisites:
    """Probe Julia binary and required Turing.jl / AdvancedHMC packages without raising."""
    jbin = discover_julia_binary(julia_bin)
    jproj = resolve_julia_project(julia_project)
    if jbin is None:
        return TuringPrerequisites(
            available=False,
            julia_bin=None,
            julia_version=None,
            julia_project=str(jproj) if jproj else None,
            packages={},
            reason=(
                "Julia executable not found (install Julia and ensure `julia` is on PATH or set $APIN_JULIA_BIN; "
                "then run `julia -e 'using Pkg; Pkg.add([\"Turing\", \"AdvancedHMC\", \"LogDensityProblems\"])'`)"
            ),
        )

    probe_code = (
        "using Pkg; "
        "deps = Dict(v.name => string(v.version) for (_, v) in Pkg.dependencies()); "
        "pkgs = [\"Turing\", \"AdvancedHMC\", \"LogDensityProblems\"]; "
        "println(\"JULIA_VERSION=\", VERSION); "
        "for p in pkgs; "
        "  ok = Base.find_package(p) !== nothing; "
        "  println(\"PKG:\", p, \"=\", ok ? get(deps, p, \"installed\") : \"MISSING\"); "
        "end"
    )
    cmd = [str(jbin), "--startup-file=no"]
    if jproj is not None:
        cmd.append(f"--project={jproj}")
    cmd.extend(["-e", probe_code])

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return TuringPrerequisites(
            available=False,
            julia_bin=str(jbin),
            julia_version=None,
            julia_project=str(jproj) if jproj else None,
            packages={},
            reason=f"failed to probe Julia ({type(exc).__name__}: {exc})",
        )

    if res.returncode != 0:
        return TuringPrerequisites(
            available=False,
            julia_bin=str(jbin),
            julia_version=None,
            julia_project=str(jproj) if jproj else None,
            packages={},
            reason=f"Julia probe failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-300:]}",
        )

    julia_ver: str | None = None
    pkgs: dict[str, str | None] = {}
    for line in (res.stdout or "").splitlines():
        s = line.strip()
        if s.startswith("JULIA_VERSION="):
            julia_ver = s.split("=", 1)[1].strip()
        elif s.startswith("PKG:"):
            body = s[4:]
            if "=" in body:
                k, v = body.split("=", 1)
                pkgs[k.strip()] = None if v.strip() == "MISSING" else v.strip()

    required = TURING_REQUIRED_PACKAGES + (TURING_OPTIONAL_PACKAGES if require_turing_pkg else ())
    missing = [p for p in required if not pkgs.get(p)]
    if missing:
        return TuringPrerequisites(
            available=False,
            julia_bin=str(jbin),
            julia_version=julia_ver,
            julia_project=str(jproj) if jproj else None,
            packages=pkgs,
            reason=(
                f"missing required Julia packages {missing}; install with: "
                "julia -e 'using Pkg; Pkg.add([\"Turing\", \"AdvancedHMC\", \"LogDensityProblems\"])'"
            ),
        )
    return TuringPrerequisites(
        available=True,
        julia_bin=str(jbin),
        julia_version=julia_ver,
        julia_project=str(jproj) if jproj else None,
        packages=pkgs,
        reason=None,
    )


def is_turing_available(
    *,
    julia_bin: str | Path | None = None,
    julia_project: str | Path | None = None,
    require_turing_pkg: bool = False,
) -> bool:
    """Return True if Julia and required Turing/AdvancedHMC packages are available."""
    return check_turing_prerequisites(
        julia_bin=julia_bin,
        julia_project=julia_project,
        require_turing_pkg=require_turing_pkg,
    ).available


@dataclass(frozen=True)
class TuringRunMetrics:
    """Timing, diagnostic, and protocol metadata for one Turing.jl / AdvancedHMC NUTS run."""

    case_id: str
    compile_seconds: float
    sample_seconds: float
    total_seconds: float
    n_chains: int
    n_draws: int
    divergences: int | None
    protocol: BaselineProtocolMetadata
    total_evals: int | None = None
    grad_evals: int | None = None
    density_evals: int | None = None
    warmup_seconds: float | None = None
    sampling_seconds: float | None = None
    warmup_evals: int | None = None
    sampling_evals: int | None = None
    max_treedepth_hits: int | None = None
    max_treedepth_pct: float | None = None
    max_rss_mb: float | None = None
    evals_source: str = "sampler_steps"


_JULIA_RUNNER_SCRIPT = r'''
using Libdl
using LinearAlgebra
using Random
using Statistics
using AdvancedHMC
using LogDensityProblems

struct BSModel
    lib::Ptr{Cvoid}
    handle::Ptr{Cvoid}
    dim::Int
    f_destruct::Ptr{Cvoid}
    f_free_err::Ptr{Cvoid}
    f_ld::Ptr{Cvoid}
    f_ldg::Ptr{Cvoid}
end

function bs_construct(so_path::String, data_str::String, seed::UInt32)
    lib = Libdl.dlopen(so_path, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)
    f_c = Libdl.dlsym(lib, :bs_model_construct)
    f_d = Libdl.dlsym(lib, :bs_model_destruct)
    f_free = Libdl.dlsym(lib, :bs_free_error_msg)
    f_unc = Libdl.dlsym(lib, :bs_param_unc_num)
    f_ld = Libdl.dlsym(lib, :bs_log_density)
    f_ldg = Libdl.dlsym(lib, :bs_log_density_gradient)
    err = Ref{Cstring}(C_NULL)
    data_arg = isempty(data_str) ? C_NULL : Base.unsafe_convert(Cstring, data_str)
    handle = GC.@preserve data_str ccall(
        f_c, Ptr{Cvoid}, (Ptr{Cchar}, Cuint, Ref{Cstring}),
        data_arg, seed, err
    )
    if handle == C_NULL
        msg = err[] == C_NULL ? "bs_model_construct returned NULL" : unsafe_string(err[])
        if err[] != C_NULL
            ccall(f_free, Cvoid, (Cstring,), err[])
        end
        Libdl.dlclose(lib)
        error("BridgeStan construct failed: " * msg)
    end
    dim = Int(ccall(f_unc, Cint, (Ptr{Cvoid},), handle))
    return BSModel(lib, handle, dim, f_d, f_free, f_ld, f_ldg)
end

function bs_destroy!(m::BSModel)
    if m.handle != C_NULL
        ccall(m.f_destruct, Cvoid, (Ptr{Cvoid},), m.handle)
    end
    if m.lib != C_NULL
        Libdl.dlclose(m.lib)
    end
end

struct BridgeStanProblem
    m::BSModel
end

LogDensityProblems.capabilities(::Type{BridgeStanProblem}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(p::BridgeStanProblem) = p.m.dim

function LogDensityProblems.logdensity(p::BridgeStanProblem, θ::AbstractVector{<:Real})
    x = θ isa Vector{Float64} ? θ : Float64.(θ)
    lp = Ref{Cdouble}(NaN)
    err = Ref{Cstring}(C_NULL)
    rc = ccall(
        p.m.f_ld, Cint,
        (Ptr{Cvoid}, Bool, Bool, Ptr{Cdouble}, Ref{Cdouble}, Ref{Cstring}),
        p.m.handle, true, true, x, lp, err
    )
    if err[] != C_NULL
        ccall(p.m.f_free_err, Cvoid, (Cstring,), err[])
    end
    return (rc == 0 && isfinite(lp[])) ? Float64(lp[]) : -Inf
end

function LogDensityProblems.logdensity_and_gradient(p::BridgeStanProblem, θ::AbstractVector{<:Real})
    x = θ isa Vector{Float64} ? θ : Float64.(θ)
    g = Vector{Float64}(undef, p.m.dim)
    lp = Ref{Cdouble}(NaN)
    err = Ref{Cstring}(C_NULL)
    rc = ccall(
        p.m.f_ldg, Cint,
        (Ptr{Cvoid}, Bool, Bool, Ptr{Cdouble}, Ref{Cdouble}, Ptr{Cdouble}, Ref{Cstring}),
        p.m.handle, true, true, x, lp, g, err
    )
    if err[] != C_NULL
        ccall(p.m.f_free_err, Cvoid, (Cstring,), err[])
    end
    if rc != 0 || !isfinite(lp[]) || !all(isfinite, g)
        fill!(g, 0.0)
        return -Inf, g
    end
    return Float64(lp[]), g
end

function _find_finite_init(rng::AbstractRNG, prob::BridgeStanProblem, init_radius::Float64)
    d = LogDensityProblems.dimension(prob)
    r = max(1e-6, init_radius)
    for _ in 1:100
        θ = (2.0 .* rand(rng, d) .- 1.0) .* r
        lp, g = LogDensityProblems.logdensity_and_gradient(prob, θ)
        if isfinite(lp) && all(isfinite, g)
            return θ
        end
    end
    return zeros(Float64, d)
end

function _make_nuts_kernel(eps::Float64, max_depth::Int)
    return AdvancedHMC.HMCKernel(
        AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(
            AdvancedHMC.Leapfrog(eps),
            AdvancedHMC.GeneralisedNoUTurn(max_depth=max_depth),
        )
    )
end

function _stat_int(st, key::Symbol, default::Int=0)
    return hasproperty(st, key) ? Int(getproperty(st, key)) : default
end

function _stat_bool(st, key::Symbol, default::Bool=false)
    return hasproperty(st, key) ? Bool(getproperty(st, key)) : default
end

function _run_single_chain(
    prob::BridgeStanProblem,
    chain_seed::Int,
    n_warmup::Int,
    n_samples::Int,
    metric_name::String,
    target_accept::Float64,
    max_depth::Int,
    init_radius::Float64,
)
    rng = MersenneTwister(chain_seed)
    d = LogDensityProblems.dimension(prob)
    θ0 = _find_finite_init(rng, prob, init_radius)
    metric = metric_name == "dense_e" ? DenseEuclideanMetric(d) : DiagEuclideanMetric(d)
    hamiltonian = Hamiltonian(metric, prob)
    eps0 = try
        find_good_stepsize(rng, hamiltonian, θ0)
    catch
        0.1
    end
    if !isfinite(eps0) || eps0 <= 0.0
        eps0 = 0.1
    end
    kernel = _make_nuts_kernel(eps0, max_depth)
    adaptor = StanHMCAdaptor(MassMatrixAdaptor(metric), StepSizeAdaptor(target_accept, kernel.τ.integrator))

    # Phase 1: Warmup / adaptation
    t_w0 = time_ns()
    if n_warmup > 0
        w_samples, w_stats = AdvancedHMC.sample(
            rng, hamiltonian, kernel, θ0, n_warmup, adaptor, n_warmup;
            drop_warmup=false, progress=false, verbose=false
        )
        θ_start = w_samples[end]
        # Build frozen post-warmup Hamiltonian and kernel from adapted metric and step size
        adapted_metric = AdvancedHMC.getM⁻¹(adaptor.pc)
        new_metric = metric_name == "dense_e" ? DenseEuclideanMetric(adapted_metric) : DiagEuclideanMetric(adapted_metric)
        adapted_eps = AdvancedHMC.getϵ(adaptor.ssa)
        if !isfinite(adapted_eps) || adapted_eps <= 0.0
            adapted_eps = eps0
        end
        hamiltonian = Hamiltonian(new_metric, prob)
        kernel = _make_nuts_kernel(adapted_eps, max_depth)
        warmup_evals = sum(_stat_int(st, :n_steps, 0) for st in w_stats)
    else
        θ_start = θ0
        warmup_evals = 0
    end
    warmup_s = (time_ns() - t_w0) * 1e-9

    # Phase 2: Post-warmup sampling (no adaptation)
    t_s0 = time_ns()
    samples, stats = AdvancedHMC.sample(
        rng, hamiltonian, kernel, θ_start, n_samples;
        progress=false, verbose=false
    )
    sampling_s = (time_ns() - t_s0) * 1e-9

    draws = Matrix{Float64}(undef, n_samples, d)
    for i in 1:n_samples
        @inbounds draws[i, :] = samples[i]
    end
    sampling_evals = sum(_stat_int(st, :n_steps, 0) for st in stats)
    divs = sum(_stat_bool(st, :numerical_error, false) ? 1 : 0 for st in stats)
    td_hits = sum(_stat_int(st, :tree_depth, 0) >= max_depth ? 1 : 0 for st in stats)
    return (
        draws=draws,
        warmup_s=warmup_s,
        sampling_s=sampling_s,
        warmup_evals=warmup_evals,
        sampling_evals=sampling_evals,
        divs=divs,
        td_hits=td_hits,
    )
end

function _write_json_meta(path::String, kv::Vector{Pair{String, Any}})
    open(path, "w") do io
        write(io, "{\n")
        for (idx, (k, v)) in enumerate(kv)
            comma = idx < length(kv) ? "," : ""
            if v isa String
                esc = replace(replace(v, "\\" => "\\\\"), "\"" => "\\\"")
                write(io, "  \"$k\": \"$esc\"$comma\n")
            elseif v isa Bool
                write(io, "  \"$k\": $(v ? "true" : "false")$comma\n")
            elseif v === nothing
                write(io, "  \"$k\": null$comma\n")
            else
                write(io, "  \"$k\": $v$comma\n")
            end
        end
        write(io, "}\n")
    end
end

function main()
    t_compile_0 = time_ns()
    lib_path = ARGS[1]
    data_file = ARGS[2]
    out_draws = ARGS[3]
    out_meta = ARGS[4]
    n_chains = parse(Int, ARGS[5])
    n_warmup = parse(Int, ARGS[6])
    n_samples = parse(Int, ARGS[7])
    seed = parse(Int, ARGS[8])
    metric_name = ARGS[9]
    target_accept = parse(Float64, ARGS[10])
    max_depth = parse(Int, ARGS[11])
    init_radius = parse(Float64, ARGS[12])
    reset_meter = ARGS[13] == "1"
    chain_seeds = [parse(Int, s) for s in split(ARGS[14], ",") if !isempty(strip(s))]
    if length(chain_seeds) != n_chains
        error("chain_seeds length $(length(chain_seeds)) != n_chains $n_chains")
    end

    data_str = isfile(data_file) ? read(data_file, String) : ""
    model = bs_construct(lib_path, data_str, UInt32(seed & 0xffffffff))
    prob = BridgeStanProblem(model)
    d = model.dim

    # Tiny untimed JIT precompile pass (excluded from warmup/sampling wall time)
    jit_seed = Int(xor(UInt64(chain_seeds[1]), UInt64(0x517cc1b727220a95)) & UInt64(0x7fff_ffff_ffff_ffff))
    _ = _run_single_chain(prob, jit_seed, 2, 2, metric_name, target_accept, min(max_depth, 3), init_radius)

    # Reset apin-meter counters after JIT precompile so precompile evals are not charged to sampling
    if reset_meter
        f_reset = Libdl.dlsym(model.lib, :apin_meter_reset_counts; throw_error=false)
        if f_reset !== nothing && f_reset != C_NULL
            ccall(f_reset, Cvoid, ())
        end
    end
    compile_s = (time_ns() - t_compile_0) * 1e-9

    t_sample_0 = time_ns()
    results = Vector{Any}(undef, n_chains)
    if Threads.nthreads() > 1 && n_chains > 1
        Threads.@threads for c in 1:n_chains
            results[c] = _run_single_chain(
                prob, chain_seeds[c], n_warmup, n_samples,
                metric_name, target_accept, max_depth, init_radius
            )
        end
    else
        for c in 1:n_chains
            results[c] = _run_single_chain(
                prob, chain_seeds[c], n_warmup, n_samples,
                metric_name, target_accept, max_depth, init_radius
            )
        end
    end
    sample_s = (time_ns() - t_sample_0) * 1e-9

    t_extract_0 = time_ns()
    # Write flat C-order float64 (n_chains, n_samples, dim)
    open(out_draws, "w") do io
        for c in 1:n_chains
            mat = results[c].draws
            for i in 1:n_samples
                for j in 1:d
                    write(io, Float64(mat[i, j]))
                end
            end
        end
    end

    bs_destroy!(model)
    extract_s = (time_ns() - t_extract_0) * 1e-9

    # Phase timing aggregation:
    # - serial (nthreads == 1): exact sum across chains
    # - single parallel wave (nthreads >= n_chains): max across concurrent chains
    # - multi-wave (1 < nthreads < n_chains): omit split (null) rather than undercounting
    if Threads.nthreads() <= 1 || n_chains == 1
        warmup_s = sum(r.warmup_s for r in results)
        sampling_s = sum(r.sampling_s for r in results)
    elseif Threads.nthreads() >= n_chains
        warmup_s = maximum(r.warmup_s for r in results)
        sampling_s = maximum(r.sampling_s for r in results)
    else
        warmup_s = nothing
        sampling_s = nothing
    end
    warmup_evals = sum(r.warmup_evals for r in results)
    sampling_evals = sum(r.sampling_evals for r in results)
    divs = sum(r.divs for r in results)
    td_hits = sum(r.td_hits for r in results)
    total_draws = n_chains * n_samples
    td_pct = total_draws > 0 ? round(100.0 * td_hits / total_draws; digits=4) : 0.0

    _write_json_meta(out_meta, Pair{String, Any}[
        "dim" => d,
        "n_chains" => n_chains,
        "n_samples" => n_samples,
        "compile_seconds" => compile_s,
        "sample_seconds" => sample_s,
        "extract_seconds" => extract_s,
        "warmup_seconds" => warmup_s,
        "sampling_seconds" => sampling_s,
        "warmup_evals" => warmup_evals,
        "sampling_evals" => sampling_evals,
        "total_evals" => warmup_evals + sampling_evals,
        "divergences" => divs,
        "max_treedepth_hits" => td_hits,
        "max_treedepth_pct" => td_pct,
        "julia_threads" => Threads.nthreads(),
    ])
end

main()
'''


def _parse_turing_draws(draws_path: Path, n_chains: int, n_samples: int, dim: int) -> np.ndarray:
    """Read raw IEEE-754 little-endian float64 `(C, N, D)` array written by the Julia runner."""
    expected = int(n_chains) * int(n_samples) * int(dim)
    arr = np.fromfile(draws_path, dtype="<f8")
    if arr.size != expected:
        raise RuntimeError(
            f"Turing.jl draws buffer size {arr.size} != expected {n_chains}x{n_samples}x{dim}={expected}"
        )
    return arr.reshape(int(n_chains), int(n_samples), int(dim))


def run_turing_baseline(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | Mapping[str, Any] | None = None,
    real_so: str | Path | None = None,
    meter_so: str | Path | None = None,
    max_evals: int = 0,
    run_id: int = 0,
    method_id: str = "turing_nuts",
    chains: int = 4,
    warmup: int = 1000,
    samples: int = 1000,
    seed: int = 1,
    metric: str = "diag_e",
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    init_radius: float = 2.0,
    timing_policy: TimingPolicy = "warm",
    cpu_cores_pinned: int = 1,
    timeout_seconds: float = 300.0,
    cpu_affinity: Sequence[int] | None = None,
    julia_bin: str | Path | None = None,
    julia_project: str | Path | None = None,
    bridgestan_module: Any | None = None,
    prereqs: TuringPrerequisites | None = None,
) -> tuple[RunSubmission, TuringRunMetrics, np.ndarray | None]:
    """Run Turing.jl (`AdvancedHMC`) NUTS on a Stan/BridgeStan target in an isolated Julia subprocess.

    Returns `(RunSubmission, TuringRunMetrics, draws_chains_3d_or_None)`.
    Draws are in unconstrained BridgeStan coordinates `(C, N, D)`, matching `nutpie`, `walnutpie`,
    and `numenomics` metered Stan runners.
    """
    if metric not in {"diag_e", "dense_e"}:
        raise ValueError(f"metric must be 'diag_e' or 'dense_e', got {metric!r}")

    pr = prereqs or check_turing_prerequisites(julia_bin=julia_bin, julia_project=julia_project)
    if not pr.available or not pr.julia_bin:
        raise TuringUnavailableError(pr.reason or "Turing.jl / AdvancedHMC prerequisites not met")

    hw_profile = "cpu-1" if int(cpu_cores_pinned) == 1 else "cpu-N"
    julia_threads = min(max(1, int(chains)), max(1, int(cpu_cores_pinned)))
    protocol = BaselineProtocolMetadata(
        adapter="turing_advancedhmc",
        access_contract="blackbox",
        timing_policy=timing_policy,
        package_version=pr.package_version,
        git_sha=None,
        cpu_cores_pinned=int(cpu_cores_pinned),
        hardware_profile=hw_profile,
        parent_clock_used=True,
        extra=(
            ("metric", metric),
            ("target_accept", f"{float(target_accept):g}"),
            ("max_treedepth", str(int(max_treedepth))),
            ("init_radius", f"{float(init_radius):g}"),
            ("julia_threads", str(julia_threads)),
        ),
    )

    t_parent_0 = time.perf_counter()
    so_compile_s = 0.0
    if real_so is not None:
        resolved_real_so = Path(real_so).resolve()
    else:
        t_c0 = time.perf_counter()
        resolved_real_so = compile_real_model(stan_file, bridgestan_module)
        so_compile_s = time.perf_counter() - t_c0

    resolved_meter: Path | None = None
    if meter_so is not None:
        cand = Path(meter_so).resolve()
        if cand.is_file():
            resolved_meter = cand
    else:
        cand = default_meter_path()
        if cand.is_file():
            resolved_meter = cand.resolve()

    if int(max_evals) > 0 and resolved_meter is None:
        raise MeterUnavailableError(
            f"Turing.jl evaluation budget max_evals={int(max_evals)} requires libapin_meter.so "
            "(build with `cargo build --release -p apin-meter`); refusing unmetered fallback"
        )

    env = os.environ.copy()
    env.update(cpu_pin_env(cpu_cores_pinned, stan_threads=(int(cpu_cores_pinned) > 1)))
    # Keep nested BLAS/OpenMP single-threaded to avoid N x N oversubscription across Julia threads.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["JULIA_NUM_THREADS"] = str(julia_threads)

    with tempfile.TemporaryDirectory(prefix="apin_turing_") as tmp:
        tmp_dir = Path(tmp)
        script_path = tmp_dir / "run_turing_nuts.jl"
        script_path.write_text(_JULIA_RUNNER_SCRIPT, encoding="utf-8")
        out_draws = tmp_dir / "draws.f64"
        out_meta = tmp_dir / "meta.json"
        counts_file = tmp_dir / "meter_counts.json"

        data_payload: str
        if resolved_meter is not None:
            lib_to_load = resolved_meter
            env["APIN_METER_REAL_SO"] = str(resolved_real_so)
            env["APIN_METER_MAX_EVALS"] = str(max(0, int(max_evals)))
            env["APIN_METER_COUNTS_FILE"] = str(counts_file)
            parsed_data = dict(data_file) if isinstance(data_file, Mapping) else read_data(data_file)
            data_payload = envelope_json(resolved_real_so, parsed_data)
            reset_flag = "1"
        else:
            lib_to_load = resolved_real_so
            if isinstance(data_file, Mapping):
                data_payload = json.dumps(dict(data_file))
            elif data_file is not None and Path(data_file).is_file():
                data_payload = Path(data_file).read_text(encoding="utf-8")
            else:
                data_payload = ""
            reset_flag = "0"

        data_payload_file = tmp_dir / "payload.json"
        data_payload_file.write_text(data_payload, encoding="utf-8")

        chain_seeds = derive_turing_chain_seeds(int(seed), int(chains))
        chain_seeds_csv = ",".join(str(s) for s in chain_seeds)

        cmd = [str(pr.julia_bin), "--startup-file=no", f"--threads={julia_threads}"]
        if pr.julia_project:
            cmd.append(f"--project={pr.julia_project}")
        cmd.extend(
            [
                str(script_path),
                str(lib_to_load),
                str(data_payload_file),
                str(out_draws),
                str(out_meta),
                str(int(chains)),
                str(int(warmup)),
                str(int(samples)),
                str(int(seed)),
                metric,
                f"{float(target_accept):g}",
                str(int(max_treedepth)),
                f"{float(init_radius):g}",
                reset_flag,
                chain_seeds_csv,
            ]
        )

        launch_cmd = cmd
        if cpu_affinity:
            taskset = shutil.which("taskset")
            if taskset:
                cpu_csv = ",".join(str(int(c)) for c in cpu_affinity)
                launch_cmd = [taskset, "-c", cpu_csv, *cmd]

        t_run_0 = time.perf_counter()
        try:
            if subprocess.run is _ORIG_SUBPROCESS_RUN:
                res = run_with_rusage(
                    launch_cmd,
                    env=env,
                    timeout=timeout_seconds,
                    start_new_session=True,
                )
            else:
                res = subprocess.run(
                    launch_cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
        except subprocess.TimeoutExpired as exc:
            total_s = time.perf_counter() - t_parent_0
            timeout_rss = valid_rss_mb(getattr(exc, "max_rss_mb", None))
            return (
                RunSubmission(
                    case_id=case_id,
                    method_id=method_id,
                    run_id=int(run_id),
                    wall_seconds=float(total_s),
                    status="timeout",
                    error=f"Turing.jl timed out after {timeout_seconds}s",
                    max_rss_mb=timeout_rss,
                ),
                TuringRunMetrics(
                    case_id=case_id,
                    compile_seconds=float(so_compile_s),
                    sample_seconds=0.0,
                    total_seconds=float(total_s),
                    n_chains=int(chains),
                    n_draws=0,
                    divergences=None,
                    protocol=protocol,
                    max_rss_mb=timeout_rss,
                ),
                None,
            )

        proc_wall_s = time.perf_counter() - t_run_0
        run_rss_mb = valid_rss_mb(getattr(res, "max_rss_mb", None))
        if res.returncode != 0 or not out_meta.is_file() or not out_draws.is_file():
            total_s = time.perf_counter() - t_parent_0
            err_tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-600:]
            return (
                RunSubmission(
                    case_id=case_id,
                    method_id=method_id,
                    run_id=int(run_id),
                    wall_seconds=float(total_s),
                    status="crash",
                    error=f"Turing.jl failed (rc={res.returncode}): {err_tail}",
                    max_rss_mb=run_rss_mb,
                ),
                TuringRunMetrics(
                    case_id=case_id,
                    compile_seconds=float(so_compile_s),
                    sample_seconds=0.0,
                    total_seconds=float(total_s),
                    n_chains=int(chains),
                    n_draws=0,
                    divergences=None,
                    protocol=protocol,
                    max_rss_mb=run_rss_mb,
                ),
                None,
            )

        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        dim = int(meta["dim"])
        draws_3d = _parse_turing_draws(out_draws, int(chains), int(samples), dim)
        draws_2d = draws_3d.reshape(-1, dim)

        jit_compile_s = float(meta.get("compile_seconds") or 0.0)
        sample_s = float(meta.get("sample_seconds") or 0.0)
        extract_s = max(0.0, float(meta.get("extract_seconds") or 0.0))
        if sample_s <= 0.0:
            sample_s = max(0.0, proc_wall_s - jit_compile_s - extract_s)
        # Reconcile cold overhead against parent-measured subprocess wall time so Julia process
        # startup + `using AdvancedHMC, LogDensityProblems` imports before `main()` are never
        # omitted from `compile_seconds` or `total_seconds`.
        startup_plus_jit_s = max(jit_compile_s, max(0.0, proc_wall_s - sample_s - extract_s))
        total_compile_s = float(so_compile_s + startup_plus_jit_s)
        total_s = float(max(total_compile_s + sample_s + extract_s, so_compile_s + proc_wall_s))
        wall_s = total_s if timing_policy == "cold" else sample_s

        meter_ledger = _read_meter_counts_ledger(counts_file) if resolved_meter is not None else None
        budget_exceeded = False
        if resolved_meter is not None:
            if meter_ledger is None:
                return (
                    RunSubmission(
                        case_id=case_id,
                        method_id=method_id,
                        run_id=int(run_id),
                        wall_seconds=float(wall_s),
                        status="crash",
                        error="Turing.jl metered run missing authoritative apin-meter counts ledger",
                        max_rss_mb=run_rss_mb,
                    ),
                    TuringRunMetrics(
                        case_id=case_id,
                        compile_seconds=total_compile_s,
                        sample_seconds=float(sample_s),
                        total_seconds=float(total_s),
                        n_chains=int(chains),
                        n_draws=0,
                        divergences=None,
                        protocol=protocol,
                        max_rss_mb=run_rss_mb,
                        evals_source="apin_meter",
                    ),
                    None,
                )
            grad_evals = int(meter_ledger.get("grad_equiv_evals", meter_ledger.get("log_density_grad_calls", 0)))
            density_evals = int(meter_ledger.get("log_density_calls", 0))
            total_evals = int(meter_ledger.get("total_evals", grad_evals + density_evals))
            budget_exceeded = int(meter_ledger.get("budget_rejects", 0)) > 0
            evals_source = "apin_meter"
        else:
            total_evals = int(meta.get("total_evals") or 0)
            grad_evals = total_evals
            density_evals = 0
            evals_source = "sampler_steps"

        # Multi-wave guard (1 < julia_threads < chains): omit undercounted max-chain phase split.
        observed_threads = int(meta.get("julia_threads") or julia_threads)
        multi_wave = 1 < observed_threads < int(chains)
        warmup_phase_s = (
            None
            if multi_wave or meta.get("warmup_seconds") is None
            else float(meta["warmup_seconds"])
        )
        sampling_phase_s = (
            None
            if multi_wave or meta.get("sampling_seconds") is None
            else float(meta["sampling_seconds"])
        )

        divs = int(meta["divergences"]) if meta.get("divergences") is not None else None
        td_hits = int(meta["max_treedepth_hits"]) if meta.get("max_treedepth_hits") is not None else None
        td_pct = (
            float(meta["max_treedepth_pct"])
            if meta.get("max_treedepth_pct") is not None
            else (round(100.0 * td_hits / draws_2d.shape[0], 4) if (td_hits is not None and draws_2d.shape[0] > 0) else None)
        )
        oracle_counts: dict[str, int] = {}
        if grad_evals > 0:
            oracle_counts["log_density_gradient"] = grad_evals
        if density_evals > 0:
            oracle_counts["log_density"] = density_evals
        if meter_ledger is not None and "budget_rejects" in meter_ledger:
            oracle_counts["budget_rejects"] = int(meter_ledger["budget_rejects"])

        sub = RunSubmission(
            case_id=case_id,
            method_id=method_id,
            run_id=int(run_id),
            wall_seconds=float(wall_s),
            status="invalid" if budget_exceeded else "ok",
            draws=draws_2d,
            log_weights=None,
            lp=None,
            oracle_counts=oracle_counts,
            error="budget_exceeded: meter refused evaluations past max_evals" if budget_exceeded else None,
            chains=draws_3d,
            max_rss_mb=run_rss_mb,
        )
        metrics = TuringRunMetrics(
            case_id=case_id,
            compile_seconds=total_compile_s,
            sample_seconds=float(sample_s),
            total_seconds=float(total_s),
            n_chains=int(chains),
            n_draws=int(draws_2d.shape[0]),
            divergences=divs,
            protocol=protocol,
            total_evals=total_evals,
            grad_evals=grad_evals,
            density_evals=density_evals,
            warmup_seconds=warmup_phase_s,
            sampling_seconds=sampling_phase_s,
            warmup_evals=int(meta["warmup_evals"]) if meta.get("warmup_evals") is not None else None,
            sampling_evals=int(meta["sampling_evals"]) if meta.get("sampling_evals") is not None else None,
            max_treedepth_hits=td_hits,
            max_treedepth_pct=td_pct,
            max_rss_mb=run_rss_mb,
            evals_source=evals_source,
        )
        return sub, metrics, draws_3d


def run_turing_metered_stan(
    *,
    case_id: str,
    stan_file: str | Path,
    data_file: str | Path | None = None,
    real_so: str | Path | None = None,
    meter_so: str | Path | None = None,
    max_evals: int = 0,
    chains: int = 4,
    warmup: int = 1000,
    draws: int = 1000,
    seed: int = 1,
    run_id: int = 0,
    cpu_cores_pinned: int = 1,
    metric: str = "diag_e",
    target_accept: float | None = None,
    max_treedepth: int | None = None,
    init_radius: float | None = None,
    timeout_seconds: float = 300.0,
    cpu_affinity: Sequence[int] | None = None,
    julia_bin: str | Path | None = None,
    julia_project: str | Path | None = None,
) -> dict[str, Any]:
    """Orchestrator-ready wrapper returning a raw peer row dict for `turing_nuts`."""
    sub, met, draws_3d = run_turing_baseline(
        case_id=case_id,
        stan_file=stan_file,
        data_file=data_file,
        real_so=real_so,
        meter_so=meter_so,
        max_evals=max_evals,
        run_id=run_id,
        method_id="turing_nuts",
        chains=chains,
        warmup=warmup,
        samples=draws,
        seed=seed,
        metric=metric,
        target_accept=0.8 if target_accept is None else float(target_accept),
        max_treedepth=10 if max_treedepth is None else int(max_treedepth),
        init_radius=2.0 if init_radius is None else float(init_radius),
        timing_policy="warm",
        cpu_cores_pinned=cpu_cores_pinned,
        timeout_seconds=timeout_seconds,
        cpu_affinity=cpu_affinity,
        julia_bin=julia_bin,
        julia_project=julia_project,
    )
    out: dict[str, Any] = {
        "status": sub.status,
        "draws": draws_3d,
        "wall_seconds": sub.wall_seconds,
        "compile_seconds": met.compile_seconds,
        "sample_seconds": met.sample_seconds,
        "total_seconds": met.total_seconds,
        "evals": met.total_evals,
        "grad_evals": met.grad_evals,
        "density_evals": met.density_evals,
        "divergences": met.divergences,
        "evals_source": met.evals_source,
        "error": sub.error,
    }
    if met.warmup_seconds is not None:
        out["warmup_seconds"] = met.warmup_seconds
    if met.sampling_seconds is not None:
        out["sampling_seconds"] = met.sampling_seconds
    if met.warmup_evals is not None:
        out["warmup_evals"] = met.warmup_evals
    if met.sampling_evals is not None:
        out["sampling_evals"] = met.sampling_evals
    if met.max_treedepth_hits is not None:
        out["max_treedepth_hits"] = met.max_treedepth_hits
    if met.max_treedepth_pct is not None:
        out["max_treedepth_pct"] = met.max_treedepth_pct
    if met.max_rss_mb is not None:
        out["max_rss_mb"] = met.max_rss_mb
    return out


__all__ = [
    "TURING_OPTIONAL_PACKAGES",
    "TURING_REQUIRED_PACKAGES",
    "TuringPrerequisites",
    "TuringRunMetrics",
    "TuringUnavailableError",
    "check_turing_prerequisites",
    "derive_turing_chain_seeds",
    "discover_julia_binary",
    "is_turing_available",
    "resolve_julia_project",
    "run_turing_baseline",
    "run_turing_metered_stan",
]
