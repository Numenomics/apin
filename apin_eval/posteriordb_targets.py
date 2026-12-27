"""Offline posteriordb pools and the boundary between Stan and scoring coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import numpy as np

from harness import models, reference
from harness.stan_targets import load_stan_target

POOL_DIR = models.ROOT / "models/reference/posteriordb"
PDB_SPLITS = models.posteriordb_splits()
PDB_CASE_IDS = PDB_SPLITS["posteriordb"] + PDB_SPLITS["posteriordb_holdout"]
PDB_V08_PROMOTED_CASE_IDS = tuple(models.PDB_V08_PROMOTED_DIMENSIONS)
ALL_PDB_CASE_IDS = PDB_CASE_IDS + PDB_V08_PROMOTED_CASE_IDS


@dataclass(frozen=True)
class PosteriorDBTarget:
    case_id: str
    param_names: tuple[str, ...]
    chains: np.ndarray

    @cached_property
    def stan(self):
        # Only sampling needs a compiler. Listing boards, building scorecards
        # and collecting runs use the shipped reference alone.
        target = load_stan_target(self.case_id.removeprefix("pdb_"))
        if target.dim != self.dim:
            raise ValueError(f"{self.case_id}: unexpected unconstrained dimension {target.dim}")
        return target

    @property
    def dim(self) -> int:
        return models.ALL_PDB_DIMENSIONS[self.case_id]

    @staticmethod
    def partition(block: int, n_chains: int = 10) -> np.ndarray:
        half = n_chains // 2
        return np.random.default_rng(block).permutation(n_chains).reshape(2, half)

    def halves(self, block: int) -> tuple[np.ndarray, np.ndarray]:
        """Whole chains only. Chains recur across blocks, never within a pair."""
        left, right = self.partition(block, self.chains.shape[0])
        return self.chains[left], self.chains[right]

    def referee(self, n_draws, secret, n_null):
        from .referee_v2 import RefereeV2, block_bootstrap_sampler

        a, b = self.halves(0)
        calib, ev = np.vstack(a), np.vstack(b)
        return RefereeV2.build(
            case_id=self.case_id, n_draws=n_draws, secret=secret, n_null=n_null, null_seed=18,
            ref_calib=calib, ref_eval=ev, null_sampler=block_bootstrap_sampler(a),
            shared_reference=False,
            shrink_cov=calib.shape[0] < calib.shape[1] + 2,
        )

    def block_references(self, ref, n_blocks):
        # Linear means can be computed once per chain, even for nonlinear functionals.
        means = np.stack([ref.functionals.means(ref.transform.transform(x), None) for x in self.chains])
        n_chains = self.chains.shape[0]
        indices = np.stack([self.partition(i, n_chains) for i in range(n_blocks)])
        pairs = means[indices].mean(axis=2)
        return pairs[:, 0], pairs[:, 1]

    def constrain(self, draws, bs=None):
        """Map unconstrained rows to reference order, preserving chains and weight alignment."""
        bs = self.stan.bs if bs is None else bs
        x = np.ascontiguousarray(draws, dtype=np.float64)
        if x.shape[-1] != bs.param_unc_num():
            raise ValueError(f"{self.case_id}: wrong unconstrained dimension")
        base_names = list(bs.param_names(include_tp=False, include_gq=False))
        need_tp = not all(name in base_names for name in self.param_names)
        names = list(bs.param_names(include_tp=need_tp, include_gq=False))
        indices = [names.index(name) for name in self.param_names]
        out = np.empty((*x.shape[:-1], len(indices)))
        flat = out.reshape(-1, len(indices))
        for i, row in enumerate(x.reshape(-1, x.shape[-1])):
            try:
                vals = bs.param_constrain(row, include_tp=need_tp, include_gq=False)
            except (RuntimeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{self.case_id}: cannot constrain draw {i}") from exc
            # Reject the run instead of silently dropping a failing weighted draw.
            flat[i] = vals[indices]
        if not np.isfinite(out).all():
            raise ValueError(f"{self.case_id}: nonfinite constrained draws")
        return out

    def trace_draws(self, draws, names, bs):
        """Metered peers return constrained Stan parameters, sometimes without TP."""
        if all(name in names for name in self.param_names):
            return draws[..., [names.index(name) for name in self.param_names]]
        # Recover transformed parameters (notably theta in noncentered eight schools).
        ordered = draws[..., [names.index(n) for n in bs.param_names()]]
        x = np.ascontiguousarray(ordered.reshape(-1, ordered.shape[-1]))
        try:
            u = np.stack([bs.param_unconstrain(row) for row in x])
        except RuntimeError as exc:
            raise ValueError(f"{self.case_id}: invalid Stan trace") from exc
        return self.constrain(u.reshape(*draws.shape[:-1], -1), bs)

    def materialize(self, out_dir: Path):
        """All package peers run the same original Stan program and data."""
        model = models.load()[self.case_id.removeprefix("pdb_")]
        out_dir.mkdir(parents=True, exist_ok=True)
        # Do not invalidate an existing compiled bundle just by touching its source.
        for name, source in (("model.stan", model.stan_file), ("data.json", model.data_file(fetch=not model.data_shipped))):
            dest = out_dir / name
            content = source.read_bytes()
            if not dest.is_file() or dest.read_bytes() != content:
                dest.write_bytes(content)
        return StanBundle(self.case_id, out_dir)


@dataclass(frozen=True)
class StanBundle:
    case_id: str
    out_dir: Path

    @cached_property
    def bs(self):
        import bridgestan
        from .eval_orchestrator import _precompiled_real_so

        library, _ = _precompiled_real_so(self.out_dir / "model.stan")
        return bridgestan.StanModel(str(library), str(self.out_dir / "data.json"), warn=False)


@cache
def get_posteriordb_target(case_id: str) -> PosteriorDBTarget:
    if case_id not in ALL_PDB_CASE_IDS:
        raise ValueError(f"unknown posteriordb case {case_id}")
    ref = reference.load(case_id.removeprefix("pdb_"))
    if ref is None:
        raise ValueError(f"{case_id}: missing reference summary")
    return load_pool(POOL_DIR / f"{case_id}.npz", ref.names)


def load_pool(path: Path, expected_names: list[str]) -> PosteriorDBTarget:
    """Validate a shipped archive without consulting a cache or the upstream submodule."""
    case_id = path.stem
    with np.load(path, allow_pickle=False) as pool:
        chains = np.asarray(pool["chains"], dtype=np.float64)
        names = tuple(pool["param_names"].tolist())
    is_legacy = case_id in PDB_CASE_IDS
    expected_tuple = tuple(expected_names)
    if is_legacy:
        names_ok = names == expected_tuple
        valid_shape = chains.shape == (10, 1000, len(names))
    else:
        # High-dimensional targets (>500D, e.g. 3845D BYM2) may score on a canonical named
        # coordinate subspace (subset of `expected_names`, analogous to BNN predictive space)
        # so both RefereeV2 whitening (M >= D + 2) and panel MMD calibration (>= 192/half)
        # remain well-conditioned and < 0.05 SD drift within the 1 MiB archive limit.
        names_ok = (
            names == expected_tuple
            if len(expected_tuple) <= 500
            else (len(names) >= 16 and len(names) == len(set(names)) and set(names).issubset(expected_tuple))
        )
        half_draws = (chains.shape[0] // 2) * chains.shape[1] if chains.ndim == 3 else 0
        valid_shape = (
            chains.ndim == 3
            and chains.shape[0] >= 4
            and chains.shape[0] % 2 == 0
            and half_draws >= 256
            and chains.shape[2] == len(names)
        )
    if not names_ok or not valid_shape or not np.isfinite(chains).all():
        raise ValueError(f"{case_id}: invalid reference names or chains {chains.shape}")
    chains.flags.writeable = False
    return PosteriorDBTarget(case_id, names, chains)
