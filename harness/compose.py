"""Automated cross-lane composition (C1 warmup + C2 transition kernel + C3 nonlinear transport -> O).

Composes any combination of C1, C2, and C3 lane submission files into a single,
self-contained, lint-clean Track O submission (`approximate(oracle, budget, rng)`).
Uses static AST renaming (no `exec`, `eval`, or `compile`) so the composed file
passes `harness.logdensity.lint_source()` and runs inside the Landlock/seccomp
worker sandbox.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import logdensity

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ComposeSpec:
    c1_path: Path | None = None
    c2_path: Path | None = None
    c3_path: Path | None = None
    warmup_fraction: float = 0.50


def default_lane_start(lane: str, *, root: Path = ROOT) -> Path:
    return root / "autoresearch" / "lanes" / lane / "start.py"


def _extract_requires(source: str) -> list[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "requires":
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, (list, tuple)):
                            return [str(x) for x in val]
                    except Exception:
                        pass
    return ["grad"]


def _split_imports_and_body(source: str) -> tuple[list[str], list[ast.stmt]]:
    """Separate imports (and __future__ imports) from module body statements."""
    tree = ast.parse(source)
    imports: list[str] = []
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.unparse(node))
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and not body
        ):
            # Drop top-level module docstring
            continue
        else:
            body.append(node)
    return imports, body


def _top_level_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for n in ast.walk(tgt):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        names.add(n.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


class _PrefixRenamer(ast.NodeTransformer):
    """Rename module-global bindings to `<prefix><name>` while leaving local variables intact."""

    def __init__(self, prefix: str, globals_to_rename: set[str]):
        self.prefix = prefix
        self.globals_to_rename = globals_to_rename
        self._scope_stack: list[set[str]] = []

    def _is_shadowed(self, name: str) -> bool:
        return any(name in scope for scope in self._scope_stack)

    def _rename(self, name: str) -> str:
        return f"{self.prefix}{name}"

    def _collect_locals(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        locs: set[str] = set()
        args = node.args
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            locs.add(a.arg)
        if args.vararg:
            locs.add(args.vararg.arg)
        if args.kwarg:
            locs.add(args.kwarg.arg)
        declared_global: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Global):
                declared_global.update(sub.names)
        for sub in node.body:
            for inner in ast.walk(sub):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    if inner.id not in declared_global:
                        locs.add(inner.id)
                elif isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    locs.add(inner.name)
        return locs - declared_global

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self._visit_args(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        self._scope_stack.append(self._collect_locals(node))
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack.pop()
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self._visit_args(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        self._scope_stack.append(self._collect_locals(node))
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack.pop()
        return node

    def _visit_args(self, args: ast.arguments) -> ast.arguments:
        args = copy.copy(args)
        args.defaults = [self.visit(d) for d in args.defaults]
        args.kw_defaults = [None if d is None else self.visit(d) for d in args.kw_defaults]
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            if a.annotation is not None:
                a.annotation = self.visit(a.annotation)
        if args.vararg and args.vararg.annotation is not None:
            args.vararg.annotation = self.visit(args.vararg.annotation)
        if args.kwarg and args.kwarg.annotation is not None:
            args.kwarg.annotation = self.visit(args.kwarg.annotation)
        return args

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        # Inside class body, method names are attributes, not global renames; push empty scope so
        # nested FunctionDefs are not renamed while references to module globals ARE renamed.
        self._scope_stack.append(set())
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack.pop()
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:
        return ast.Global(names=[self._rename(n) if n in self.globals_to_rename else n for n in node.names])

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.globals_to_rename and not self._is_shadowed(node.id):
            return ast.copy_location(ast.Name(id=self._rename(node.id), ctx=node.ctx), node)
        return node


def _namespace_source(source: str, prefix: str) -> tuple[list[str], str]:
    imports, body = _split_imports_and_body(source)
    top_names = _top_level_names(body) - {"requires"}
    filtered_body: list[ast.stmt] = []
    for stmt in body:
        # Drop `requires = ...` from component slices (merged at top of composed file)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "requires"
        ):
            continue
        filtered_body.append(stmt)
    renamer = _PrefixRenamer(prefix, top_names)
    renamed_mod = ast.Module(body=[renamer.visit(copy.deepcopy(s)) for s in filtered_body], type_ignores=[])
    ast.fix_missing_locations(renamed_mod)
    return imports, ast.unparse(renamed_mod)


def compose_sources(
    *,
    c1_source: str,
    c2_source: str,
    c3_source: str | None = None,
    warmup_fraction: float = 0.50,
    provenance: dict[str, str] | None = None,
) -> str:
    """Compose C1 (warmup), C2 (kernel), and optional C3 (transport) into a Track O submission."""
    if not (0.10 <= warmup_fraction <= 0.85):
        raise ValueError(f"warmup_fraction must be in [0.10, 0.85], got {warmup_fraction}")

    reqs: list[str] = []
    for src in [c1_source, c2_source] + ([c3_source] if c3_source is not None else []):
        for r in _extract_requires(src):
            if r not in reqs:
                reqs.append(r)

    c1_imports, c1_code = _namespace_source(c1_source, "_c1_")
    c2_imports, c2_code = _namespace_source(c2_source, "_c2_")
    c3_imports: list[str] = []
    c3_code = ""
    if c3_source is not None:
        c3_imports, c3_code = _namespace_source(c3_source, "_c3_")

    seen_imports: set[str] = set()
    merged_imports: list[str] = []
    for imp in ["import math", "from dataclasses import dataclass", "import numpy as np"] + c1_imports + c2_imports + c3_imports:
        if imp not in seen_imports:
            seen_imports.add(imp)
            merged_imports.append(imp)

    prov_lines = [f"#   {k}: {v}" for k, v in sorted((provenance or {}).items())]
    header = "\n".join(
        [
            '"""Auto-composed Track O submission (C1 warmup + C2 transition kernel'
            + (" + C3 transport" if c3_source is not None else "")
            + ')."""',
            "",
            *prov_lines,
            "from __future__ import annotations",
            "",
            *merged_imports,
            "",
            f"requires = {reqs!r}",
            f"_COMPOSE_WARMUP_FRACTION = {float(warmup_fraction)!r}",
            f"_COMPOSE_HAS_C3 = {c3_source is not None!r}",
            "",
        ]
    )

    sections = [
        header,
        "# === C1: Warmup & Preconditioning ===",
        c1_code,
        "",
        "# === C2: Transition Kernel ===",
        c2_code,
        "",
    ]
    if c3_source is not None:
        sections.extend(["# === C3: Nonlinear Transport ===", c3_code, ""])

    glue = '''
# === Composed Track O Driver ===

@dataclass
class _ComposeBudget:
    max_evaluations: int
    max_draws: int
    max_seconds: float


@dataclass
class _ComposeChain:
    position: np.ndarray
    aux: Any


class _ComposeMeterOracle:
    """Metered view over the parent oracle that counts calls and forwards dimension/gradient API."""

    def __init__(self, base, limit: int):
        self._base = base
        self.dim = int(base.dim)
        self.limit = int(limit)
        self.calls_used = 0

    def _consume(self, n: int = 1) -> None:
        if self.calls_used + n > self.limit:
            raise RuntimeError("composed stage evaluation budget exhausted")
        self.calls_used += n

    def log_density(self, x):
        self._consume(1)
        return self._base.log_density(x)

    def log_density_gradient(self, x):
        self._consume(1)
        return self._base.log_density_gradient(x)


class _ComposeTransportOracle:
    """Pullback oracle in latent z-space for a C3 diffeomorphism."""

    def __init__(self, base, tuning):
        self._base = base
        self._tuning = tuning
        self.dim = int(base.dim)

    def log_density(self, z):
        theta, log_det = _c3_forward(self._tuning, z)
        lp = float(self._base.log_density(theta))
        return lp + float(log_det)

    def log_density_gradient(self, z):
        theta, log_det = _c3_forward(self._tuning, z)
        lp, g_theta = self._base.log_density_gradient(theta)
        g_z = _c3_pullback_grad(self._tuning, z, g_theta)
        return float(lp) + float(log_det), np.asarray(g_z, dtype=np.float64)


def _compose_choose_per_step(rem_evals: int, max_draws: int) -> tuple[int, int]:
    """Pick fixed (n_draws, evals_per_step) power-of-two schedule before sampling starts."""
    max_draws = max(2, int(max_draws))
    rem_evals = max(4, int(rem_evals))
    per_step = 2
    for cand in (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2):
        if rem_evals // cand >= min(max_draws, 64):
            per_step = cand
            break
    n_draws = min(max_draws, max(2, rem_evals // per_step))
    return n_draws, per_step


def approximate(oracle, budget, rng):
    """Run optional C3 transport -> C1 warmup -> C2 transition kernel inside `budget`."""
    total_evals = int(budget.max_evaluations)
    max_draws = int(budget.max_draws)
    warmup_evals = max(16, int(total_evals * _COMPOSE_WARMUP_FRACTION))
    warmup_evals = min(warmup_evals, max(16, total_evals - max(32, total_evals // 4)))

    meter = _ComposeMeterOracle(oracle, total_evals)
    c3_tuning = None
    work_oracle = meter

    if _COMPOSE_HAS_C3:
        c3_evals = max(8, warmup_evals // 2)
        c3_budget = _ComposeBudget(
            max_evaluations=c3_evals,
            max_draws=max(2, max_draws // 2),
            max_seconds=getattr(budget, "max_seconds", 60.0),
        )
        c3_meter = _ComposeMeterOracle(meter, c3_evals)
        c3_tuning, _z0 = _c3_adapt_transport(c3_meter, c3_budget, rng)
        work_oracle = _ComposeTransportOracle(meter, c3_tuning)

    c1_evals = max(8, warmup_evals - meter.calls_used)
    c1_budget = _ComposeBudget(
        max_evaluations=c1_evals,
        max_draws=max(2, max_draws),
        max_seconds=getattr(budget, "max_seconds", 60.0),
    )
    c1_meter = _ComposeMeterOracle(work_oracle, c1_evals)
    metric, x0 = _c1_adapt_metric(c1_meter, c1_budget, rng)

    rem_evals = max(4, total_evals - meter.calls_used)
    n_draws, per_step = _compose_choose_per_step(rem_evals, max_draws)
    warmup_state = {
        "eps": float(metric["eps"]),
        "inv_m": np.asarray(metric["inv_m"], dtype=np.float64),
        "x0": np.asarray(x0, dtype=np.float64),
        "evals_per_step": int(per_step),
    }
    kernel_tuning, state0, _weights, _aux_spec = _c2_init_kernel(warmup_state, rng)
    pos, aux = state0
    pos = np.asarray(pos, dtype=np.float64)

    draws = []
    for _ in range(n_draws):
        if total_evals - meter.calls_used < 2:
            break
        step_budget = min(per_step, total_evals - meter.calls_used)
        step_oracle = _ComposeMeterOracle(work_oracle, step_budget)
        chain = _ComposeChain(position=pos, aux=aux)
        try:
            next_pos, next_aux = _c2_transition(kernel_tuning, chain, step_oracle, rng)
        except RuntimeError:
            break
        pos = np.asarray(next_pos, dtype=np.float64)
        aux = next_aux
        if _COMPOSE_HAS_C3 and c3_tuning is not None:
            theta, _lj = _c3_forward(c3_tuning, pos)
            draws.append(np.asarray(theta, dtype=np.float64, copy=True))
        else:
            draws.append(np.array(pos, dtype=np.float64, copy=True))

    if len(draws) < 2:
        raise RuntimeError("composed sampler produced fewer than 2 draws")
    return np.stack(draws), None
'''
    sections.append(glue.lstrip("\n"))
    composed = "\n".join(sections)
    # Validate syntax & AST lint immediately so bad compositions fail fast.
    logdensity.check_imports(composed)
    return composed


def compose_files(
    spec: ComposeSpec,
    *,
    out_path: Path | None = None,
    root: Path = ROOT,
) -> tuple[str, dict[str, Any]]:
    """Load C1, C2, and optional C3 files (defaulting to lane starters) and compose them."""
    c1_file = spec.c1_path or default_lane_start("C1", root=root)
    c2_file = spec.c2_path or default_lane_start("C2", root=root)
    c3_file = spec.c3_path

    c1_src = Path(c1_file).read_text(encoding="utf-8")
    c2_src = Path(c2_file).read_text(encoding="utf-8")
    c3_src = Path(c3_file).read_text(encoding="utf-8") if c3_file is not None else None

    prov = {
        "c1": f"{c1_file} (sha256:{hashlib.sha256(c1_src.encode()).hexdigest()[:12]})",
        "c2": f"{c2_file} (sha256:{hashlib.sha256(c2_src.encode()).hexdigest()[:12]})",
    }
    if c3_file is not None and c3_src is not None:
        prov["c3"] = f"{c3_file} (sha256:{hashlib.sha256(c3_src.encode()).hexdigest()[:12]})"

    code = compose_sources(
        c1_source=c1_src,
        c2_source=c2_src,
        c3_source=c3_src,
        warmup_fraction=spec.warmup_fraction,
        provenance=prov,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(code, encoding="utf-8")

    meta = {
        "c1": str(c1_file),
        "c2": str(c2_file),
        "c3": str(c3_file) if c3_file else None,
        "warmup_fraction": spec.warmup_fraction,
        "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "out": str(out_path) if out_path else None,
    }
    return code, meta


def write_ablation_matrix(
    *,
    c1_path: Path | None,
    c2_path: Path | None,
    c3_path: Path | None,
    out_dir: Path,
    warmup_fraction: float = 0.50,
    root: Path = ROOT,
) -> list[dict[str, Any]]:
    """Generate the full ablation matrix comparing candidate components against lane starters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    variants: list[tuple[str, ComposeSpec]] = [
        ("baseline_c1_c2", ComposeSpec(None, None, None, warmup_fraction)),
    ]
    if c1_path is not None:
        variants.append(("c1_only", ComposeSpec(c1_path, None, None, warmup_fraction)))
    if c2_path is not None:
        variants.append(("c2_only", ComposeSpec(None, c2_path, None, warmup_fraction)))
    if c3_path is not None:
        variants.append(("c3_only", ComposeSpec(None, None, c3_path, warmup_fraction)))
    if c1_path is not None and c2_path is not None:
        variants.append(("c1_c2", ComposeSpec(c1_path, c2_path, None, warmup_fraction)))
    if c1_path is not None and c3_path is not None:
        variants.append(("c1_c3", ComposeSpec(c1_path, None, c3_path, warmup_fraction)))
    if c2_path is not None and c3_path is not None:
        variants.append(("c2_c3", ComposeSpec(None, c2_path, c3_path, warmup_fraction)))
    if c1_path is not None and c2_path is not None and c3_path is not None:
        variants.append(("c1_c2_c3", ComposeSpec(c1_path, c2_path, c3_path, warmup_fraction)))

    manifest: list[dict[str, Any]] = []
    for name, spec in variants:
        _, meta = compose_files(spec, out_path=out_dir / f"{name}.py", root=root)
        manifest.append({"variant": name, **meta})
    return manifest
