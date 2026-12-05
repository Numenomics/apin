"""Automated cross-lane composition (C1 warmup + C2 transition kernel + C3 nonlinear transport -> O).

Composes any combination of C1, C2, and C3 lane submission files into a single,
self-contained, lint-clean Track O submission (`approximate(oracle, budget, rng)`).
Uses static AST renaming with proper lexical scoping and namespaced imports (no `exec`,
`eval`, or `compile`) so the composed file passes `harness.logdensity.check_imports()`
and runs inside the Landlock/seccomp worker sandbox.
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


def _split_imports_and_body(source: str, prefix: str) -> tuple[list[str], list[ast.stmt], set[str]]:
    """Separate imports from body, namespacing imported aliases with `prefix` to prevent collisions."""
    tree = ast.parse(source)
    imports: list[str] = []
    body: list[ast.stmt] = []
    imported_names: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, ast.Import):
            new_aliases: list[ast.alias] = []
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                if "." in a.name and a.asname is None:
                    # `import a.b` binds `a`; keep module import unaliased only for dotted root
                    imports.append(ast.unparse(ast.Import(names=[ast.alias(name=a.name, asname=None)])))
                else:
                    imported_names.add(bound)
                    new_aliases.append(ast.alias(name=a.name, asname=f"{prefix}{bound}"))
            if new_aliases:
                imports.append(ast.unparse(ast.Import(names=new_aliases)))
        elif isinstance(node, ast.ImportFrom):
            new_aliases = []
            for a in node.names:
                if a.name == "*":
                    imports.append(ast.unparse(node))
                    new_aliases = []
                    break
                bound = a.asname or a.name
                imported_names.add(bound)
                new_aliases.append(ast.alias(name=a.name, asname=f"{prefix}{bound}"))
            if new_aliases:
                imports.append(
                    ast.unparse(ast.ImportFrom(module=node.module, names=new_aliases, level=node.level))
                )
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and not body
        ):
            continue
        else:
            body.append(node)
    return imports, body, imported_names


def _store_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    for n in ast.walk(target):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
    return names


def _top_level_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                names.update(_store_names(tgt))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


def _collect_scope_locals(stmts: list[ast.stmt], args: ast.arguments | None = None) -> set[str]:
    """Collect local variable bindings in the immediate lexical scope without crossing nested scopes."""
    locs: set[str] = set()
    declared_global: set[str] = set()
    declared_nonlocal: set[str] = set()

    if args is not None:
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            locs.add(a.arg)
        if args.vararg:
            locs.add(args.vararg.arg)
        if args.kwarg:
            locs.add(args.kwarg.arg)

    def walk_same_scope(node: ast.AST) -> None:
        if isinstance(node, ast.Global):
            declared_global.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            declared_nonlocal.update(node.names)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            locs.add(node.name)
            # Default values & decorators evaluate in enclosing scope, body in nested scope
            for d in node.decorator_list:
                walk_same_scope(d)
            for d in node.args.defaults:
                walk_same_scope(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    walk_same_scope(d)
            return
        if isinstance(node, ast.ClassDef):
            locs.add(node.name)
            for b in node.bases:
                walk_same_scope(b)
            for d in node.decorator_list:
                walk_same_scope(d)
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                walk_same_scope(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    walk_same_scope(d)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Only the outermost generator's iter is evaluated in the enclosing scope
            if node.generators:
                walk_same_scope(node.generators[0].iter)
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            locs.add(node.name)
        if isinstance(node, ast.Import):
            for a in node.names:
                locs.add(a.asname or a.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    locs.add(a.asname or a.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            locs.add(node.id)
        for child in ast.iter_child_nodes(node):
            walk_same_scope(child)

    for s in stmts:
        walk_same_scope(s)
    return locs - declared_global - declared_nonlocal


class _PrefixRenamer(ast.NodeTransformer):
    """Rename module-global & imported bindings to `<prefix><name>` with full lexical scoping."""

    def __init__(self, prefix: str, globals_to_rename: set[str]):
        self.prefix = prefix
        self.globals_to_rename = globals_to_rename
        # Each frame is (names, is_class_scope). Nested functions, lambdas, and comprehension
        # bodies skip class-scope frames per Python's lexical scoping rules (S7).
        self._scope_stack: list[tuple[set[str], bool]] = []

    def _is_shadowed(self, name: str) -> bool:
        return any(name in names for names, _is_cls in self._scope_stack)

    def _without_class_scopes(self) -> list[tuple[set[str], bool]]:
        return [(names, False) for names, is_cls in self._scope_stack if not is_cls]

    def _rename(self, name: str) -> str:
        return f"{self.prefix}{name}"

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

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        # Decorators, defaults, and annotations evaluate in the enclosing scope (including class scope!).
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self._visit_args(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        # Function body skips any enclosing class-body scopes per Python scoping rules.
        saved_stack = self._scope_stack
        self._scope_stack = [*self._without_class_scopes(), (_collect_scope_locals(node.body, node.args), False)]
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack = saved_stack
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self._visit_args(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        saved_stack = self._scope_stack
        self._scope_stack = [*self._without_class_scopes(), (_collect_scope_locals(node.body, node.args), False)]
        node.body = [self.visit(s) for s in node.body]
        self._scope_stack = saved_stack
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        node = copy.copy(node)
        node.args = self._visit_args(node.args)
        saved_stack = self._scope_stack
        self._scope_stack = [*self._without_class_scopes(), (_collect_scope_locals([], node.args), False)]
        node.body = self.visit(node.body)
        self._scope_stack = saved_stack
        return node

    def _visit_comprehension(self, node: ast.AST, generators: list[ast.comprehension], visit_elts) -> ast.AST:
        # Per Python lexical scoping: outermost generator iter is evaluated in enclosing scope
        # (including class scope!), while comprehension body & inner generators skip class scopes.
        comp_scope: set[str] = set()
        new_gens: list[ast.comprehension] = []
        saved_stack = self._scope_stack
        for idx, gen in enumerate(generators):
            new_gen = copy.copy(gen)
            if idx == 0:
                new_gen.iter = self.visit(gen.iter)
                self._scope_stack = [*self._without_class_scopes(), (comp_scope, False)]
            else:
                new_gen.iter = self.visit(gen.iter)
            comp_scope.update(_store_names(gen.target))
            new_gen.target = self.visit(gen.target)
            new_gen.ifs = [self.visit(cond) for cond in gen.ifs]
            new_gens.append(new_gen)
        if not generators:
            self._scope_stack = [*self._without_class_scopes(), (comp_scope, False)]
        visit_elts(new_gens)
        self._scope_stack = saved_stack
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        node = copy.copy(node)

        def _finish(gens: list[ast.comprehension]) -> None:
            node.generators = gens
            node.elt = self.visit(node.elt)

        return self._visit_comprehension(node, node.generators, _finish)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        node = copy.copy(node)

        def _finish(gens: list[ast.comprehension]) -> None:
            node.generators = gens
            node.elt = self.visit(node.elt)

        return self._visit_comprehension(node, node.generators, _finish)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        node = copy.copy(node)

        def _finish(gens: list[ast.comprehension]) -> None:
            node.generators = gens
            node.elt = self.visit(node.elt)

        return self._visit_comprehension(node, node.generators, _finish)

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        node = copy.copy(node)

        def _finish(gens: list[ast.comprehension]) -> None:
            node.generators = gens
            node.key = self.visit(node.key)
            node.value = self.visit(node.value)

        return self._visit_comprehension(node, node.generators, _finish)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node = copy.copy(node)
        if not self._scope_stack and node.name in self.globals_to_rename:
            node.name = self._rename(node.name)
        # Resolve class header (bases, keywords, decorators) in the enclosing scope (including outer class!).
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        # Nested class bodies do NOT inherit outer class-body scopes in Python (S7):
        # drop any outer `is_class_scope=True` frames before pushing this class's own frame.
        bound_in_class: set[str] = set()
        saved_stack = self._scope_stack
        self._scope_stack = [*self._without_class_scopes(), (bound_in_class, True)]
        new_body: list[ast.stmt] = []
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                new_body.append(self.visit(stmt))
                bound_in_class.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                stmt_copy = copy.copy(stmt)
                stmt_copy.value = self.visit(stmt.value)
                for tgt in stmt.targets:
                    bound_in_class.update(_store_names(tgt))
                new_body.append(stmt_copy)
            elif isinstance(stmt, ast.AnnAssign):
                stmt_copy = copy.copy(stmt)
                stmt_copy.annotation = self.visit(stmt.annotation)
                if stmt.value is not None:
                    stmt_copy.value = self.visit(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    bound_in_class.add(stmt.target.id)
                new_body.append(stmt_copy)
            else:
                new_body.append(self.visit(stmt))
        self._scope_stack = saved_stack
        node.body = new_body
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:
        return ast.Global(names=[self._rename(n) if n in self.globals_to_rename else n for n in node.names])

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.globals_to_rename and not self._is_shadowed(node.id):
            return ast.copy_location(ast.Name(id=self._rename(node.id), ctx=node.ctx), node)
        return node


def _namespace_source(source: str, prefix: str) -> tuple[list[str], str]:
    imports, body, imported_names = _split_imports_and_body(source, prefix)
    top_names = (_top_level_names(body) | imported_names) - {"requires"}
    filtered_body: list[ast.stmt] = []
    for stmt in body:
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
    for imp in (
        [
            "import math",
            "from dataclasses import dataclass",
            "from typing import Any",
            "import numpy as np",
            "from scipy.special import ndtr as _compose_ndtr",
        ]
        + c1_imports
        + c2_imports
        + c3_imports
    ):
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
    """Metered view over the parent oracle supporting scalar and batch density/gradient APIs."""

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

    def log_density_batch(self, xs):
        arr = np.asarray(xs, dtype=np.float64)
        n = int(arr.shape[0])
        self._consume(n)
        if hasattr(self._base, "log_density_batch"):
            return np.asarray(self._base.log_density_batch(arr), dtype=np.float64)
        return np.array([float(self._base.log_density(arr[i])) for i in range(n)], dtype=np.float64)

    def log_density_gradient_batch(self, xs):
        arr = np.asarray(xs, dtype=np.float64)
        n = int(arr.shape[0])
        self._consume(n)
        if hasattr(self._base, "log_density_gradient_batch"):
            lps, gs = self._base.log_density_gradient_batch(arr)
            return np.asarray(lps, dtype=np.float64), np.asarray(gs, dtype=np.float64)
        lps = np.empty(n, dtype=np.float64)
        gs = np.empty((n, self.dim), dtype=np.float64)
        for i in range(n):
            lp, g = self._base.log_density_gradient(arr[i])
            lps[i] = float(lp)
            gs[i] = np.asarray(g, dtype=np.float64)
        return lps, gs


class _ComposeTransportOracle:
    """Pullback oracle in latent z-space for a C3 diffeomorphism (scalar and batch)."""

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

    def log_density_batch(self, zs):
        arr = np.asarray(zs, dtype=np.float64)
        n = int(arr.shape[0])
        thetas = np.empty((n, self.dim), dtype=np.float64)
        ldjs = np.empty(n, dtype=np.float64)
        for i in range(n):
            th, ldj = _c3_forward(self._tuning, arr[i])
            thetas[i] = np.asarray(th, dtype=np.float64)
            ldjs[i] = float(ldj)
        return np.asarray(self._base.log_density_batch(thetas), dtype=np.float64) + ldjs

    def log_density_gradient_batch(self, zs):
        arr = np.asarray(zs, dtype=np.float64)
        n = int(arr.shape[0])
        thetas = np.empty((n, self.dim), dtype=np.float64)
        ldjs = np.empty(n, dtype=np.float64)
        for i in range(n):
            th, ldj = _c3_forward(self._tuning, arr[i])
            thetas[i] = np.asarray(th, dtype=np.float64)
            ldjs[i] = float(ldj)
        lps, g_thetas = self._base.log_density_gradient_batch(thetas)
        g_zs = np.empty((n, self.dim), dtype=np.float64)
        for i in range(n):
            g_zs[i] = np.asarray(_c3_pullback_grad(self._tuning, arr[i], g_thetas[i]), dtype=np.float64)
        return np.asarray(lps, dtype=np.float64) + ldjs, g_zs


def _compose_extract_diag_inv_m(metric: dict, dim: int) -> np.ndarray:
    """Validate C1 metric dict and extract diagonal inv_m, rejecting unsupported dense/low-rank metrics."""
    if not isinstance(metric, dict) or "eps" not in metric:
        raise ValueError("C1 adapt_metric must return a dict containing 'eps'")
    if "inv_m_chol" in metric:
        raise ValueError(
            "Composed C1->C2 driver does not support dense 'inv_m_chol' C1 metrics "
            "(C2 warmup_state only accepts diagonal 'inv_m')."
        )
    if "inv_m_diag" in metric:
        if metric.get("low_rank_u") is not None or metric.get("low_rank_eigs") is not None:
            raise ValueError(
                "Composed C1->C2 driver does not support low-rank C1 metrics "
                "(C2 warmup_state only accepts diagonal 'inv_m')."
            )
        inv_m = np.asarray(metric["inv_m_diag"], dtype=np.float64)
    elif "inv_m" in metric:
        inv_m = np.asarray(metric["inv_m"], dtype=np.float64)
    else:
        raise ValueError("C1 metric dict must contain 'inv_m' or diagonal 'inv_m_diag'")
    if inv_m.shape != (dim,) or not np.all(np.isfinite(inv_m)) or not np.all(inv_m > 0.0):
        raise ValueError(f"C1 diagonal inv_m must be finite positive shape ({dim},)")
    return inv_m


def _compose_sample_aux(aux_spec, walkers: int, dim: int, is_1d: bool, rng):
    """Draw stationary initial aux from the full C2 aux_spec grammar (including rademacher & uniform_01)."""
    if aux_spec is None or aux_spec == "none":
        return None
    if isinstance(aux_spec, str):
        if aux_spec in ("standard_normal", "normal", "normal_momentum"):
            spec = {"kind": "normal"}
        elif aux_spec in ("unit_sphere", "rademacher", "uniform_01"):
            spec = {"kind": aux_spec}
        else:
            raise ValueError(f"unsupported aux_spec string: {aux_spec!r}")
    elif isinstance(aux_spec, dict):
        spec = aux_spec
    else:
        raise ValueError(f"unsupported aux_spec type: {type(aux_spec).__name__}")

    kind = spec.get("kind", "none")
    if kind == "none":
        return None
    if kind == "normal":
        shape = (dim,) if is_1d else (walkers, dim)
        mean = np.asarray(spec.get("mean", 0.0), dtype=np.float64)
        if "diag" in spec:
            return mean + rng.standard_normal(shape) * np.sqrt(np.asarray(spec["diag"], dtype=np.float64))
        if "cov" in spec:
            chol = np.linalg.cholesky(np.asarray(spec["cov"], dtype=np.float64))
            return mean + (rng.standard_normal(shape) @ chol.T)
        return mean + rng.standard_normal(shape)
    if kind == "unit_sphere":
        d = int(spec.get("dim", dim))
        shape = (d,) if is_1d else (walkers, d)
        z = rng.standard_normal(shape)
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return z / norms
    if kind == "rademacher":
        shape = (dim,) if is_1d else (walkers, dim)
        return np.where(rng.integers(0, 2, size=shape) == 0, -1.0, 1.0).astype(np.float64)
    if kind == "uniform_01":
        shape = (dim,) if is_1d else (walkers, dim)
        return np.asarray(_compose_ndtr(np.clip(rng.standard_normal(shape), -8.0, 8.0)), dtype=np.float64)
    if kind == "uniform_discrete":
        return int(rng.integers(0, int(spec["k"])))
    if kind == "product":
        return tuple(_compose_sample_aux(sub, walkers, dim, is_1d, rng) for sub in spec["parts"])
    raise ValueError(f"unsupported aux_spec kind: {kind!r}")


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
    dim = int(oracle.dim)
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
    inv_m = _compose_extract_diag_inv_m(metric, dim)
    x0_arr = np.asarray(x0, dtype=np.float64)
    mean_arr = np.asarray(metric["mean"], dtype=np.float64) if "mean" in metric else x0_arr.copy()

    rem_evals = max(4, total_evals - meter.calls_used)
    n_draws, per_step = _compose_choose_per_step(rem_evals, max_draws)
    warmup_state = {
        "x0": x0_arr,
        "eps": float(metric["eps"]),
        "inv_m": inv_m,
        "mean": mean_arr,
        "sd": np.sqrt(inv_m),
        "window_closed": bool(metric.get("window_closed", "mean" in metric)),
        "adapt_evals": int(c1_meter.calls_used),
        "evals_per_step": int(per_step),
    }
    kernel_tuning, state0, betas, aux_spec = _c2_init_kernel(warmup_state, rng)
    pos, aux = state0
    pos = np.asarray(pos, dtype=np.float64)
    is_1d = pos.ndim == 1
    if not is_1d and (pos.ndim != 2 or pos.shape[1] != dim):
        raise ValueError(f"C2 init_kernel returned invalid position shape {pos.shape} for dim={dim}")
    n_walkers = 1 if is_1d else int(pos.shape[0])
    betas_list = [float(b) for b in betas]
    if len(betas_list) != n_walkers:
        raise ValueError(f"C2 betas length {len(betas_list)} != walkers {n_walkers}")
    cold_indices = [i for i, b in enumerate(betas_list) if b == 1.0]
    if not cold_indices:
        raise ValueError(f"C2 betas must include at least one cold walker (beta == 1.0), got {betas_list}")
    cold_idx = cold_indices[0]
    # Always draw fresh stationary aux from the declared aux_spec (S5).
    aux = _compose_sample_aux(aux_spec, n_walkers, dim, is_1d, rng)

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
        cold_pos = pos if is_1d else pos[cold_idx]
        if _COMPOSE_HAS_C3 and c3_tuning is not None:
            theta, _lj = _c3_forward(c3_tuning, cold_pos)
            draws.append(np.asarray(theta, dtype=np.float64, copy=True))
        else:
            draws.append(np.array(cold_pos, dtype=np.float64, copy=True))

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
