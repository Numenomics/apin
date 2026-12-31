#!/usr/bin/env python3
"""Export the public model sources that eval.numenomics.com shows beside each result.

Writes ``eval/web/data/model_sources.json``: the ``.num`` and ``.stan`` text of every public
CPU model in the published releases, a link to each file on GitHub, the shape of its data, the
data itself where it is small enough for a playground link, and its BridgeStan parity receipt.

Nothing sealed may enter this file or any other file the site serves. Three rules enforce that,
and each one fails closed:

* A model is exported only if it is listed in ``PUBLIC_MODELS`` below. Nothing is discovered.
* A listed model is refused if any registry calls it a held-out target (``sealed_ids``).
* The finished bytes are searched again for private ids, sealed ids and the text of sealed
  files (``bundle_leaks``), and so is every other file under ``eval/web/data`` (``asset_leaks``).
  A held-out row is searched to its full depth (``_sealed_row_leaks``).

Every exporter writes through ``publish``. It searches the bytes in memory first, so a refused
export leaves the directory as it was.

    python3 eval/scripts/export_public_model_sources.py           # write the bundle
    python3 eval/scripts/export_public_model_sources.py --check   # compare it, write nothing

``scripts/check_repo_integrity.py`` calls ``problems``, and the release exporters search their
files on every export and check. CI runs both.
Standard library only.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEB_DATA = ROOT / "eval" / "web" / "data"
DEFAULT_OUT = WEB_DATA / "model_sources.json"
SCHEMA = "apin.model_sources.v1"
GITHUB = "https://github.com/Numenomics/apin/blob/main/"
DATA_NOTES = "models/data/SOURCES.md"
MAX_BYTES = 600_000
MAX_INLINE_DATA_BYTES = 24 * 1024


class Model(NamedTuple):
    """One public model. Paths are relative to the repository root."""

    target: str
    num: str | None
    stan: str
    data: str | None = None
    rebase: tuple[str, ...] = ()  # 1-based Stan index arrays that `.num` reads as 0-based
    data_note: str | None = None


def _posteriordb(name: str, data: str | None, rebase: tuple[str, ...] = (), note: str | None = None) -> Model:
    return Model(f"pdb_{name}", f"models/num/{name}.num", f"models/{name}.stan",
                 data and f"models/data/{data}.json", rebase, note)


def _synthetic(name: str) -> Model:
    folder = f"models/frontier/{name}"
    return Model(name, f"models/num/{name}.num", f"{folder}/model.stan", f"{folder}/data.json",
                 data_note="This file holds the unrotated case. Each benchmark run draws its own rotation A, b.")


def _applied(name: str, module: str, num: bool = False) -> Model:
    return Model(name, f"models/num/{name}.num" if num else None, f"apin_eval/{module}.py",
                 data_note="The harness simulates the data and draws the rotation A, b for each run.")


FETCHED = "The data set is fetched from posteriordb and is not redistributed here."
PUBLIC_MODELS: tuple[Model, ...] = (
    *(_synthetic(name) for name in (
        "exact_bimodal_2d", "exact_multimodal_4d", "exact_student_t_4d", "exact_funnel_10d",
        "ill_cond_gaussian_100d", "student_t_mix_10d")),
    _posteriordb("eight_schools_centered", "eight_schools"),
    _posteriordb("eight_schools_noncentered", "eight_schools"),
    _posteriordb("gp_regr", "gp_pois_regr"),
    _posteriordb("garch11", "garch"),
    _posteriordb("low_dim_gauss_mix", "low_dim_gauss_mix"),
    _posteriordb("blr", "sblrc"),
    _posteriordb("diamonds", None, note=FETCHED),
    _posteriordb("bym2_offset_only", None, note=FETCHED),
    _posteriordb("varying_intercepts", "varying_intercepts", ("group",)),
    _posteriordb("stochastic_volatility", "stochastic_volatility"),
    _posteriordb("roaches_zinb", "roaches_zinb", ("building",)),
    _posteriordb("r2d2m2_multilevel", "r2d2m2_multilevel", ("g1", "g2")),
    _posteriordb("gdsem_heteroscedastic", "gdsem_heteroscedastic"),
    _posteriordb("mv_regression_lkj", "mv_regression_lkj", ("group",)),
    _posteriordb("multinomial_hier", "multinomial_hier", ("group", "y")),
    *(_applied(name, "friends_v06", num=name != "friends_pk_ode_hier") for name in (
        "friends_horseshoe_sparse", "friends_pk_ode_hier", "friends_meas_error_missing",
        "friends_dyadic_network", "friends_weibull_survival", "friends_mrp_crossed_logistic",
        "friends_hmm_regime")),
    *(_applied(name, "friends_stan") for name in (
        "friends_few_group_j4", "friends_ordinal_j5_k4", "friends_hmetad_sdt",
        "friends_gp_lengthscale_funnel", "friends_bnn_xor_moons", "friends_breast_cancer_bnn",
        "friends_digits_bnn")),
)
# Public models whose Stan program the harness writes at run time, so there is no file to show.
GENERATED = {
    name: "apin_eval/bnn_suite.py"
    for name in ("bnn_sinusoidal_tanh3", "bnn_forest_fire_tanh3", "bnn_diabetes_tanh3")
}
STAN_TABLES = {
    "apin_eval/friends_v06.py": "FRIENDS_V06_STAN_PROGRAMS",
    "apin_eval/friends_stan.py": "FRIENDS_STAN_PROGRAMS",
}


# ---------------------------------------------------------------------------
# What must never be published
# ---------------------------------------------------------------------------

# Held-out targets of the v0.8 suite. tests/test_public_model_sources.py keeps this set, the
# exporter's, the viewer's (eval/web/source.js) and apin_eval/v08_suite.py equal.
SEALED_IDS = frozenset((
    "val_rotated_multidriver_funnel_16d",
    "val_twisted_banana_12d",
    "val_logistic_tail_bimodal_8d",
    "holdout_crossed_hierarchy_20d",
    "holdout_skew_anisotropic_64d",
    "holdout_laplace_multimodal_10d",
    "pdb_lotka_volterra",
    "pdb_radon_variable_intercept_slope_noncentered",
))
_PRIVATE = re.compile(r"(?<![a-z0-9])(?:priv[_-]+[a-z0-9]|private[_-]+holdout|apin[_-]+private)", re.IGNORECASE)
_SEALED_PREFIX = re.compile(r"^(?:pdb_)?(?:priv|private|val|holdout)_", re.IGNORECASE)
# A result row may carry scores for a sealed target. At no depth may it carry any of these keys.
# The schema of a held-out row. A field may appear at any depth, but only if it is listed here, and only with these
# kinds of value: "score" is one number or boolean, "label" one short text, "record" an object whose fields are checked
# in turn, "map:x" an object whose keys are method, version or kernel names and whose values are of kind x. "x[]" is a
# list of x, and no other kind accepts a list. Null is always allowed.
# A new field in the exports fails the check until somebody adds it here.
def _fields(kinds: str, names: str) -> dict[str, frozenset[str]]:
    return dict.fromkeys(names.split(), frozenset(kinds.split()))


_ROW_FIELDS = {
    **_fields("score", """
        accuracy asinh_mmd bias_ess bias_ess_draw_cap bias_ess_median bias_ess_per_1k_evals bias_ess_per_s binary bounded
        brier ci95_high ci95_low compile_s coverage90 coverage_90 debiased_bias_ess debiased_worst_risk
        debiased_worst_risk_se decision_crps diag_clean dim divs divs_unreported ebfmi ece elpd energy_score es_skill
        evals excess_nll excess_nll_infinite feature_dim function_rhat gate has_decision heldout_log_q infer_ms jit_s
        joint_nll_infinite k k1000_s kish_ess latent locked_ood lppd marginal_nll max_kept_draws max_rhat max_rss_mb max_split_rhat
        mean_diff mean_err mean_nll mean_std_risk median_density_evals median_grad_evals median_meter_evals_diff
        median_n_rel median_worker_reported_evals min_ess min_ess_bulk min_ess_bulk_per_s min_ess_tail
        min_ess_tail_per_s n_blocks n_chains n_context n_draws n_draws_total n_ok n_rel n_samples_per_chain n_seeds
        n_warmup obs_dim ok_seeds open_score oracle_batch_c pareto_k primary_score query_err ref_c2st ref_sw1 rmse
        rmst_precision_s rmst_s s_exploratory s_precision s_standard sample_s sampling_evals sampling_s sbc_ks_stat se
        sealed_holdout spread_err tail_err time_s time_to_400_bias_ess_s time_to_400_min_ess_cold_s
        time_to_400_min_ess_warm_s total_s train_s transfer_ood tv wall_s warmup_evals
        warmup_s weight_rhat whitebox_active whitebox_funnel_edges whitebox_schur_eliminated worst_bias_share worst_es
    """),
    **_fields("label", """
        access_contract arena backend cascade_version case_id comparator contrast_mode evals_scope evals_source family
        grade hardware_used hero lane method method_summary obs_kind ok output_contract precision provenance reliability
        routing_kernel rungs schedule skip_reason split status target track whitebox_lift_level workload
        worst_group
    """),
    **_fields("record", "apin cross_fitted_worst energy nutpie paired_risk predictive protocol"),
    **_fields("map:record", "methods rel versions"),
    **_fields("score record", "joint_nll marginal_crps"),
    **_fields("score label", "suite"),
    **_fields("label map:score", "kernel"),
    **_fields("record[][]", "reference_audit"),  # one record for each block and half
    **_fields("score[]", "seed_bias_ess"),
    **_fields("label[]", "seed_status"),
    **_fields("seeds", "seeds"),
}
# One value for each seed.
_SEED_FIELDS = {
    **_fields("score[]", "bias_ess compile_s converged diag_clean divs ebfmi evals kish_ess max_rhat min_ess_bulk min_ess_tail"
                         " n_rel pareto_k time_s max_rss_mb time_to_400_min_ess_cold_s time_to_400_min_ess_warm_s"),
    **_fields("label[]", "reliability rung status"),
    **_fields("referee[]", "referee"),
}
# The whole of a referee record: RunVerdict.to_json(), its statistics and its rungs.
_RUNG_FIELDS = _fields("score", "Exploratory Intermediate Standard Precision")
_REFEREE_FIELDS = {
    **_fields("score", "n_draws n_rung n_rel"),
    **_fields("label", "status rung reliability reason"),
    **_fields("stats", "stats"),
    **_fields("rungs", "rung_passes"),
}
_STAT_FIELDS = _fields("score", "T1_location T2_copula T3_sliced_w1 T4_mmd2 T5_domain")
_SCHEMAS = {"record": _ROW_FIELDS, "seeds": _SEED_FIELDS, "referee": _REFEREE_FIELDS, "stats": _STAT_FIELDS, "rungs": _RUNG_FIELDS}
_MAP_KEY = re.compile(r"[\w.:=>()+-]{1,64}")
_PATH = re.compile(r"\.(?:stan|num|jsonl?|py|csv|rds|rda|parquet|np[yz]|[hc]pp|so)\b|://|\\\\|(?:^|[\s\"'=:(])(?:~|\.{0,2})/\w"
                   r"|\b(?:models|apin_eval|harness|crates)/", re.IGNORECASE)
_CODE = re.compile(r"[\n\r{}]|\+=|<-|~\s*\w+\s*\(|\w_lp[dm]f\b|\btransformed (?:data|parameters)\b|\bgenerated quantities\b")
MAX_SEALED_STRING = 400  # the longest label in a held-out row has 175 characters
MAX_SEALED_LIST = 64  # rows hold one value for each seed, never a data vector


def _bare(target: str) -> str:
    return target.removeprefix("pdb_")


def sealed_ids(root: pathlib.Path = ROOT) -> frozenset[str]:
    """Every target some registry holds out: the sealed set plus all `val` and `holdout` entries."""
    registry = json.loads((root / "apin_eval" / "split_registry.json").read_text(encoding="utf-8"))
    held = {str(t["target_id"]) for t in registry["targets"]
            if t.get("sealed_holdout") or str(t["split"]).startswith(("val", "holdout", "private"))}
    if not held:
        raise ValueError("split_registry.json names no held-out targets, so nothing can be checked against it")
    names = {_bare(t) for t in held | SEALED_IDS}
    return frozenset(names | {f"pdb_{n}" for n in names})


def is_sealed(target: str, sealed: Iterable[str]) -> bool:
    return target in sealed or bool(_SEALED_PREFIX.match(target)) or bool(_PRIVATE.search(target))


def _walk(node: Any, path: str = "$") -> Iterator[tuple[str, str | None, Any]]:
    """(path, key, value) for every value of a JSON document, keys included."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield f"{path}.{key}", str(key), value
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield f"{path}[{i}]", None, value
            yield from _walk(value, f"{path}[{i}]")


def _private_strings(document: Any) -> list[str]:
    found = []
    for path, key, value in _walk(document):
        for text in (key, value):
            if isinstance(text, str) and _PRIVATE.search(text):
                found.append(f"private holdout id or path at {path[:120]}")
                break
    return found


def _sealed_files(root: pathlib.Path, sealed: Iterable[str]) -> dict[str, str]:
    """Text of each sealed model that this repository tracks, by path."""
    out = {}
    for name in sorted({_bare(t) for t in sealed}):
        for path in (root / "models" / f"{name}.stan", root / "models" / "num" / f"{name}.num",
                     *sorted((root / "models" / "frontier" / name).glob("*"))):
            if path.is_file():
                out[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return out


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _held_out_text(document: Any, bodies: Mapping[str, str]) -> list[str]:
    """Names of the sealed files whose text appears in any string of the document."""
    texts = [_squash(value) for _, _, value in _walk(document) if isinstance(value, str) and len(value) >= 40]
    return [f"the text of held-out file {name} is in the document" for name, body in bodies.items()
            if any(body in text for text in texts)]


def _bodies(root: pathlib.Path, sealed: Iterable[str]) -> dict[str, str]:
    squashed = {name: _squash(text) for name, text in _sealed_files(root, sealed).items()}
    return {name: body for name, body in squashed.items() if len(body) >= 40}


def bundle_leaks(data: bytes, *, root: pathlib.Path = ROOT) -> list[str]:
    """Reasons why these bytes may not be published as model_sources.json. Empty means none."""
    try:
        bundle = json.loads(data)
        entries = dict(bundle["models"])
    except (ValueError, KeyError, TypeError) as exc:
        return [f"unreadable model source bundle: {exc!r}"]
    sealed = sealed_ids(root)
    allowed = {m.target for m in PUBLIC_MODELS} | set(GENERATED)
    found = _private_strings(bundle)
    found += [f"{t} is not on the public allowlist" for t in entries if t not in allowed]
    found += [f"{t} is a held-out target" for t in entries if is_sealed(t, sealed)]
    for path, key, value in _walk(bundle):
        if key == "sealed_holdout":
            found.append(f"sealed_holdout flag at {path}")
        tokens = {w for text in (key, value) if isinstance(text, str) for w in re.findall(r"\w+", text)}
        found += [f"held-out target {t} named at {path}" for t in sorted(tokens & sealed)]
    return found + _held_out_text(bundle, _bodies(root, sealed))


def _text_leak(text: str) -> str | None:
    return "a path" if _PATH.search(text) else "code" if _CODE.search(text) else \
        "a long text" if len(text) > MAX_SEALED_STRING else None


def _row_leaks(value: Any, kinds: Iterable[str], where: str = "$") -> Iterator[str]:
    """What this part of a held-out row carries besides the listed scores and labels. `$` is the row itself."""
    at = where[:120]
    if isinstance(value, list):
        if len(value) > MAX_SEALED_LIST:
            yield f"a list of {len(value)} values at {at}"
        items = [kind.removesuffix("[]") for kind in kinds if kind.endswith("[]")]
        if not items:
            yield f"a list where one value belongs at {at}"
            return
        for i, item in enumerate(value):
            yield from _row_leaks(item, items, f"{where}[{i}]")
    elif isinstance(value, dict):
        schema = next((_SCHEMAS[kind] for kind in kinds if kind in _SCHEMAS), None)
        named = [kind.removeprefix("map:") for kind in kinds if kind.startswith("map:")]
        if schema is None and not named:
            yield f"an object at {at}"
            return
        for key, inner in value.items():
            if schema is None and _MAP_KEY.fullmatch(key):
                yield from _row_leaks(inner, named, f"{where}.{key}")
            elif schema is not None and key in schema:
                yield from _row_leaks(inner, schema[key], f"{where}.{key}")
            else:
                yield f"field {key[:60]!r}, which is not on the allowlist, at {at}"
    elif isinstance(value, str):
        leak = _text_leak(value) if "label" in kinds else "a text"
        if leak:
            yield f"{leak} at {at}"
    elif value is not None and "score" not in kinds:
        yield f"a number at {at}"


def _names_sealed(node: dict[str, Any], sealed: Iterable[str]) -> str | None:
    """The held-out target that this object describes. Any field may name it."""
    named = next((v for v in node.values() if isinstance(v, str) and is_sealed(v, sealed)), None)
    return named or ("?" if node.get("sealed_holdout") not in (None, False) else None)


def _file_leaks(name: str, raw: bytes, root: pathlib.Path, sealed: frozenset[str], bodies: Mapping[str, str]) -> list[str]:
    """Reasons why these bytes may not be published under this name."""
    found = []
    if _PRIVATE.search(name) or _PRIVATE.search(raw.decode("utf-8", errors="replace")):
        found.append("private holdout id or path")
    if name.rsplit("/", 1)[-1] == DEFAULT_OUT.name:
        return found + bundle_leaks(raw, root=root)
    try:
        document = json.loads(raw)
    except ValueError as exc:
        return [*found, f"unreadable JSON: {exc}"]
    found += _private_strings(document) + _held_out_text(document, bodies)
    seen: set[int] = set()  # rows inside a row that was searched already
    for where, key, node in _walk({"root": document}):
        target = key if key and is_sealed(key, sealed) else _names_sealed(node, sealed) if isinstance(node, dict) else None
        if target is None or id(node) in seen:
            continue
        seen.update(id(value) for _, _, value in _walk(node) if isinstance(value, (dict, list)))
        found += [f"held-out target {target} at {where[:120]} carries {x}" for x in _row_leaks(node, ("score", "record"))]
    return found


def payload_leaks(files: Mapping[str, bytes], *, root: pathlib.Path = ROOT) -> list[str]:
    """The same question for files that exist only in memory, by name."""
    sealed = sealed_ids(root)
    bodies = _bodies(root, sealed)
    return [f"{name}: {x}" for name, raw in files.items() for x in _file_leaks(name, raw, root, sealed, bodies)]


def asset_leaks(data_dir: pathlib.Path = WEB_DATA, *, root: pathlib.Path = ROOT,
                pending: Mapping[pathlib.Path, bytes] | None = None) -> list[str]:
    """The same question for every file the site serves from its data directory.

    ``pending`` holds files that are about to be written there. They count as if they were."""
    new = {path.resolve().relative_to(data_dir.resolve()).as_posix(): raw for path, raw in (pending or {}).items()}
    found, files = [], dict(new)
    for path in sorted(p for p in data_dir.rglob("*") if p.is_file() or p.is_symlink()):
        name = path.relative_to(data_dir).as_posix()
        if path.is_symlink():
            found.append(f"{name}: only regular .json files belong here")
        elif name not in new:
            files[name] = path.read_bytes()
    if not files:
        return [*found, f"{data_dir} holds no files to check"]
    found += [f"{name}: only regular .json files belong here" for name in files if not name.endswith(".json")]
    return found + payload_leaks({n: raw for n, raw in files.items() if n.endswith(".json")}, root=root)


def _output_leaks(files: Mapping[pathlib.Path, bytes]) -> list[str]:
    """Search these files, together with everything the site serves if one of them belongs to it."""
    served = {p: raw for p, raw in files.items() if p.resolve().is_relative_to(WEB_DATA.resolve())}
    found = payload_leaks({str(p): raw for p, raw in files.items() if p not in served})
    return found + (asset_leaks(WEB_DATA, pending=served) if served else [])


def require_no_leaks(files: Mapping[pathlib.Path, bytes]) -> None:
    found = _output_leaks(files)
    if found:
        raise ValueError("zero-leak check failed: " + "; ".join(found[:5]))


def publish(files: Mapping[pathlib.Path, bytes]) -> None:
    """Write all files, or raise and write none. The zero-leak check runs on the bytes in memory."""
    require_no_leaks(files)
    staged: list[tuple[str, pathlib.Path]] = []
    try:
        for path, raw in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
            staged.append((temporary, path))
            with os.fdopen(handle, "wb") as out:
                out.write(raw)
            os.chmod(temporary, 0o644)
        for temporary, path in staged:
            os.replace(temporary, path)
    finally:
        for temporary, _ in staged:
            pathlib.Path(temporary).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Building the bundle
# ---------------------------------------------------------------------------

def _tracked(root: pathlib.Path) -> frozenset[str]:
    """Files under version control. Only those can be public, so git is required."""
    done = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "models", "apin_eval"],
                          capture_output=True, check=False)
    names = frozenset(done.stdout.decode("utf-8").split("\0")) - {""}
    if done.returncode or not names:
        raise ValueError(f"git ls-files failed in {root}; cannot tell which sources are public")
    return names


def _stan_programs(path: pathlib.Path, table: str) -> dict[str, str]:
    """A module-level dict of Stan programs, read without importing the module.

    The programs are string constants joined with ``+``. Anything else is skipped, and a program
    that cannot be resolved raises.
    """
    known: dict[str, str] = {}

    def text(node: ast.expr) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return text(node.left) + text(node.right)
        if isinstance(node, ast.Name):
            return known[node.id]
        raise ValueError(f"{path.name}: not a string constant")

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        value = getattr(node, "value", None)
        if not isinstance(target, ast.Name) or value is None:
            continue
        if target.id == table:
            return {ast.literal_eval(k): text(v) for k, v in zip(value.keys, value.values)}
        try:
            known[target.id] = text(value)
        except (KeyError, ValueError):
            pass
    raise ValueError(f"{path.name} does not define {table}")


def _shape(value: Any) -> str:
    dims = []
    while isinstance(value, list):
        dims.append(f"{len(value):,}")
        value = value[0] if value else None
    return " × ".join(dims) if dims else f"{value:,}" if isinstance(value, int) else str(value)


def _signature(num_text: str) -> set[str]:
    """Names a `.num` model takes: its sizes and its arguments."""
    head = re.search(r"\bmodel\s+\w+\s*(?:\[([^\]]*)\])?\s*\((.*?)\)\s*\{", num_text, re.DOTALL)
    if not head:
        raise ValueError("no `model name[sizes](arguments) {` header")
    sizes = {part.split("=")[0].split()[-1] for part in (head[1] or "").split(",") if part.strip()}
    return sizes | set(re.findall(r"(\w+)\s*:", head[2]))


def _minus_one(value: Any) -> Any:
    if isinstance(value, list):
        return [_minus_one(v) for v in value]
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"expected a 1-based index, got {value!r}")
    return value - 1


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _data_entry(model: Model, num_text: str | None, read: Any) -> dict[str, Any]:
    if model.data is None:
        return {"note": model.data_note, "url": GITHUB + (DATA_NOTES if model.data_note == FETCHED else model.stan)}
    raw = read(model.data)
    values = json.loads(raw)
    entry: dict[str, Any] = {
        "path": model.data, "url": GITHUB + model.data, "bytes": len(raw.encode("utf-8")),
        "shape": [[name, _shape(value)] for name, value in values.items()],
        **({"note": model.data_note} if model.data_note else {}),
    }
    if num_text is None:
        return entry
    missing = set(model.rebase) - values.keys()
    if missing:
        raise ValueError(f"{model.target}: no index arrays {sorted(missing)} in {model.data}")
    wanted = _signature(num_text)
    inline = {k: _minus_one(v) if k in model.rebase else v for k, v in values.items() if k in wanted}
    if len(_compact(inline).encode("utf-8")) <= MAX_INLINE_DATA_BYTES:
        entry["inline"] = inline
        if model.rebase:
            entry["rebased"] = list(model.rebase)
    return entry


def _parity(receipt: dict[str, Any] | None, num_text: str, stan_text: str) -> dict[str, Any] | None:
    """The receipt's numbers, but only while it describes these two files."""
    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    if receipt is None:
        return None
    if not (digest(num_text).startswith(receipt["num_sha256"]) and digest(stan_text).startswith(receipt["stan_sha256"])):
        return {"stale": True}
    if receipt.get("passed") is not True:
        return None
    return {k: receipt[k] for k in ("n_probes", "max_lp_rel_err", "max_grad_rel_err", "max_theta_err", "unc_dim")}


def build(root: pathlib.Path = ROOT) -> dict[str, Any]:
    tracked, sealed = _tracked(root), sealed_ids(root)

    def read(rel: str) -> str:
        path = root / rel
        if rel not in tracked or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{rel} is not a regular file tracked by this repository")
        return path.read_text(encoding="utf-8")

    programs = {path: _stan_programs(root / path, table) for path, table in STAN_TABLES.items() if read(path)}
    receipts_path = "models/num/parity_receipts.json"
    receipts = json.loads(read(receipts_path))
    by_case = {r["case_id"]: r for r in receipts["receipts"]}

    models: dict[str, Any] = {}
    for model in PUBLIC_MODELS:
        if is_sealed(model.target, sealed) or model.target in models:
            raise ValueError(f"{model.target} is held out or listed twice")
        num = read(model.num) if model.num else None
        stan = programs[model.stan][model.target] if model.stan in programs else read(model.stan)
        parity = _parity(by_case.get(model.target), num, stan) if num is not None else None
        models[model.target] = {
            **({"num": {"path": model.num, "url": GITHUB + model.num, "text": num}} if num is not None else {}),
            "stan": {"path": model.stan, "url": GITHUB + model.stan, "text": stan},
            "data": _data_entry(model, num, read),
            **({"parity": parity} if parity else {}),
        }
    for target, path in GENERATED.items():
        read(path)
        if is_sealed(target, sealed):
            raise ValueError(f"{target} is held out")
        models[target] = {"generated": {"path": path, "url": GITHUB + path}}
    return {
        "schema": SCHEMA,
        "parity": {
            "url": GITHUB + receipts_path, "bridgestan": receipts["bridgestan_version"],
            "propto": False, "jacobian": True,
        },
        "models": models,
    }


def build_bytes(root: pathlib.Path = ROOT) -> bytes:
    """The finished bundle. Raises instead of returning anything that fails the leak check."""
    bundle = build(root)
    models = bundle.pop("models")
    # One line per model keeps the file small and its diffs readable.
    rows = ",\n".join(f"{_compact(target)}:{_compact(entry)}" for target, entry in models.items())
    data = f'{_compact(bundle)[:-1]},"models":{{\n{rows}\n}}}}\n'.encode()
    if len(data) >= MAX_BYTES:
        raise ValueError(f"model sources are {len(data):,} bytes; they must stay below {MAX_BYTES:,}")
    found = bundle_leaks(data, root=root)
    if found:
        raise ValueError("model sources failed the zero-leak check: " + "; ".join(found[:5]))
    return data


def problems(root: pathlib.Path = ROOT) -> list[str]:
    """Everything wrong with the published assets: leaks first, then a stale or missing bundle."""
    try:
        found = asset_leaks(root / "eval" / "web" / "data", root=root)
        expected = build_bytes(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"model sources cannot be built: {exc}"]
    path = root / "eval" / "web" / "data" / DEFAULT_OUT.name
    if not path.is_file() or path.read_bytes() != expected:
        found.append(f"{path} does not match its sources; run eval/scripts/export_public_model_sources.py")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the public model sources shown by the evaluation viewer.")
    parser.add_argument("--check", action="store_true", help="compare the bundle with its sources and write nothing")
    args = parser.parse_args(argv)
    if args.check:
        found = problems()
    else:
        try:
            publish({DEFAULT_OUT: build_bytes()})
            found = []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            found = [str(exc)]
    if found:
        for item in found:
            print(f"model sources: {item}", file=sys.stderr)
        return 1
    print(f"OK {DEFAULT_OUT} ({DEFAULT_OUT.stat().st_size:,} bytes, no held-out sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
