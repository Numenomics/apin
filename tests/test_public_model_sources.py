"""The model sources that eval.numenomics.com serves contain no held-out model, and the check fails closed."""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "scripts"))

import export_public_model_sources as sources  # noqa: E402
import export_v08_apin_release as v08  # noqa: E402

# Built from parts, so that the repository-wide scan for private ids does not flag this file.
PRIVATE_ID = "priv" + "_test_model"
SEALED = "pdb_lotka_volterra"


@pytest.fixture(scope="module")
def bundle() -> dict:
    return json.loads(sources.DEFAULT_OUT.read_bytes())


def _leaks(bundle: dict) -> list[str]:
    return sources.bundle_leaks(json.dumps(bundle).encode())


def _with(bundle: dict, target: str, entry: dict) -> dict:
    return {**bundle, "models": {**bundle["models"], target: entry}}


def _changed(bundle: dict, language: str, text: str) -> dict:
    entry = bundle["models"]["pdb_garch11"]
    return _with(bundle, "pdb_garch11", {**entry, language: {**entry[language], "text": text}})


def test_published_assets_hold_no_held_out_source_and_match_the_repository() -> None:
    assert sources.problems() == []
    assert sources.DEFAULT_OUT.read_bytes() == sources.build_bytes()


def test_every_list_of_sealed_targets_agrees() -> None:
    from apin_eval.v08_suite import V08_SEALED_HOLDOUT_CASE_IDS

    viewer = (ROOT / "eval" / "web" / "source.js").read_text(encoding="utf-8")
    listed = set(re.findall(r'"(\w+)"', viewer.split("const SEALED = new Set([")[1].split("])")[0]))
    assert set(V08_SEALED_HOLDOUT_CASE_IDS) == sources.SEALED_IDS == v08.V08_SEALED_HOLDOUT_CASE_IDS == listed
    assert sources.SEALED_IDS <= sources.sealed_ids()


def test_allowlist_covers_every_public_target_and_no_held_out_one(bundle: dict) -> None:
    from apin_eval.v08_suite import V08_PUBLIC_CASE_IDS

    listed = set(bundle["models"])
    assert set(V08_PUBLIC_CASE_IDS) <= listed
    assert not listed & sources.sealed_ids()
    for target, entry in bundle["models"].items():
        for language in ("num", "stan"):
            if language in entry:
                path = entry[language]["path"]
                assert entry[language]["url"] == f"https://github.com/Numenomics/apin/blob/main/{path}", target
                if not path.endswith(".py"):
                    assert entry[language]["text"] == (ROOT / path).read_text(encoding="utf-8")


def test_a_leak_of_any_kind_is_found(bundle: dict) -> None:
    clean = bundle["models"]["pdb_garch11"]
    sealed_stan = (ROOT / "models" / "lotka_volterra.stan").read_text(encoding="utf-8")
    assert _leaks(bundle) == []
    leaking = {
        "private id": _with(bundle, PRIVATE_ID, clean),
        "sealed id": _with(bundle, SEALED, clean),
        "sealed id without its prefix": _with(bundle, "lotka_volterra", clean),
        "retired holdout": _with(bundle, "pdb_arma11", clean),
        "unlisted id": _with(bundle, "pdb_new_model", clean),
        "sealed flag": _with(bundle, "pdb_garch11", {**clean, "sealed_holdout": True}),
        "private path": _with(bundle, "pdb_garch11", {**clean, "data": {"path": "apin-private" + "-holdouts/x.json"}}),
        "private id in the text": _changed(bundle, "stan", f"// {PRIVATE_ID.upper()}\n"),
        "sealed id in the text": _changed(bundle, "num", "model lotka_volterra(y: real) {}"),
        "sealed program under a public name": _changed(bundle, "stan", "// renamed\n" + sealed_stan.replace("  ", "\t")),
    }
    for name, document in leaking.items():
        assert _leaks(document), name


def test_an_escaped_private_id_is_found(bundle: dict) -> None:
    raw = json.dumps(_changed(bundle, "stan", f"// {PRIVATE_ID}")).replace("priv_", "\\u0070riv_").encode()
    assert PRIVATE_ID.encode() not in raw
    assert sources.bundle_leaks(raw)


@pytest.mark.parametrize("raw", [b"", b"not json", b"[]", b"{}", b'{"models":[1]}'])
def test_an_unreadable_bundle_fails(raw: bytes) -> None:
    assert sources.bundle_leaks(raw)


def test_release_files_may_score_a_held_out_target_but_not_carry_its_source(tmp_path: Path) -> None:
    assert sources.asset_leaks(tmp_path), "an empty directory proves nothing"
    path = tmp_path / "v9.json"
    row = {"target": SEALED, "sealed_holdout": True, "methods": {}}

    def leaks(value: object) -> list[str]:
        path.write_text(json.dumps(value), encoding="utf-8")
        return sources.asset_leaks(tmp_path)

    assert leaks({"targets": [row]}) == []
    assert leaks({"targets": [{**row, "stan": "model {}"}]})
    assert leaks({"targets": [{"target": "pdb_other", "sealed_holdout": True, "data": {}}]})
    assert leaks({"targets": [{"target": SEALED, "num": "model"}]})
    assert leaks({"targets": [{"target": PRIVATE_ID}]})
    path.write_text("{", encoding="utf-8")
    assert sources.asset_leaks(tmp_path)
    path.write_text("{}", encoding="utf-8")
    assert sources.asset_leaks(tmp_path) == []
    (tmp_path / "model.stan").write_text("model {}", encoding="utf-8")
    assert sources.asset_leaks(tmp_path)


def test_build_refuses_a_held_out_or_untracked_model(monkeypatch: pytest.MonkeyPatch) -> None:
    public = sources.PUBLIC_MODELS
    held_out = sources._posteriordb("lotka_volterra", "hudson_lynx_hare")
    untracked = sources._posteriordb("not_in_git", None, note="x")
    for model in (held_out, untracked):
        monkeypatch.setattr(sources, "PUBLIC_MODELS", (*public, model))
        with pytest.raises(ValueError):
            sources.build_bytes()


def test_build_needs_git_and_a_registry_with_held_out_targets(tmp_path: Path) -> None:
    (tmp_path / "apin_eval").mkdir()
    registry = tmp_path / "apin_eval" / "split_registry.json"
    registry.write_text('{"targets": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        sources.sealed_ids(tmp_path)
    shutil.copy(ROOT / "apin_eval" / "split_registry.json", registry)
    with pytest.raises(ValueError):
        sources.build(tmp_path)
    assert sources.problems(tmp_path)


def test_export_stops_when_a_public_model_has_no_entry() -> None:
    release = {"paper_evals": {"targets": [
        {"target": "pdb_new", "suite": "cpu-4/v08_posteriordb", "sealed_holdout": False}]}}
    with pytest.raises(ValueError, match="pdb_new"):
        v08.assert_sources_cover(release, b'{"models": {}}')
    release["paper_evals"]["targets"][0]["sealed_holdout"] = True
    v08.assert_sources_cover(release, b'{"models": {}}')


def test_data_is_small_and_uses_zero_based_indexes(bundle: dict) -> None:
    original = json.loads((ROOT / "models" / "data" / "multinomial_hier.json").read_text(encoding="utf-8"))
    entry = bundle["models"]["pdb_multinomial_hier"]["data"]
    assert entry["rebased"] == ["group", "y"]
    assert entry["inline"]["group"] == [g - 1 for g in original["group"]]
    assert min(entry["inline"]["y"]) == 0
    for target, model in bundle["models"].items():
        inline = model.get("data", {}).get("inline")
        assert inline is None or len(json.dumps(inline, separators=(",", ":"))) <= sources.MAX_INLINE_DATA_BYTES, target
    for target in ("pdb_varying_intercepts", "ill_cond_gaussian_100d", "pdb_bym2_offset_only"):
        assert "inline" not in bundle["models"][target]["data"]


def test_a_parity_receipt_is_dropped_once_its_source_changes() -> None:
    receipts = json.loads((ROOT / "models" / "num" / "parity_receipts.json").read_text(encoding="utf-8"))["receipts"]
    receipt = next(r for r in receipts if r["model"] == "garch11")
    num = (ROOT / "models" / "num" / "garch11.num").read_text(encoding="utf-8")
    stan = (ROOT / "models" / "garch11.stan").read_text(encoding="utf-8")
    assert sources._parity(receipt, num, stan)["n_probes"] == receipt["n_probes"]
    assert sources._parity(receipt, num + "\n", stan) == {"stale": True}
    assert sources._parity({**receipt, "passed": False}, num, stan) is None


def test_exporter_passes_new_seed_fields_through_and_rejects_misaligned_ones() -> None:
    agg = {"seed_min_ess_bulk": [1.0, 2.0], "seed_ebfmi": [0.9, None], "seed_referee": [{"stats": {}}, None],
           "seed_min_ess_tail": [None, None]}
    assert v08._seed_details(agg, 2) == {"min_ess_bulk": [1.0, 2.0], "ebfmi": [0.9, None],
                                         "referee": [{"stats": {}}, None]}
    with pytest.raises(ValueError):
        v08._seed_details(agg, 3)
