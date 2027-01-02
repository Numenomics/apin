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
import export_v081_apin_release as v081  # noqa: E402
import export_v090_apin_release as v090  # noqa: E402
import export_v010_apin_release as v010  # noqa: E402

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
    assert set(V08_SEALED_HOLDOUT_CASE_IDS) == sources.SEALED_IDS == v08.V08_SEALED_HOLDOUT_CASE_IDS == v081.V08_SEALED_HOLDOUT_CASE_IDS == v090.V08_SEALED_HOLDOUT_CASE_IDS == v010.V08_SEALED_HOLDOUT_CASE_IDS == listed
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


def _nested_leaks() -> dict[str, dict]:
    """Held-out rows with a leak below their first level. Each one escaped the check of the row's own keys."""
    stan = (ROOT / "models" / "lotka_volterra.stan").read_text(encoding="utf-8")

    def seeds(**fields: object) -> dict:
        return {"methods": {"numenomics": {"seeds": {"status": ["ok"], **fields}}}}

    def referee(**fields: object) -> dict:
        return seeds(referee=[{"stats": {"T1_location": 0.1}, **fields}])

    return {
        "source under a method": {"methods": {"numenomics": {"stan": "model"}}},
        "source under the seeds": seeds(source="x"),
        "source in a list of lists": {"apin": {"reference_audit": [[{"num_source": "x"}]]}},
        "another spelling": {"apin": {"modelCode": "x"}},
        "upper case": {"apin": {"STAN": "x"}},
        "a path key": {"apin": {"file_path": "x"}},
        "a path value": {"worst_group": "see models/lotka_volterra.stan"},
        "an absolute path": {"worst_group": "/home/user/holdouts/x"},
        "a link": {"worst_group": "https://example.org/x"},
        "code under a plain key": {"worst_group": "y ~ normal(mu, sigma)"},
        "a block of code": {"worst_group": "model { }"},
        "code as a key": {"apin": {"parameters { real x; }": 1}},
        "the sealed program": {"worst_group": stan},
        "a long text": {"worst_group": "abc " * 200},
        "a data vector": {"apin": {"y": [0.5] * 20}},
        "a long vector under a known name": seeds(bias_ess=[0.5] * 200),
        "a list in a referee statistic": referee(stats={"T1_location": [28, 8, -3]}),
        "a list in a referee rung": referee(rung_passes={"Standard": [28, 8, -3]}),
        "a list in a referee count": referee(n_draws=[28, 8, -3]),
        "a list in a referee label": referee(reason=["mu", "tau"]),
        "a list of lists of seed values": seeds(bias_ess=[[28, 8, -3]]),
        "one value instead of one for each seed": seeds(bias_ess=28),
        "a list in a score": {"apin": {"wall_s": [28, 8, -3]}},
        "a list in a score outside the seeds": {"apin": {"bias_ess": [28, 8, -3]}},
        "a list in a label": {"worst_group": ["mu", "tau"]},
        "a list in a kernel count": {"methods": {"numenomics": {"kernel": {"Tce": [28, 8, -3]}}}},
        "a list of methods": {"methods": [{"numenomics": {}}]},
        "a number as a method": {"methods": {"numenomics": 28}},
        "a list of records where one belongs": {"apin": [{"wall_s": 1}]},
        "a flat audit list": {"apin": {"reference_audit": [28, 8, -3]}},
        "an unknown field with a harmless name": {"methods": {"numenomics": {"apin": {"remark": 1}}}},
        "an unknown field at the first level": {"remark": None},
        "an object where a number belongs": {"apin": {"wall_s": {"y": 1}}},
        "a text where a number belongs": {"apin": {"wall_s": "mu tau theta"}},
        "a number where a label belongs": {"apin": {"worst_group": 28}},
        "a method name that is not one": {"methods": {"mu tau theta": {}}},
        "source in the referee": referee(source="x"),
        "source in the referee statistics": seeds(referee=[{"stats": {"T1_location": 0.1, "stan": "x"}}]),
        "a path in the referee": referee(reason="failed on models/num/x.num"),
        "data in the referee": referee(y=[28, 8, -3]),
        "data under a known referee name": referee(stats=[28, 8, -3]),
        "text instead of a referee record": seeds(referee=["mu tau theta"]),
        "a private id in the referee": referee(reason=PRIVATE_ID),
    }


@pytest.mark.parametrize("name", list(_nested_leaks()))
def test_a_leak_inside_a_held_out_row_is_found_at_any_depth(name: str) -> None:
    extra = _nested_leaks()[name]
    for row in ({"target": SEALED, **extra}, {"target": "pdb_other", "sealed_holdout": True, **extra},
                {"target": "pdb_garch11", "case_id": SEALED, **extra}):
        assert sources.payload_leaks({"v9.json": json.dumps({"targets": [row]}).encode()}), name
    # The held-out id can also be the key that holds the row.
    assert sources.payload_leaks({"v9.json": json.dumps({"by_target": {SEALED: extra}}).encode()}), name


def test_a_complete_referee_record_is_allowed_in_a_held_out_row() -> None:
    from apin_eval import referee_v2

    record = referee_v2.RunVerdict(
        status="ok", n_draws=4000, stats=dict.fromkeys(referee_v2.STAT_NAMES, 0.1),
        rung_passes=dict.fromkeys(("Exploratory", "Intermediate", "Standard", "Precision"), True),
        n_rung=4000, n_rel=4000, rung="Precision", reliability="ok").to_json()
    row = {"target": SEALED, "sealed_holdout": True, "methods": {"numenomics": {
        "kernel": {"WB-LSE-T1(d=10)": 8}, "apin": {"evals_source": "meter"}, "seeds": {"referee": [record, None]}}}}
    assert sources.payload_leaks({"v9.json": json.dumps({"targets": [row]}).encode()}) == []


def test_a_held_out_row_is_refused_for_one_unlisted_field_anywhere() -> None:
    """Every published held-out row passes. The same row fails once any object in it has an unlisted field."""
    release = json.loads((sources.WEB_DATA / "releases" / "v0.8.0.json").read_bytes())
    row = next(t for t in release["paper_evals"]["targets"] if t["target"] == SEALED)

    def leaks() -> list[str]:
        return sources.payload_leaks({"v9.json": json.dumps(row).encode()})

    assert leaks() == []
    objects = [row, *(value for _, _, value in sources._walk(row) if isinstance(value, dict))]
    assert len(objects) > 20
    for node in objects:
        # Methods and kernels are named freely, so there a value of the wrong kind stands for the unlisted field.
        node["remark"] = "x"
        assert leaks(), list(node)
        del node["remark"]
    assert leaks() == []


def test_a_sealed_program_is_found_in_a_public_row_and_under_a_nested_key(bundle: dict) -> None:
    stan = (ROOT / "models" / "lotka_volterra.stan").read_text(encoding="utf-8")
    public = {"targets": [{"target": "pdb_garch11", "meta": {"note": "// renamed\n" + stan}}]}
    assert sources.payload_leaks({"v9.json": json.dumps(public).encode()})
    clean = bundle["models"]["pdb_garch11"]
    assert _leaks(_with(bundle, "pdb_garch11", {**clean, "data": {"note": stan}}))
    assert _leaks(_with(bundle, "pdb_garch11", {**clean, "data": {SEALED: {"n": 1}}}))


def _tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


LEAKING = json.dumps({"targets": [{"target": SEALED, "meta": {"stan_code": "x"}}]}).encode()


def test_publish_writes_every_file_or_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "WEB_DATA", tmp_path)
    old, new = tmp_path / "old.json", tmp_path / "releases" / "new.json"
    old.write_bytes(b"{}")
    # The leak is in the last file, so a check after each write would leave the first ones behind.
    with pytest.raises(ValueError, match="zero-leak"):
        sources.publish({old: b"[1]", new: b"[2]", tmp_path / "z.json": LEAKING})
    assert _tree(tmp_path) == {"old.json": b"{}"} and not new.parent.exists()
    # A leak that is already served stops an unrelated export, unless this export replaces it.
    old.write_bytes(LEAKING)
    with pytest.raises(ValueError, match="zero-leak"):
        sources.publish({new: b"[2]"})
    assert _tree(tmp_path) == {"old.json": LEAKING}
    sources.publish({old: b"[1]", new: b"[2]"})
    assert _tree(tmp_path) == {"old.json": b"[1]", "releases/new.json": b"[2]"}
    # A disk error while the files are prepared leaves the old ones and no temporary file.
    monkeypatch.setattr(sources.os, "chmod", lambda *_: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        sources.publish({old: b"[3]", new: b"[4]"})
    assert _tree(tmp_path) == {"old.json": b"[1]", "releases/new.json": b"[2]"}


def test_every_scalar_field_of_a_held_out_row_refuses_a_list() -> None:
    """Nothing but the fields declared as lists accepts one, in any schema."""
    lists = set()
    for schema in sources._SCHEMAS.values():
        for name, kinds in schema.items():
            wrapped = any(kind.endswith("[]") for kind in kinds)
            assert wrapped or list(sources._row_leaks([28, 8, -3], kinds)), name
            lists |= {name} if wrapped else set()
    assert lists == {*sources._SEED_FIELDS, "reference_audit", "seed_bias_ess", "seed_status"}


@pytest.mark.parametrize("exporter", [v010, v090, v081, v08, v08.v05], ids=["v0.10.0", "v0.9.0", "v0.8.1", "v0.8.0", "v0.7.2"])
@pytest.mark.parametrize("present", [False, True], ids=["new", "existing"])
def test_a_refused_release_export_leaves_the_directory_alone(
    exporter, present: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    release = json.loads((sources.WEB_DATA / "releases" / f"{exporter.REV}.json").read_bytes())
    row = next(t for t in release["paper_evals"]["targets"] if t["target"] == SEALED or t.get("sealed_holdout")
               or sources.is_sealed(t["target"], sources.sealed_ids()))
    next(iter(row["methods"].values()))["seeds"]["referee"] = [{"stats": {"T1_location": 0.1, "source_path": "x"}}]
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"releases": []}', encoding="utf-8")
    monkeypatch.setattr(exporter, "build_release", lambda *_, **__: release)
    monkeypatch.setattr(exporter, "RELEASES_MANIFEST", manifest)
    out = tmp_path / "out" / "release.json"
    if present:
        out.parent.mkdir()
        out.write_bytes(b"{}")
    before = _tree(tmp_path)
    assert exporter.main(["--out", str(out), "--update-manifest"]) == 1
    assert "zero-leak check failed" in capsys.readouterr().err
    assert _tree(tmp_path) == before
    assert out.parent.exists() is present
    assert exporter.main(["--out", str(out), "--check"]) == 1
    assert "zero-leak check failed" in capsys.readouterr().err


def test_an_accepted_release_export_writes_all_files_and_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes((sources.WEB_DATA / "releases.json").read_bytes())
    for module in (v08, v08.v05):
        monkeypatch.setattr(module, "RELEASES_MANIFEST", manifest)
    published = sources.WEB_DATA / "releases"
    out = tmp_path / "v0.8.0.json"
    assert v08.main(["--out", str(out), "--update-manifest"]) == 0
    for name in ("v0.8.0.json", "v0.8.0_cascade_versions.json", "v0.8.0_prism_sbi.json", "v0.8.0_pfn_ppd.json"):
        assert (tmp_path / name).read_bytes() == (published / name).read_bytes()
    assert (tmp_path / "model_sources.json").read_bytes() == sources.DEFAULT_OUT.read_bytes()
    assert json.loads(manifest.read_bytes())["default_rev"] == "v0.8.0"
    assert v08.main(["--out", str(out), "--check"]) == 0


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


def test_the_costs_of_v010_are_exported_and_allowed_in_a_held_out_row() -> None:
    times = {"time_to_400_min_ess_warm_s": 0.8, "time_to_400_min_ess_cold_s": None, "time_to_400_bias_ess_s": 2.5}
    agg = {**times, "max_rss_mb": 210.0, "median_max_rss_mb": 200.0, "seed_max_rss_mb": [190.0, 210.0],
           "seed_time_to_400_min_ess_warm_s": [0.8, None], "seed_time_to_400_min_ess_cold_s": [None, None],
           "seed_converged": [True, False], "seed_max_rhat": [1.001, 1.002]}
    # A recorded null stays null, the memory is the median seed, and older documents gain no field.
    context = v08.v05.cost_context(agg)
    assert context == {**times, "max_rss_mb": 200.0}
    assert v08.v05.cost_context({"median_wall_s": 1.0}) == {}
    assert context.items() <= v08.v05.apin_context(agg).items()
    seeds = v08._seed_details(agg, 2)
    assert seeds == {"max_rss_mb": [190.0, 210.0], "time_to_400_min_ess_warm_s": [0.8, None],
                     "converged": [True, False]}
    row = {"target": SEALED, "sealed_holdout": True, "methods": {"numenomics": {
        "apin": context, "seeds": {**seeds, "time_to_400_min_ess_cold_s": [1.0, None]}}}}
    assert sources.payload_leaks({"v0.10.0.json": json.dumps({"targets": [row]}).encode()}) == []


def test_exporter_passes_new_seed_fields_through_and_rejects_misaligned_ones() -> None:
    agg = {"seed_min_ess_bulk": [1.0, 2.0], "seed_ebfmi": [0.9, None], "seed_referee": [{"stats": {}}, None],
           "seed_min_ess_tail": [None, None]}
    assert v08._seed_details(agg, 2) == {"min_ess_bulk": [1.0, 2.0], "ebfmi": [0.9, None],
                                         "referee": [{"stats": {}}, None]}
    with pytest.raises(ValueError):
        v08._seed_details(agg, 3)
