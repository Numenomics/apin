"""Release compatibility and the publication boundary for new bake-offs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_v05_apin_release as export
import export_v08_apin_release as export_v08
import export_v081_apin_release as export_v081
import export_v090_apin_release as export_v090
import export_v010_apin_release as export_v010


class Paper18ExportTests(unittest.TestCase):
    @unittest.skipUnless(Path("/usr/bin/python3").exists(), "system Python unavailable")
    def test_stdlib_export(self):
        subprocess.run(["/usr/bin/python3", "-IS", export.__file__, "--check"], env={}, check=True)
        subprocess.run(["/usr/bin/python3", "-IS", export_v08.__file__, "--check"], env={}, check=True)
        subprocess.run(["/usr/bin/python3", "-IS", export_v081.__file__, "--check"], env={}, check=True)
        subprocess.run(["/usr/bin/python3", "-IS", export_v090.__file__, "--check"], env={}, check=True)
        subprocess.run(["/usr/bin/python3", "-IS", export_v010.__file__, "--check"], env={}, check=True)

    def test_strict_is_automatic_for_package_defaults_and_optional_for_archives(self):
        doc = {
            "schema": export.RUN_SCHEMA, "split": "dev", "hardware_profile": "cpu-1",
            "quarantine_policy": "excluded", "case_ids": ["toy"], "methods": ["peer"],
            "n_seeds": 2, "cells": [["b0000-m0", "ok"], ["b0001-m0", "crash"]],
            "per_case": {"toy": {"peer": {"status": {"ok": 1, "crash": 1}}}},
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sample.json"
            path.write_text(json.dumps(doc))
            self.assertEqual(export.load_run_dynamic(path, "dev")[0], doc)
            with self.assertRaisesRegex(ValueError, "crash"):
                export.load_run_dynamic(path, "dev", require_complete=True)
            doc["budget"] = {"package_defaults": True}
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "crash"):
                export.load_run_dynamic(path, "dev")
            doc["cells"].pop()
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "missing"):
                export.load_run_dynamic(path, "dev")

    def test_bnn_protocol_takes_medians_and_drops_scores_of_failed_seeds(self):
        def row(method, seed, status="ok", **scores):
            return {"case_id": "bnn_yacht_tanh3", "method": method, "seed": seed, "status": status, **scores}
        doc = {"schema": export.BNN_PROTOCOL_SCHEMA, "n_draws": 4000, "rows": [
            row("numenomics_whitebox:/w", 0, lppd=1.0), row("numenomics_whitebox:/w", 1, lppd=3.0),
            row("wiese_nuts", 0, lppd=1.0), row("wiese_nuts", 1, status="timeout"),
            row("wiese_nuts:64", 0, lppd=0.5),
        ]}
        own, paper, small = export.bnn_protocol_block(doc, "p.json")["rows"]
        self.assertEqual((own["method"], own["access_contract"], own["lppd"]), ("numenomics", "whitebox", 2.0))
        self.assertNotIn("lppd", paper)
        self.assertEqual((small["method"], small["size"]), ("wiese_nuts", 64))
        doc["rows"].append(row("wiese_nuts:64", 0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            export.bnn_protocol_block(doc, "p.json")

    def test_optional_fields_and_unrounded_signed_risk(self):
        legacy = {"bias_ess": {"bias_ess": 1.25}, "reliability": "silent_fail"}
        original = export.apin_context(legacy)
        self.assertEqual(original["bias_ess"], 1.25)
        self.assertNotIn("paired_risk", original)
        self.assertNotIn("warmup_s", original)
        self.assertNotIn("debiased_bias_ess", original)
        pair = {"mean_diff": -0.02, "ci95_low": -0.04, "ci95_high": 0.0, "n_blocks": 8}
        agg = {**legacy, "median_warmup_s": 0.0, "paired_risk_vs_numenomics": pair,
               "bias_ess": {**legacy["bias_ess"], "mean_std_risk": -1e-10, "debiased_bias_ess": 4000}}
        context = export.apin_context(agg)
        self.assertEqual(context["paired_risk"], pair)
        self.assertEqual(context["debiased_bias_ess"], 4000)
        self.assertEqual(context["mean_std_risk"], -1e-10)
        self.assertEqual(context["warmup_s"], 0)

    def test_split_walltime_export_preserves_present_and_omits_absent(self):
        import export_v06_apin_release as export_v06

        # Absent split walltime fields remain absent (archived compatibility / dash rule).
        bare = export.apin_context({"bias_ess": {"bias_ess": 100.0}, "median_wall_s": 1.2})
        for key in ("warmup_s", "sample_s", "sampling_s", "total_s"):
            self.assertNotIn(key, bare)

        # Present split walltime fields thread through v05 and v06 exporters cleanly.
        agg = {
            "n": 2,
            "status": {"ok": 2},
            "reliability": "ok",
            "rungs": {"Precision": 2},
            "median_n_rel": 1000.0,
            "median_wall_s": 1.5,
            "median_evals": 4000.0,
            "median_compile_s": 0.018,
            "median_warmup_s": 0.5,
            "median_sample_s": 0.95,
            "median_sampling_s": 0.95,
            "median_total_s": 1.52,
            "bias_ess": {"bias_ess": 600.0},
        }
        ctx = export.apin_context(agg)
        self.assertEqual(ctx["compile_s"], 0.018)
        self.assertEqual(ctx["warmup_s"], 0.5)
        self.assertEqual(ctx["sample_s"], 0.95)
        self.assertEqual(ctx["total_s"], 1.52)

        run_doc = {
            "schema": export.RUN_SCHEMA,
            "plan_id": "testplan",
            "split": "applied_v06",
            "hardware_profile": "cpu-4",
            "quarantined_shards": [],
            "quarantine_policy": "excluded",
            "n_draws": 1000,
            "n_seeds": 2,
            "case_ids": ["exact_bimodal_2d"],
            "methods": ["numenomics_whitebox:/w", "stanli"],
            "cells_columns": list(export.CELLS_COLUMNS),
            "cells": [
                ["b0000-m0", "ok", "Precision", 1000, 1.5, 4000, 0],
                ["b0000-m1", "ok", "Precision", 1000, 1.5, 4000, 0],
                ["b0001-m0", "ok", "Precision", 1000, 1.5, 4000, 0],
                ["b0001-m1", "ok", "Precision", 1000, 1.5, 4000, 0],
            ],
            "per_case": {"exact_bimodal_2d": {"numenomics_whitebox:/w": agg, "stanli": agg}},
        }
        rel = export_v06.build_v06_dual_mode_release(run_doc)
        stanli_apin = rel["paper_evals"]["targets"][0]["methods"]["stanli"]["apin"]
        self.assertEqual(stanli_apin["compile_s"], 0.018)
        self.assertEqual(stanli_apin["warmup_s"], 0.5)
        self.assertEqual(stanli_apin["sample_s"], 0.95)
        self.assertEqual(stanli_apin["total_s"], 1.52)

        # GPU cell threads split walltime when present and omits it when absent.
        gpu_rec = {
            "method": "blackjax_nuts_t4",
            "wall_s_median": 5.5,
            "metrics": {
                "cases": [{
                    "case": "gpu_highd_bimodal_64d",
                    "ok": "2/2",
                    "wall_s": 5.5,
                    "bias_ess": 300.0,
                    "compile_s": 2.2,
                    "warmup_s": 1.1,
                    "sample_s": 1.6,
                    "total_s": 5.5,
                }],
            },
        }
        gcell, _ = export.gpu_cell(gpu_rec, "gpu_highd_bimodal_64d")
        self.assertEqual(gcell["apin"]["compile_s"], 2.2)
        self.assertEqual(gcell["apin"]["warmup_s"], 1.1)
        self.assertEqual(gcell["apin"]["sample_s"], 1.6)
        self.assertEqual(gcell["apin"]["total_s"], 5.5)

    def test_dim_of_covers_all_v08_models_bnn_and_applied_v06(self):
        from harness.models import ALL_PDB_DIMENSIONS

        for cid, expected in ALL_PDB_DIMENSIONS.items():
            self.assertEqual(export.dim_of(cid), expected, cid)
        for cid, expected in (
            ("bnn_diabetes_tanh3", 38),
            ("friends_breast_cancer_bnn", 259),
            ("friends_ordinal_j5_k4", 17),
            ("friends_hmetad_sdt", 22),
            ("friends_gp_lengthscale_funnel", 27),
            ("friends_horseshoe_sparse", 244),
            ("friends_pk_ode_hier", 49),
            ("friends_meas_error_missing", 199),
            ("friends_dyadic_network", 188),
            ("friends_weibull_survival", 57),
            ("friends_mrp_crossed_logistic", 95),
            ("friends_hmm_regime", 42),
        ):
            self.assertEqual(export.dim_of(cid), expected, cid)
        for cid in export.TEXTBOOK_MODELS:
            self.assertIsInstance(export.dim_of(cid), int, cid)
        # Archived GPU case without suffix remains None for v0.7.2 byte-identity
        self.assertIsNone(export.dim_of("gpu_hier_500g_20k"))
