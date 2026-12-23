"""Release compatibility and the publication boundary for new bake-offs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_v05_apin_release as export


class Paper18ExportTests(unittest.TestCase):
    @unittest.skipUnless(Path("/usr/bin/python3").exists(), "system Python unavailable")
    def test_stdlib_export(self):
        subprocess.run(["/usr/bin/python3", "-IS", export.__file__, "--check"], env={}, check=True)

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
