import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.warp.review import compare, cross_gate, transfer_draws, transfer_summary
from research.warp.run import HMC, attempt


class TransferChecks(unittest.TestCase):
    def test_incomplete_pair(self):
        rows = [{"status": "failed", "seed": 1, "seconds": 0.2}] * 3
        self.assertEqual(transfer_summary(rows)["mean"], "Infinity")
        result = compare("transfer", {m: rows for m in HMC})
        self.assertIn("pooled failed or late", result["blocked"])
        self.assertIn("warp failed or late", result["blocked"])

    def test_tied_distance_and_tail(self):
        report = {m: {"w1": 1.0, "lower": 0.1, "upper": 0.1} for m in HMC}
        self.assertEqual(len(cross_gate(report)), 2)
        report["warp"]["w1"] = 0.8
        self.assertEqual(cross_gate(report), [])
        report["warp"]["upper"] = 0.2
        self.assertEqual(len(cross_gate(report)), 2)

    def test_constrained_replay_and_tamper(self):
        class Model:
            @staticmethod
            def param_constrain(x, **_):
                return x + 1

        raw = np.arange(12.0).reshape(6, 2)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.warp.run.peers.rust", return_value=(raw, {"status": "ok"})),
            patch(
                "research.warp.run.transfer.errors", return_value={"mean": {"a": 0.0}}
            ),
        ):
            out = Path(tmp)
            row = attempt(out, out, "case", {}, None, Model(), None, "warp", 147)
            self.assertEqual(row["status"], "ok")
            np.testing.assert_array_equal(transfer_draws(out, row, Model()), raw + 1)
            (out / row["latent"]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                transfer_draws(out, row, Model())

    def test_lost_and_new_passes(self):
        def row(seed, accurate):
            return {"status": "ok", "seed": seed, "accurate": accurate, "seconds": 0.9}

        parent = [row(1, True), row(2, False)]
        groups = {m: parent for m in (*HMC, "oblique")}
        groups["warp"] = [row(1, False), row(2, True)]
        result = compare("slices", groups)
        self.assertEqual(result["gained"], [2])
        self.assertEqual(result["lost"]["pooled"], [1])
        self.assertIn("lost pooled pass", result["blocked"])
