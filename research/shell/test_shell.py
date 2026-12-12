"""Small deterministic checks for the two independent decision rules."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.shell.replay import BURN, correction, replay
from research.shell.review import compare, cross_gate, index


class ShellAudit(unittest.TestCase):
    def test_warmup_state_and_repeat(self):
        stream = np.zeros((BURN + 4, 3))
        stream[:, -1] = -0.5
        target = np.zeros(len(stream))
        target[BURN + 1 :] = [-np.inf, -0.2, -0.8]
        np.testing.assert_array_equal(
            replay(stream, target), [BURN, BURN + 2, BURN + 2]
        )
        target[0] = -np.inf
        with self.assertRaises(ValueError):
            replay(stream, target)

    def test_known_moments_and_rejection(self):
        args = (
            np.array([2.0]),
            np.array([[1.0]]),
            {"marginals": [{"mean": 2.0, "second": 5.0}]},
        )
        proposed = np.array([[1.0], [4.0]])
        all_accepted = correction(proposed, proposed, *args)
        self.assertEqual(all_accepted["mean_sq_error"], 0)
        self.assertEqual(all_accepted["second_sq_error"], 0)
        rejected = correction(np.array([[1.0], [1.0]]), proposed, *args)
        self.assertEqual(rejected["corrected_mean"], [0.5])
        self.assertEqual(rejected["corrected_second"], [-2.5])

    def test_missing_and_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "rows"
            line = json.dumps({"case": "a", "seed": 1, "method": "cloud"}) + "\n"
            for contents in ("", line + line):
                p.write_text(contents)
                with self.assertRaises(ValueError):
                    index(p, {("a", 1, "cloud")})
        self.assertFalse(
            compare([{"status": "failed"}], [{"status": "ok"}])["complete"]
        )

    def test_separate_decisions(self):
        parents = {"lower": 0.1, "upper": 0.1, "w1": 0.2}
        shell = {**parents, "w1": 0.1, "deadlines": {"15": 8}}
        report = {"pooled": parents, "affine": parents, "shell": shell}
        estimates = {
            "shell": {
                "complete": True,
                "mean_sq_error": {"raw": 1, "corrected": 0.8},
                "second_sq_error": {"raw": 1, "corrected": 1},
            }
        }
        self.assertEqual(
            cross_gate(report, estimates), {"exploration": [], "estimator": []}
        )
        shell["w1"] = 0.2
        self.assertEqual(len(cross_gate(report, estimates)["exploration"]), 2)
        estimates["shell"]["mean_sq_error"]["corrected"] = 0.81
        self.assertEqual(cross_gate(report, estimates)["estimator"], ["mean_sq_error"])
        estimates["shell"]["complete"] = False
        self.assertIn("missing replay", cross_gate(report, estimates)["exploration"])
