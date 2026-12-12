"""Structural checks for the research referee, independent of sampler results."""

import unittest

import numpy as np

from research.cross import reference as ref
from research.cross.review import summarize
from research.cross.run import score


class CrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = dict(ref.jobs())
        cls.reference = ref.reference(ref.CASES["logistic"], False)

    def test_matched_marginals_can_have_bad_dependence(self):
        ordered = np.asarray([m["quantiles"] for m in self.reference["marginals"]]).T
        native = self.cases["logistic_native"]
        result = score(ordered, native, self.reference)["errors"]
        self.assertEqual(result["w1"], 0)
        self.assertEqual(result["upper"] + result["lower"], 0)
        self.assertGreater(result["cross"], 0.8)
        rotated = self.cases["logistic_rotated"]
        replay = score(
            ordered @ np.asarray(rotated["rotation"]), rotated, self.reference
        )
        for k, v in result.items():
            self.assertAlmostEqual(v, replay["errors"][k], places=11)
        with self.assertRaises(ValueError):
            score(ordered[:-1], native, self.reference)

    def test_reflection(self):
        m = self.reference["marginals"]
        for i, j in [(1, 6), (3, 4)]:
            np.testing.assert_allclose(
                m[i]["quantiles"], -np.array(m[j]["quantiles"])[::-1], atol=1e-10
            )
        cov = np.asarray(self.reference["covariance"])
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)
        np.testing.assert_allclose(
            np.diag(cov), [x["second"] - x["mean"] ** 2 for x in m]
        )

    def test_failure_accounting(self):
        errors = dict.fromkeys(
            ("w1", "lower", "upper", "cross", "mean_sq_error", "second_sq_error"), 0
        )
        summary = summarize(
            [{"status": "ok", "seconds": 1.1, "errors": errors}, {"status": "crash"}]
        )
        self.assertEqual(summary["w1"], "Infinity")
        self.assertEqual(summary["deadlines"], {"1": 0, "5": 1, "15": 1})


if __name__ == "__main__":
    unittest.main()
