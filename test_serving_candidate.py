"""Checks for the offline candidate. Target power and rates never enter the forecast."""

import json
import math
import unittest

from scripts import serving_candidate as model, validate_candidate as audit


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(audit.SNAP.read_text(encoding="utf-8"))
        cls.refs = audit.references(cls.data)
        cls.target = model.Case("h100", "llama2-70b", "Server", 450)

    def test_units_and_caps(self):
        self.assertEqual(model.node_watts(self.target), 6060)
        self.assertAlmostEqual(model.with_rate(self.target, 20000), 0.303)
        rate = model.forecast(self.target, self.refs)
        self.assertAlmostEqual(model.estimate(self.target, self.refs) * rate, 6060)
        uncapped = model.Case("h100", "llama2-70b", "Server")
        self.assertGreater(model.node_watts(uncapped), 6060)
        self.assertEqual(model.forecast(uncapped, self.refs), rate)

    def test_reference_split(self):
        self.assertEqual(len(self.refs), 197)
        self.assertEqual(len(self.data["b300"]), 30)
        self.assertTrue(
            all(
                r.vendor not in audit.EXCLUDE and r.case.gpu != "b300"
                for r in self.refs
            )
        )
        self.assertEqual(len(set(c for c, _, _ in audit.wall_rows())), 18)

    def test_target_is_excluded(self):
        # Extreme rates in the target accelerator and the other scenario must have zero effect.
        extra = [
            model.Reference(c, "x", 1e12)
            for c in (self.target, model.Case("h200", "llama2-70b", "Offline"))
        ]
        self.assertEqual(
            model.forecast(self.target, self.refs),
            model.forecast(self.target, self.refs + extra),
        )
        with self.assertRaises(ValueError):
            model.forecast(self.target, extra)

    def test_holdout_variants(self):
        refs = [
            model.Reference(
                model.Case("h200", "llama2-70b-interactive", "Server"), "x", 1
            )
        ]
        with self.assertRaises(ValueError):
            model.forecast(self.target, refs, unseen_workload=True)
        with self.assertRaises(ValueError):
            model.forecast(
                self.target,
                [model.Reference(model.Case("h200", "llama2-70b", "Server"), "x", 1)],
                unseen_generation=True,
            )

    def test_weighting(self):
        c = model.Case("h200", "llama2-70b", "Server")
        refs = [model.Reference(c, "first", 100)] * 20 + [
            model.Reference(c, "second", 400)
        ]
        self.assertAlmostEqual(model.forecast(self.target, refs, scaling="raw"), 200)

    def test_invalid_inputs(self):
        for bad in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                model.with_rate(self.target, bad)
            with self.assertRaises(ValueError):
                model.Case("h200", "llama2-70b", "Server", bad)
            with self.assertRaises(ValueError):
                model.ideal_rate(self.target, batch_scale=bad)
        with self.assertRaises(ValueError):
            model.Case("h100", "llama2-70b", "Server", 900)

    def test_b300_forecasts(self):
        for name, offline, server in [
            ("llama2-70b", 140491, 133451),
            ("llama3.1-8b", 207545, 196887),
        ]:
            for mode, expected in [("Offline", offline), ("Server", server)]:
                case = model.Case("b300", name, mode)
                self.assertEqual(round(model.forecast(case, self.refs)), expected)

    def test_scoring(self):
        err, bias, low, worst = audit.score([2, 0.5])
        self.assertEqual((err, bias, low, worst), (2, 1, 1, 2))

    def test_report(self):
        self.assertEqual(
            audit.report(self.data), audit.REPORT.read_text(encoding="utf-8")
        )
