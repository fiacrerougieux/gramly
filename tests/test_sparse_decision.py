import math
import unittest
from scripts import sparse_decision as s


class SparseDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.j, cls.k = s.study()

    def test_phase_h_parity(self):
        for r in s.h.g.measured_rows():
            n = 400 if r["task"] == "lm-arena-chat" else round(r["avg_output_len"])
            old = s.h.predict(r, n)
            new = s.ratios(r, n)
            self.assertAlmostEqual(new["legacy"], old["legacy"])
            self.assertAlmostEqual(new["continuous"], old["three_quarters"])
            self.assertAlmostEqual(
                new["blend"] ** 2, old["legacy"] * old["three_quarters"]
            )
            if r["task"] == "gpqa":
                self.assertEqual(new["length"], new["context"])

    def test_occupancy(self):
        r = s.h.g.measured_rows()[0]
        same = s.ratios(dict(r, avg_batch_size=r["max_num_seqs"]), 400)
        self.assertEqual(same["occupancy"], same["length"])
        changed = s.ratios(dict(r, avg_batch_size=4.25), 400)
        self.assertGreater(changed["occupancy"], same["occupancy"])
        self.assertEqual(changed["length"], same["length"])

    def test_parallel_groups(self):
        groups = self.j["parallelism"]
        self.assertEqual(len(groups), 62)
        self.assertTrue(all(len(g["tp"]) > 1 and g["spread"] >= 1 for g in groups))

    def test_equal_publisher_mass_and_quantile_boundary(self):
        rows = [dict(publisher="a", x=1)] * 100
        self.assertEqual(s.radius(rows + [dict(publisher="b", x=0.25)], "x"), 4)
        self.assertEqual(
            s.radius(
                rows + [dict(publisher="b", x=2)] * 4 + [dict(publisher="b", x=4)], "x"
            ),
            2,
        )
        with self.assertRaises(ValueError):
            s.radius([], "x")

    def test_holdout_and_score(self):
        rows = [
            dict(task="chat", publisher=p, **dict.fromkeys(s.POINTS, x))
            for p, x in (("a", 2), ("b", 0.5), ("c", 4))
        ]
        fold = next(r for r in s.intervals(rows) if r["held_out"] == "c")
        self.assertEqual(fold["factor"], 2)
        self.assertEqual(fold["hits"], 0)
        self.assertAlmostEqual(fold["log_score"], 22 * math.log(2))

    def test_intervals(self):
        for m in s.POINTS:
            folds = [r for r in self.k["intervals"] if r["method"] == m]
            self.assertEqual(sum(r["runs"] for r in folds), 250)
            for r in folds:
                self.assertNotIn(r["held_out"], r["calibration_publishers"])
                self.assertEqual(r["runs"] + r["calibration_runs"], 125)
                self.assertEqual(r["width"], r["factor"] ** 2)
        self.assertEqual(
            sum(r["hits"] for r in self.k["intervals"] if r["method"] == "continuous"),
            234,
        )

    def test_hold(self):
        self.assertEqual(self.k["decision"], "retain legacy")
        self.assertFalse(self.k["publish_intervals"])
        for gates in self.k["gates"].values():
            self.assertIsNone(gates["independent"])
            self.assertFalse(gates["families"])
            self.assertFalse(gates["robustness"])

    def test_artifacts(self):
        for path, content in s.artifacts():
            self.assertEqual(path.read_text(encoding="utf-8"), content, str(path))
