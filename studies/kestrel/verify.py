import unittest
from copy import deepcopy
from benchmark import load, predict, paired, scores


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, cls.knee = load()
        cls.rows = predict(cls.panels, cls.knee)

    def test_coverage(self):
        self.assertEqual(len(self.rows), 970 * 6)
        for r in self.rows:
            self.assertNotEqual(r["anchor"], r["id"])
            self.assertIn(r["donors"], [8, 9])
            self.assertGreater(r["rps"], 10)
            if r["method"] == "Frozen saturation":
                self.assertLess(r["predicted_tps"], r["saturation_ceiling_tps"])
        self.assertEqual(len({r["anchor"] for r in self.rows}), 54)
        self.assertEqual(len({r["id"] for r in self.rows}), 970)

    def test_no_target_outcome_leakage(self):
        altered = deepcopy(self.panels)
        workload = next(iter(altered))[0]
        for key, panel in altered.items():
            if key[0] != workload:
                continue
            for rate, row in panel.items():
                if rate > 10:
                    for k in (
                        "output_throughput",
                        "peak_running",
                        "component_W",
                        "total_output_tokens",
                        "extra_s",
                        "component_J_per_output",
                    ):
                        row[k] *= 2
        for orig, new in zip(self.rows, predict(altered, self.knee), strict=True):
            if orig["workload"] == workload and orig["method"] != "Observed saturation":
                self.assertEqual(orig["predicted_tps"], new["predicted_tps"])
                self.assertEqual(orig["predicted_J"], new["predicted_J"])

    def test_paired_scores(self):
        all_runs = {r["method"]: r for r in scores(self.rows) if r["scope"] == "all"}
        self.assertAlmostEqual(all_runs["Frozen saturation"]["tps_factor"], 1.523, 3)
        self.assertAlmostEqual(all_runs["Empirical gain"]["J_factor"], 1.1595, 4)
        diffs = [r for r in paired(self.rows) if r["comparator"] == "Empirical gain"]
        self.assertEqual(len(diffs), 108)
        self.assertEqual(
            sum(r["reduction_MALE"] > 0 for r in diffs if r["metric"] == "J"), 0
        )
        self.assertEqual(
            sum(r["reduction_MALE"] > 0 for r in diffs if r["metric"] == "tps"), 7
        )


if __name__ == "__main__":
    unittest.main()
