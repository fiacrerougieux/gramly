"""Range check: coverage counted by model or server, and the small-sample range."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts import validate_ranges as vr  # noqa: E402


class Coverage(unittest.TestCase):
    def test_each_group_counts_once(self):
        s = vr.share({"a": [True] * 9, "b": [False], "c": [True, False]})
        self.assertEqual((s["hits"], s["n"], s["groups"], s["all_in"], s["none_in"]), (10, 12, 3, 1, 1))
        self.assertAlmostEqual(s["by_group"], 0.5)

    def test_published_shares_match_the_data(self):
        rates = [round(s["hits"] / s["n"], 2) for s in vr.fitted().values()]
        self.assertEqual((min(rates), max(rates)), tc.RANGE_COVERAGE)
        self.assertEqual(round(vr.outside_rate(vr.outside()), 2), tc.OUTSIDE_RANGE_COVERAGE)

    def test_blind_predictions_still_describe_the_current_estimate(self):
        """OUTSIDE_RANGE_COVERAGE quotes frozen predictions, so the default must not have moved since."""
        rows = [r for r in vr.read("data/frozen_predictions.json")["sweetspot"]["rows"]
                if vr.sweetspot.MODELS[r["model"]][1] >= 7]
        self.assertEqual(len(rows), 245)
        for r in rows:
            slug, size = vr.sweetspot.MODELS[r["model"]]
            now = vr.sweetspot.predict(slug, size, r["input"], r["output"])
            for a, b in zip(now, r["default"], strict=True):
                self.assertAlmostEqual(a / b, 1, delta=0.01)

    def test_every_hybrid_miss_is_llama_2_on_an_h100(self):
        misses = {(r["gpu"], r["workload"].removesuffix("-interactive")) for r in vr.read("reports/Hybrid validation.json")["rows"]
                  if not r["interval"]["energy"][0] <= r["actual"]["energy"] <= r["interval"]["energy"][1]}
        self.assertEqual(misses, {("h100", "llama2-70b"), ("h100_nvl", "llama2-70b")})
        by = vr.hybrid_by_system()
        self.assertEqual((len(by), sum(map(sum, by.values())), sum(map(len, by.values()))), (5, 12, 18))


class SmallSampleRange(unittest.TestCase):
    def test_t_range_matches_a_hand_calculation(self):
        low, high = vr.t_range([0, 1, 2, 3, 4])
        half = 2.132 * math.sqrt(1.2) * math.sqrt(2.5)
        self.assertAlmostEqual(low, 2 - half)
        self.assertAlmostEqual(high, 2 + half)
        normal = vr.t_range([0, 1, 2, 3, 4], normal=True)
        self.assertLess(normal[1] - normal[0], high - low)

    def test_the_server_left_out_does_not_set_its_own_range(self):
        rows = [{"system": s, "e": v} for s, v in zip("abcdef", (0, .1, -.1, .05, -.05, 5), strict=True)]
        self.assertEqual(vr.leave_one_out(rows, "e")["systems"], 5)

    def test_servers_needed(self):
        self.assertEqual((vr.servers_needed(0.67), vr.servers_needed(0.75)), (19, 40))
        self.assertAlmostEqual(vr.at_most(12, 18, 0.9), 0.0064, 4)
        with self.assertRaises(ValueError):
            vr.servers_needed(0.9)


class Report(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(vr.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
