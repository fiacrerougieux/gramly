"""Checks for the load scaling test and its fixed rule."""
import json
import math
import unittest

from scripts import validate_load_scaling as scaling


def row(users, joules, **changes):
    return {"source": "inferd", "machine": "box", "accelerators": 1, "model": "Qwen4-35B-A3B", "weights": "Q4", "engine": "e",
            "drafter": "none", "workload": "w", "input_tokens": 4096, "output_tokens": 512, "users": users, "j_per_token": joules, **changes}


class LoadScaling(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(scaling.main(["--check"]), 0)

    def test_repeats_average_and_the_highest_eligible_load_is_used(self):
        found = scaling.sweeps([row(1, 4), row(1, 9), row(16, 2), row(32, 1), row(64, 0.1)])
        self.assertEqual([s["users"] for s in found], [32])
        self.assertAlmostEqual(found[0]["measured"], 6)

    def test_ineligible_sweeps_are_skipped(self):
        for rows in ([row(1, 4), row(8, 2)], [row(4, 4), row(16, 2)], [row(1, 4, model="unknown"), row(16, 2, model="unknown")],
                     [row(1, 4, not_comparable="draft"), row(16, 2)], [row(1, 4), row(16, 2, weights="Q8")]):
            self.assertEqual(scaling.sweeps(rows), [])

    def test_seen_and_drafted_sweeps_cannot_decide_the_test(self):
        groups = [scaling.sweeps([row(1, 4, **c), row(16, 1, **c)])[0]["group"]
                  for c in ({}, {"drafter": "release default"}, {"source": "yt-experiment-002"})]
        self.assertEqual(groups, ["primary", "secondary", "seen"])

    def test_machines_carry_equal_weight(self):
        self.assertAlmostEqual(scaling.typical([("a", 4), ("b", 1), ("b", 1), ("b", 1)]), 2)
        self.assertAlmostEqual(scaling.typical([("a", 0.5)]), scaling.typical([("a", 2)]))

    def test_published_outcome(self):
        ev = scaling.evaluate(json.loads(scaling.DATA.read_text(encoding="utf-8"))["rows"])
        self.assertEqual(scaling.PASS_AT, 1.5)
        self.assertFalse(ev["passed"])
        self.assertEqual(ev["primary"]["n"], 5)
        self.assertTrue(math.isclose(ev["primary"]["error"], 1.82, abs_tol=0.01))


if __name__ == "__main__":
    unittest.main()
