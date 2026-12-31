import unittest
from collections import Counter
from studies.allocation.replay import replay, compare, observed, scenario, split


class Tests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(split(42, {}), ({}, 42))
        self.assertEqual(split(42, {"x": 0}, 3), ({"x": 0}, 42))

    def test_invalid(self):
        for x in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                split(1, {"x": x})
        with self.assertRaises(ValueError):
            split(1, {}, 2)

    def test_tie(self):
        self.assertEqual(compare(99, 101), "tie")
        self.assertEqual(compare(99, 102), "A")

    def test_reversal(self):
        c = scenario([100, 100], False, True, 1000)
        self.assertEqual(len(c["reversals"]), 8)
        self.assertEqual(c["A"]["overlap"]["target"], 7500)
        self.assertEqual(c["B"]["overlap"]["target"], 3000)

    def test_retry(self):
        c = scenario([100, 100], True, False, 1000)
        self.assertEqual(c["A"]["equal"]["target"], 6000)
        self.assertEqual(c["A"]["overlap"]["target"], 6750)

    def test_grid(self):
        data = replay()
        self.assertEqual(len(data["synthetic"]), 32)
        self.assertEqual(
            Counter(len(c["reversals"]) for c in data["synthetic"]), {8: 24, 5: 8}
        )
        for c in data["synthetic"]:
            self.assertFalse(c["robust"])
            self.assertEqual((c["ties"], c["pairs"]), (0, 15))
            for side in "AB":
                for row in c[side].values():
                    held = 0 if c["share_idle"] else c["idle_J"]
                    self.assertEqual(row["unassigned"], held)
                    self.assertAlmostEqual(
                        (row["target"] + row["other"]) / 2, (row["meter"] - held) / 2
                    )

    def test_trace(self):
        o = observed()
        self.assertEqual((o["hours"], o["empty_hours"]), (645, 439))
        self.assertIsNone(o["reversal_rate"])
        self.assertEqual(o["decision"], "abstain")
        self.assertEqual(o["eligible_service_pairs"], 0)
        self.assertEqual(round(100 * o["empty_fraction"], 1), 66.4)
        self.assertEqual(round(o["pooled_J_per_output"], 1), 87.5)
        self.assertEqual(round(o["occupied_J_per_output"], 1), 29.4)
        for factor, expected in [(1, 13.1), (4, 16.4)]:
            a = o["allocations"][f"decode{factor}_poolTrue"]
            self.assertAlmostEqual(a["unassigned_J"], 0)
            self.assertEqual(
                round(100 * a["model_J"]["qwen3_vl_235b"] / o["total_J"], 1), expected
            )
            self.assertEqual(
                o["allocations"][f"decode{factor}_poolFalse"]["unassigned_J"],
                o["empty_J"],
            )
        for a in o["allocations"].values():
            self.assertAlmostEqual(
                sum(a["model_J"].values()) + a["unassigned_J"], o["total_J"], places=4
            )
