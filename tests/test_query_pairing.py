import math
import unittest
from datetime import datetime, timedelta
from studies.pairing.replay import audit, integrate, scenarios, smooth, witness


class PairTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2024, 1, 1)
        self.raw = "".join(
            f"Time,01-01-2024 00:00:0{i}.000,Watts,{v}\n"
            for i, v in enumerate([10, 20, 40])
        )

    def test_partial_boundaries(self):
        self.assertEqual(
            integrate(
                self.raw,
                self.start + timedelta(seconds=0.5),
                self.start + timedelta(seconds=1.25),
            ),
            (10, 20, 1),
        )

    def test_unbracketed(self):
        with self.assertRaises(ValueError):
            integrate(self.raw, self.start, self.start + timedelta(seconds=3))

    def test_gap_or_bad_reading(self):
        for raw in [
            self.raw.replace("01.000", "01.200"),
            self.raw.replace("Watts,20", "Watts,nan"),
        ]:
            with self.assertRaises(ValueError):
                integrate(raw, self.start, self.start + timedelta(seconds=2))

    def test_marginals(self):
        for build in [witness, smooth]:
            values = build(101, 1000, {0: 100, 50: 1000, 100: 1900})
            self.assertEqual(values[::50], [100, 1000, 1900])
            self.assertEqual(sum(values) // 101, 1000)
            self.assertEqual(sorted(values), values)

    def test_invalid_summary(self):
        with self.assertRaises(ValueError):
            witness(10, 101, {0: 10, 9: 100})

    def test_pairing_changes_direction(self):
        r = scenarios(5, 6, [2, 8], [3, 9], 0)["examples"]
        self.assertEqual(r["same_rank"]["agreements"], 2)
        self.assertEqual(r["opposite_rank"]["reversals"], 1)

    def test_overlapping_equal_rule(self):
        r = scenarios(5, 6, [2, 8], [3, 9], 0.1)
        for x in r["examples"].values():
            self.assertEqual((x["strict"], x["ties"]), (0, 2))

    def test_aggregate_conservation(self):
        vals = smooth(101, 1000, {0: 100, 50: 1000, 100: 1900})
        self.assertAlmostEqual(math.fsum(333 * v / sum(vals) for v in vals), 333)


class CountTests(unittest.TestCase):
    def test_local_match(self):
        from studies.pairing.counts import count_pairs

        a = {"private-a": 2, "private-b": 8}
        b = {"private-b": 3, "private-a": 9}
        out = count_pairs(a, b, 10, 12, 2)
        self.assertEqual(out["rate"], 0.5)
        self.assertEqual(out, count_pairs(b, a, 12, 10, 2))
        self.assertNotIn("private", str(out))
        self.assertIsNone(count_pairs(a, b, 10, 12, 2, 0.1)["rate"])

    def test_bad_match(self):
        from studies.pairing.counts import count_pairs

        for b in ({"y": 1}, {"x": 0}, {"x": False}, {"x": math.nan}):
            with self.assertRaises(ValueError):
                count_pairs({"x": 1}, b, 10, 12, 1)


class PublishedExample(unittest.TestCase):
    def test_replay(self):
        result = audit()
        self.assertIsNone(result["empirical_reversal_rate"])
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(
            [round(r["previous_J_per_query"], 3) for r in result["runs"]],
            [30.777, 32.343],
        )
        self.assertAlmostEqual(
            result["equal_share_overlap_threshold"], 0.024812786, places=8
        )
        for method, expected in {
            "witness": [(1, 46788), (0, 46788)],
            "smooth": [(13, 45750), (0, 45183)],
        }.items():
            for i, case in enumerate(result["synthetic_only"][method]):
                a, b = case["examples"].values()
                self.assertEqual(
                    (a["reversals"], b["reversals"]), expected[i] if i < 2 else (0, 0)
                )
                for row in (a, b):
                    self.assertEqual(row["strict"] + row["ties"], 93576)
                    if i >= 2:
                        self.assertEqual(row["strict"], 0)
