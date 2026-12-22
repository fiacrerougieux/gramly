import unittest

from scripts import continuous_routing as h


class ContinuousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = h.study()

    def test_partition(self):
        for total, active in ((30.5, 3.3), (8000, 80), (2560, 80)):
            for share in h.SHARES.values():
                e, k, _, _ = h.route(total, active, share)
                expert = (total - active) * e / (e - k)
                self.assertAlmostEqual(total - expert, share * active)
                self.assertAlmostEqual(total - expert + expert * k / e, active)
        for args in ((0, 1), (100, 99), (100, 0), (100, 3, 1)):
            with self.assertRaises(ValueError):
                h.route(*args)

    def test_known_ratio(self):
        # 256 total and 16 active with 8 shared implies 8/248.
        actual = h.estimate(256, 16, 8, 64)
        expected = h.tc.energy(
            256,
            16,
            500,
            0,
            quant_bits=8,
            batch=64,
            uncached_in_tokens=500,
            routing=(248, 8, 1.0, 1.0),
        )
        self.assertAlmostEqual(actual.server_wh, expected.server_wh)

    def test_continuity(self):
        for review in self.data["reviews"].values():
            self.assertEqual(review["covered"], 360)
            self.assertEqual(review["fallback"], 0)
            self.assertEqual(len(review["probes"]), 36)
            for p in review["probes"]:
                self.assertAlmostEqual(p["ratio"], 1, places=6)

    def test_promotion(self):
        for name, r in self.data["reviews"].items():
            self.assertTrue(r["gates"]["accuracy"])
            self.assertEqual(r["gates"]["bias"], name == "three_quarters")
            self.assertFalse(r["gates"]["robustness"])
            self.assertFalse(r["gates"]["families"])
            self.assertIsNone(r["gates"]["independent"])
            self.assertEqual(r["decision"], "hold")

    def test_alignment_extrema(self):
        samples = [
            dict(time_relative_s=t, power_w=w)
            for t, w in [(0, 2), (1, 10), (3, 1), (5, 4)]
        ]
        self.assertEqual(h.traces.bounds(samples, 2), (2, 20))
        self.assertEqual(h.traces.bounds(samples, 2.5), (7, 21))
        with self.assertRaises(ValueError):
            h.traces.bounds(samples, 6)

    def test_external(self):
        self.assertEqual(len(self.data["external"]), 3)
        for r in self.data["external"]:
            self.assertLess(r["predictions"]["legacy"], r["low_j_per_output"])
            self.assertLess(r["low_j_per_output"], r["high_j_per_output"])
            for name in h.SHARES:
                self.assertGreater(r["predictions"][name], r["high_j_per_output"])

    def test_artifacts(self):
        for path, content in h.artifacts().items():
            self.assertEqual(path.read_text(encoding="utf-8"), content, str(path))
