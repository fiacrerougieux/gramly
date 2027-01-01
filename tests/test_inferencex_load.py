"""The default reads InferenceX at the load it says it assumes."""
import json
import math
import unittest

import token_carbon as tc
from scripts import refresh_inferencex as rx


class ReadingAtOneLoad(unittest.TestCase):
    def test_median_at_the_load_or_a_line_between_the_nearest(self):
        self.assertEqual(rx._at_load([(64, 1.0), (64, 3.0), (1, 50.0), (512, 0.1)], 64), 2.0)
        # 64 sits halfway between 32 and 128 on a log scale, so this is their geometric mean.
        self.assertAlmostEqual(rx._at_load([(4, 90.0), (32, 4.0), (128, 1.0), (256, 0.5)], 64), 2.0)
        for one_sided in ([], [(8, 2.0), (32, 1.0)], [(128, 1.0)]):
            self.assertIsNone(rx._at_load(one_sided, 64))

    def test_the_stored_load_is_the_one_the_estimator_assumes(self):
        self.assertEqual(rx.DEFAULT_LOAD, tc.BATCH)
        rows = [r for m in json.loads(rx.OUT_PATH.read_text(encoding="utf-8"))["models"].values() for r in m["rows"]
                if r["basis"] != "gpu_tdp_provisioned"]
        self.assertGreater(len(rows), 60)
        for r in rows:
            self.assertGreater(r["gpu_j_at_64"], 0)
            self.assertLessEqual(r["gpu_j_at_64"], 2 * r["gpu_j_p50"])

    def test_the_middle_uses_it_and_the_range_still_covers_the_sweep(self):
        row = {"gpu_family": "h100", "gpu_j_p25": 1.0, "gpu_j_p50": 2.0, "gpu_j_p75": 4.0, "interactivity_tok_s_p50": 90}
        lo, mid, hi, _, speed = tc._row_it_j(row)
        at = {**row, "gpu_j_at_64": 1.2, "interactivity_tok_s_at_64": 40}
        lo2, mid2, hi2, _, speed2 = tc._row_it_j(at)
        self.assertAlmostEqual(mid2 / mid, 0.6)
        self.assertEqual((lo, hi, speed, speed2), (lo2, hi2, 90, 40))
        # A reading outside the widened range stretches it, so the middle never leaves its own range.
        for value in (0.001, 1000.0):
            a, m, b, *_ = tc._row_it_j({**row, "gpu_j_at_64": value})
            self.assertTrue(a <= m <= b and math.isfinite(b))


if __name__ == "__main__":
    unittest.main()
