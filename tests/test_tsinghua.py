"""Offline checks for the Tsinghua GPU energy comparison."""
import math
import statistics
import unittest

import token_carbon as tc
from scripts import validate_tsinghua as ts


class Tsinghua(unittest.TestCase):
    def setUp(self):
        self.data = ts.load()

    def test_report_is_current(self):
        self.assertEqual(ts.main(["--check"]), 0)

    def test_figures_match_the_medians_the_paper_prints(self):
        for task, steady, cycle in (("chat", 0.747, 4.002), ("code", 1.494, 2.830)):
            rows = [r for r in self.data["rows"] if r["task"] == task]
            self.assertEqual(len(rows), 13)
            self.assertEqual(statistics.median(r["steady_j"] for r in rows), steady)
            self.assertEqual(statistics.median(r["cycle_j"] for r in rows), cycle)

    def test_replies_stay_within_the_benchmark_limit(self):
        meta = self.data["_meta"]
        for r in self.data["rows"]:
            self.assertLess(r["request_kj"], r["cycle_kj"])
            self.assertTrue(1 < ts.reply_tokens(r, meta) <= {"chat": 1024, "code": 2048}[r["task"]] * 1.01, r["test"])

    def test_models_without_a_published_active_size_are_not_scored(self):
        unscored = {r["model"] for r in self.data["rows"] if r["active_b"] is None}
        self.assertEqual(unscored, {"DeepSeek-V4-Flash"})
        self.assertFalse(unscored & {r["model"] for r in ts.score(self.data)})

    def test_prediction_is_gpu_energy_not_server_energy(self):
        row = next(r for r in self.data["rows"] if r["id"] == "google/gemma-4-31b-it")
        meta = self.data["_meta"]
        out, given = ts.reply_tokens(row, meta), meta["input_tokens"][row["task"]]
        ls, _ = tc.model_context_profile(row["id"], row["total_b"], row["active_b"])
        est = tc.estimate_it_energy(row["id"], None, row["total_b"], row["active_b"], out, given, 0,
                                    tc._pred_duration_s(row["active_b"], out, given, 0, row["bits"], ls), row["bits"], "user", False,
                                    hardware="h100", apply_idle=False)
        self.assertAlmostEqual(ts.predict(row, meta)["mid"] * tc.IT_TO_GPU_RATIO, est["it_wh_mid"] * 3600 / out)

    def test_the_reading_at_64_requests_is_closer_than_the_median_here_and_on_other_data(self):
        def oss():
            return [r for r in ts.score(self.data) if r["id"] == ts.GPT_OSS]
        now, other = oss(), ts.mlenergy_ratios()
        with ts.with_medians():
            old, old_other = oss(), ts.mlenergy_ratios()
        self.assertEqual(({r["source"] for r in old}, {r["source"] for r in now}), ({"h200"}, {"h200"}))
        self.assertGreater(len(other), 5)
        for a, b in [*zip(other, old_other, strict=True), *((x["ratio"], y["ratio"]) for x, y in zip(now, old, strict=True))]:
            self.assertLess(a, b)
        self.assertLess(abs(math.log(ts.bias(other))), abs(math.log(ts.bias(old_other))))
        self.assertIn("gpu_j_at_64", tc.INFERENCEX_POWER[ts.GPT_OSS]["rows"][0])   # the patch is gone again

    def test_error_measures(self):
        self.assertAlmostEqual(ts.typical([2, 0.5]), 2)
        self.assertAlmostEqual(ts.bias([2, 0.5]), 1)
        rows = [{"mid": m, "steady_j": s} for m, s in ((1, 10), (2, 20), (3, 900))]
        self.assertAlmostEqual(ts.rank_agreement(rows), 1)
        scored = ts.score(self.data)
        self.assertTrue(math.isfinite(ts.typical([r["ratio"] for r in scored])))
        self.assertTrue(all(0 < r["req_j"] < r["cycle_j"] for r in scored))


if __name__ == "__main__":
    unittest.main()
