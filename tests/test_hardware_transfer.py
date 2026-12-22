import unittest

from scripts import hardware_transfer as study


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, cls.factors = study.replay()
        cls.ext = study.external()

    def test_held_out(self):
        for factor in self.factors:
            self.assertNotIn(factor["held_out"], factor["publishers"])
            self.assertGreater(factor["runs"], 0)
        for mode in ("gpu", "pooled", "unchanged"):
            for method in study.METHODS:
                rows = [
                    r
                    for r in self.scores
                    if r["calibration"] == mode
                    and r["method"] == method
                    and r["model"] == "all"
                ]
                self.assertEqual(len(rows), 6)
                self.assertEqual(sum(r["runs"] for r in rows), 250)

    def test_gpu_fit_uses_only_other_publishers_on_device(self):
        from statistics import geometric_mean

        sample = [
            r
            for r in study.h.g.measured_rows()
            if r["task"] == "lm-arena-chat"
            and r["gpu_model"] == "B200"
            and study.h.a.publisher(r) != "deepseek-ai"
        ]
        fit = next(
            f
            for f in self.factors
            if f["task"] == "lm-arena-chat"
            and f["held_out"] == "deepseek-ai"
            and f["gpu"] == "B200"
            and f["calibration"] == "gpu"
            and f["method"] == "three_quarters"
        )
        self.assertAlmostEqual(
            fit["factor"],
            geometric_mean(
                1 / study.h.predict(r, 400)["three_quarters"] for r in sample
            ),
        )

    def test_thresholds(self):
        passed = [
            (r["task"], r["held_out"])
            for r in self.scores
            if r["model"] == "all"
            and r["method"] == "three_quarters"
            and r["calibration"] == "gpu"
            and r["gain"] >= 0.1
            and 0.9 <= r["bias"] <= 1.1
        ]
        self.assertEqual(passed, [("lm-arena-chat", "qwen")])

    def test_controls(self):
        controls = self.ext["controls"]
        strict = [r for r in controls if r["arrivals"] == r["declared"]]
        self.assertEqual((len(controls), len(strict)), (5, 2))
        for side in ("low", "high"):
            self.assertAlmostEqual(self.ext[side], study.envelope(strict, side))
        self.assertLess(self.ext["sensitivity"][0], self.ext["low"])
        self.assertGreater(self.ext["sensitivity"][1], self.ext["high"])

    def test_equal_checkpoint_weights(self):
        rows = [dict(model="a", low=1)] * 3 + [dict(model="b", low=4)]
        self.assertAlmostEqual(study.envelope(rows, "low"), 2)

    def test_sparse_separation(self):
        low, high = self.ext["sensitivity"]
        self.assertEqual(len(self.ext["tests"]), 6)
        for r in self.ext["tests"]:
            if r["method"] == "legacy":
                self.assertLess(high, r["required_low"])
            else:
                self.assertGreater(low, r["required_high"])

    def test_artifacts(self):
        for path, content in study.artifacts().items():
            self.assertEqual(path.read_text(encoding="utf-8"), content, str(path))
