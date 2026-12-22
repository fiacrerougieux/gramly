import unittest

from scripts import batch_study as study


class BatchStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = study.study()
        cls.rows = study.arch.eligible(study.arch.load(study.arch.INPUTS[0])["rows"])

    def test_report_and_controls(self):
        self.assertEqual(
            study.markdown(self.results), study.REPORT.read_text(encoding="utf-8")
        )
        dense = self.results["dense"]["fixed"]
        self.assertEqual(dense["delta"], 0)
        self.assertEqual(dense["precision"]["n"], 0)
        self.assertEqual(dense["hardware"]["n"], 30)
        pooled = self.results["pooled"]["fixed"]
        self.assertEqual(pooled["hardware"]["n"], 41)
        self.assertEqual(pooled["precision"]["n"], 8)
        self.assertAlmostEqual(pooled["median_factor"], 1.1696458566)
        self.assertEqual(
            sum(v["fixed"]["n"] for v in self.results["transfer"].values()), 299
        )

    def test_held_out_features_exclude_telemetry_and_identity(self):
        row = self.rows[0]
        altered = dict(
            row,
            energy_per_token_joules=999,
            avg_batch_size=1,
            median_itl_ms=999,
            model_id="other/model",
            avg_power_watts=999,
        )
        train = [
            r for r in self.rows if study.arch.publisher(r) != study.arch.publisher(row)
        ]
        for timing in (True, False):
            model = study.fit(train, "both", timing=timing)
            self.assertEqual(model(row), model(altered))

    def test_precision_slope_without_fp8_training(self):
        dense = [r for r in self.rows if r["is_dense"]]
        train = [r for r in dense if study.arch.publisher(r) != "meta-llama"]
        row = next(r for r in dense if r["precision"] == "fp8")
        self.assertEqual(
            study.fit(train, "precision", True)(row),
            study.fit(train, "offset", True)(row),
        )

    def test_allocation_conserves_energy(self):
        for bits in (8, 16):
            for prompt, output, cached in (
                (0, 400, 100),
                (1000, 0, 0),
                (50, 400, 0),
                (1000, 400, 500),
            ):
                a = study.attribute(70, bits, 64, prompt, output, cached)
                self.assertAlmostEqual(a["prefill"] + a["decode"], a["total"])
                self.assertGreaterEqual(a["decode"], 0)
                self.assertGreaterEqual(a["original"], a["cache"])
                shift = (
                    min(prompt, 0.75 * output)
                    * 70
                    * study.tc.PREFILL_WH_PER_B_ACTIVE_BF16
                    * bits
                    / 16
                )
                self.assertAlmostEqual(a["prefill"] - a["original"], shift)

    def test_shared_inventory(self):
        self.assertAlmostEqual(study.embodied_g(10, 4, 2, 100), 50)
        with self.assertRaises(ValueError):
            study.embodied_g(10, 0, 1)
