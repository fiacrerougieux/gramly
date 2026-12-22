import statistics
import unittest

from scripts import closed_sizing as study
from scripts import architecture_study as baseline


class ClosedSizingTest(unittest.TestCase):
    def test_boundaries(self):
        jumps = list(study.thresholds())
        self.assertEqual(len(jumps), 8)
        for jump in jumps:
            self.assertEqual(jump["after"], 2 * jump["before"])
            self.assertGreater(jump["legacy"], 1.9)
            for name in ("capacity", "E512"):
                self.assertAlmostEqual(jump[name], 1, places=6)

    def test_capacity_keeps_prefill_and_kv(self):
        tc = study.tc
        _, values = study.estimates(400, 80, 8, 64)
        # Six GPU equivalents instead of eight. Constant additive KV at fixed active size.
        _, four = study.estimates(250, 80, 8, 64)
        for i in (0, 1):
            self.assertAlmostEqual(
                values["capacity"][i], (values["legacy"][i] + four["legacy"][i]) / 2
            )
        self.assertEqual(
            values["E256"][1],
            tc.energy(
                400, 80, 500, 7, 8, 500, batch=64, routing=(256, 8, 1.0, 1.0)
            ).server_wh,
        )

    def test_feasible_routes(self):
        self.assertIn("E256", study.estimates(2560, 80, 8, 64)[1])
        self.assertNotIn("E256", study.estimates(2561, 80, 8, 64)[1])
        rows = list(study.scenarios())
        self.assertEqual(len(rows), 360)
        self.assertEqual(sum(r["E256_gpu_wh"] is None for r in rows), 24)

    def test_phase_a_control(self):
        predict = baseline.predictor([], "legacy")
        rows = baseline.eligible(baseline.load(baseline.INPUTS[0])["rows"])
        ratios = [
            predict(r) / r["energy_per_token_joules"] for r in rows if not r["is_dense"]
        ]
        control = study.replay()[0]
        self.assertEqual(control["n"], 125)
        self.assertAlmostEqual(
            control["median"], statistics.median(max(x, 1 / x) for x in ratios)
        )
        self.assertAlmostEqual(control["bias"], statistics.geometric_mean(ratios))

    def test_artifacts(self):
        for path, content in study.artifacts().items():
            self.assertEqual(path.read_text(encoding="utf-8"), content, str(path))
