"""The long-prompt study: arithmetic, and that hiding readings really hides them."""
import unittest
from unittest.mock import patch

import token_carbon as tc
from scripts import validate_prompts as vp


class LongPrompts(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(vp.main(["--check"]), 0)

    def test_split_recovers_known_costs(self):
        def request(i, o):
            return i, o, 0.05 * i + 0.7 * o
        prompt, reply = vp.split(request(580, 500), request(2000, 300))
        self.assertAlmostEqual(prompt, 0.05)
        self.assertAlmostEqual(reply, 0.7)

    def test_leave_one_out_ignores_the_model_being_scored(self):
        held = vp.leave_one_out({"a": 0.5, "b": 0.5, "c": 8.0})
        self.assertAlmostEqual(held["c"], 16.0)
        self.assertAlmostEqual(held["a"], 0.5 / 2.0)

    def test_large_models_are_scored_without_their_readings(self):
        before = tc.INFERENCEX_POWER
        rows = vp.large_models()
        self.assertIs(tc.INFERENCEX_POWER, before)
        self.assertEqual({r["sensor"] for r in rows if r["moe"]}, {True})
        # With the readings visible the estimate follows them, and the ratios sit near 1.
        self.assertLess(max(vp.by_model([r for r in rows if r["moe"]], vp.LOAD).values()), 0.8)

    def test_readings_and_estimate_share_a_load(self):
        """The median over every load once stood in for the reading at 64, which made the formula look too low."""
        table = {m: {**e, "rows": [{**r, "gpu_j_p50": 1e9} for r in e["rows"]]} for m, e in tc.INFERENCEX_POWER.items()}
        want = vp.large_models()
        with patch.object(tc, "INFERENCEX_POWER", table):
            self.assertEqual(vp.large_models(), want)
        self.assertIn("gpu_j_" + vp.LOAD, tc.INFERENCEX_POWER["z-ai/glm-5"]["rows"][0])

    def test_scoring_at_another_load_does_not_leak(self):
        before = dict(tc.SERVING_REGIME_BATCH)
        runs = vp.totals(1.0)
        self.assertEqual(tc.SERVING_REGIME_BATCH, before)
        by = {}
        for (name, _), v in runs.items():
            by.setdefault(name, []).append(vp.average(v))
        pairs = [v for v in by.values() if len(v) == 2]
        self.assertEqual(len(pairs), 2)
        for default, limit in pairs:
            self.assertLess(limit, default)

    def test_trial_correction_does_not_leak(self):
        value = tc.PREFILL_WH_PER_B_ACTIVE_BF16
        now, more = vp.totals(1.0), vp.totals(2.5)
        self.assertEqual(tc.PREFILL_WH_PER_B_ACTIVE_BF16, value)
        for k in now:
            self.assertGreater(vp.average(more[k]), vp.average(now[k]))


if __name__ == "__main__":
    unittest.main()
