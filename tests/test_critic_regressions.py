"""Regression tests for review findings. Run: python3 -m unittest test_critic_regressions -v"""
import os
import unittest
from unittest import mock

import grid
import router
import token_carbon as tc


class RegressionTests(unittest.TestCase):
    def setUp(self):
        grid._mem.clear()
        grid.secret.cache_clear()

    tearDown = setUp

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value={"aws-us-east-1": {"zoneKey": "US-MIDA-PJM"}})
    @mock.patch.dict("grid.REGION_FALLBACK", {}, clear=True)
    def test_partial_data_is_not_pinned(self, *_):
        # Bedrock (untagged) has 3 candidate regions; only one resolves.
        s = router.score_endpoint({"provider_name": "Amazon Bedrock", "tag": "amazon-bedrock", "status": 0})
        self.assertFalse(s.pinned)
        self.assertEqual(s.missing_zones, 2)
        self.assertIn("no data", router.format_table([s]))

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value={})
    def test_active_b_override_respected_for_known_model(self, *_):
        gen = {"model": "openai/gpt-oss-120b", "provider_name": "Azure",
               "native_tokens_completion": 100, "generation_time": 1000}
        a = tc.footprint(gen, zones=["FR"])
        b = tc.footprint(gen, active_b=50, zones=["FR"])
        self.assertGreater(b.energy_wh, a.energy_wh)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value={})
    def test_high_bound_includes_low_batch(self, *_):
        gen = {"model": "openai/gpt-oss-120b", "provider_name": "Azure",
               "native_tokens_completion": 100, "generation_time": 1000}
        fp = tc.footprint(gen, zones=["FR"])   # single zone: range is batching only
        self.assertGreater(fp.usage_g_high, fp.usage_g_low)
        self.assertAlmostEqual(fp.usage_g_high / fp.usage_g_low, fp.energy_wh_high / fp.energy_wh_low, places=6)
        self.assertGreaterEqual(fp.g_per_out_token_high, fp.g_per_out_token_mid)

    def test_readme_env_var_names_accepted(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError), \
             mock.patch.dict(os.environ, {"ENTSOE_API_KEY": "a", "EIA_API_KEY": "b"}, clear=False):
            self.assertEqual(grid.secret("entsoe-api-key", "ENTSOE_API_KEY", "ENTSOE_TOKEN"), "a")
            self.assertEqual(grid.secret("eia-api-key", "EIA_API_KEY", "EIA_KEY"), "b")

    def test_connection_reset_does_not_crash(self):
        with mock.patch("grid.secret", return_value="x"), \
             mock.patch("grid._get", side_effect=ConnectionResetError("reset")):
            self.assertIsNone(grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z"))

    def test_uk_empty_payload(self):
        with mock.patch("grid._get", return_value=b'{"data": []}'):
            self.assertIsNone(grid._uk("GB", grid._parse_at(None), True))


class RenewableClaimCopyTests(unittest.TestCase):
    def test_100_percent_renewable_always_qualified(self):
        import re
        from pathlib import Path
        here = Path(__file__).resolve().parents[1]
        texts = {f.name: f.read_text() for f in (here / "docs").glob("*.html")}
        texts["provider_zones.json"] = (here / "data" / "provider_zones.json").read_text()
        for name, t in texts.items():
            for m in re.finditer(r"100% renewable", t):
                window = t[max(0, m.start() - 160): m.end() + 160].lower()
                self.assertTrue("annual" in window or "certificate" in window,
                                f"{name}: unqualified '100% renewable' near: {window!r}")


if __name__ == "__main__":
    unittest.main()
