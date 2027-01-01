"""Offline tests: python3 -m unittest test_grid -v"""
import json
import unittest
from unittest import mock

import grid
import token_carbon as tc

ENTSOE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
 <TimeSeries><inBiddingZone_Domain.mRID>10YFR-RTE------C</inBiddingZone_Domain.mRID>
  <MktPSRType><psrType>B14</psrType></MktPSRType>
  <Period><timeInterval><start>2026-11-03T04:00Z</start><end>2026-11-03T05:00Z</end></timeInterval>
   <resolution>PT15M</resolution>
   <Point><position>1</position><quantity>40000</quantity></Point>
   <Point><position>2</position><quantity>40000</quantity></Point></Period></TimeSeries>
 <TimeSeries><inBiddingZone_Domain.mRID>10YFR-RTE------C</inBiddingZone_Domain.mRID>
  <MktPSRType><psrType>B04</psrType></MktPSRType>
  <Period><timeInterval><start>2026-11-03T04:00Z</start><end>2026-11-03T05:00Z</end></timeInterval>
   <resolution>PT15M</resolution>
   <Point><position>1</position><quantity>10000</quantity></Point>
   <Point><position>2</position><quantity>10000</quantity></Point></Period></TimeSeries>
 <TimeSeries><outBiddingZone_Domain.mRID>10YFR-RTE------C</outBiddingZone_Domain.mRID>
  <MktPSRType><psrType>B10</psrType></MktPSRType>
  <Period><timeInterval><start>2026-11-03T04:00Z</start><end>2026-11-03T05:00Z</end></timeInterval>
   <resolution>PT15M</resolution>
   <Point><position>1</position><quantity>99999</quantity></Point></Period></TimeSeries>
</GL_MarketDocument>"""

ENTSOE_A03_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
 <TimeSeries><inBiddingZone_Domain.mRID>10YFR-RTE------C</inBiddingZone_Domain.mRID>
  <curveType>A03</curveType>
  <MktPSRType><psrType>B14</psrType></MktPSRType>
  <Period><timeInterval><start>2026-11-03T04:00Z</start><end>2026-11-03T05:00Z</end></timeInterval>
   <resolution>PT15M</resolution>
   <Point><position>1</position><quantity>40000</quantity></Point></Period></TimeSeries>
 <TimeSeries><inBiddingZone_Domain.mRID>10YFR-RTE------C</inBiddingZone_Domain.mRID>
  <curveType>A01</curveType>
  <MktPSRType><psrType>B04</psrType></MktPSRType>
  <Period><timeInterval><start>2026-11-03T04:00Z</start><end>2026-11-03T05:00Z</end></timeInterval>
   <resolution>PT15M</resolution>
   <Point><position>1</position><quantity>10000</quantity></Point>
   <Point><position>2</position><quantity>10000</quantity></Point></Period></TimeSeries>
</GL_MarketDocument>"""

EIA_JSON = json.dumps({"response": {"data": [
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "NG", "value": 5000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "SUN", "value": 0},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "WAT", "value": 3000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "BAT", "value": -500},
    {"period": "2026-11-03T03", "respondent": "CISO", "fueltype": "NG", "value": 9999},
]}}).encode()

EIA_PARTIAL_LATEST_JSON = json.dumps({"response": {"data": [
    # Newest hour only has 1 fuel reported so far; previous hour has 4.
    {"period": "2026-11-03T05", "respondent": "CISO", "fueltype": "NG", "value": 5000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "NG", "value": 5000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "WAT", "value": 3000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "SUN", "value": 1000},
    {"period": "2026-11-03T04", "respondent": "CISO", "fueltype": "NUC", "value": 1000},
]}}).encode()


def _oe_series(fueltech, pts):
    return {"name": f"power_{fueltech}", "columns": {"fueltech": fueltech},
            "data": [[t, v] for t, v in pts]}


# NEM network time is UTC+10. The 14:10 slot lacks rooftop solar (lands 30-60 min late).
OE_JSON = json.dumps({"version": "4", "success": True, "data": [{"network_code": "NEM", "metric": "power", "unit": "MW",
    "interval": "5m", "results": [
        _oe_series("coal_black", [("2026-11-03T14:05:00+10:00", 6000), ("2026-11-03T14:10:00+10:00", 6000)]),
        _oe_series("gas_ocgt", [("2026-11-03T14:05:00+10:00", 500), ("2026-11-03T14:10:00+10:00", 500)]),
        _oe_series("solar_rooftop", [("2026-11-03T14:05:00+10:00", 2500), ("2026-11-03T14:10:00+10:00", None)]),
        _oe_series("wind", [("2026-11-03T14:05:00+10:00", 1000), ("2026-11-03T14:10:00+10:00", 1000)]),
        _oe_series("pumps", [("2026-11-03T14:05:00+10:00", 800), ("2026-11-03T14:10:00+10:00", 800)]),
        _oe_series("battery_charging", [("2026-11-03T14:05:00+10:00", 300), ("2026-11-03T14:10:00+10:00", 300)]),
    ]}]}).encode()


def fake_secret(service, *envs):
    return None if service == "electricitymaps-api-key" else "x"


class GridTests(unittest.TestCase):
    @mock.patch("grid.secret", fake_secret)
    def test_eia_charging_does_not_cancel_storage_discharge(self):
        rows = [{"period": "2026-11-03T04", "fueltype": fuel, "value": mw}
                for fuel, mw in (("BAT", -30), ("PS", 10), ("SNB", 20), ("WNB", 15))]
        with mock.patch("grid._get", return_value=json.dumps({"response": {"data": rows}}).encode()):
            result = grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z")
        self.assertEqual(result["mix_mwh"], {"storage": 10, "solar": 20, "wind": 15})

    def test_naive_timestamp_is_utc(self):
        self.assertEqual(grid._parse_at("2026-11-03T04:20:00"), grid._parse_at("2026-11-03T04:20:00Z"))

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=ENTSOE_A03_XML.replace(b"PT15M", b"PT60M", 1))
    def test_entsoe_preserves_hourly_generation_in_quarter_hour(self, _):
        result = grid.intensity("FR", "2026-11-03T04:20:00Z")
        self.assertEqual(result["mix_mw"], {"nuclear": 40000, "gas": 10000})

    def setUp(self):
        grid._mem.clear()

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=ENTSOE_XML)
    def test_entsoe(self, _):
        r = grid.intensity("FR", "2026-11-03T04:20:00Z")
        # 40 GW nuclear*12 + 10 GW gas*490 over 50 GW; storage charging ignored
        self.assertAlmostEqual(r["carbonIntensity"], (40000 * 12 + 10000 * 490) / 50000, delta=0.1)
        self.assertEqual(r["source"], "entso-e")
        self.assertEqual(r["datetime"], "2026-11-03T04:15:00+00:00")

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=ENTSOE_A03_XML)
    def test_entsoe_a03_forward_fill(self, _):
        r = grid.intensity("FR", "2026-11-03T04:20:00Z")
        # Nuclear (A03, pos 1 only) carries forward to pos 2 (04:15) alongside 10 GW gas.
        self.assertAlmostEqual(r["carbonIntensity"], (40000 * 12 + 10000 * 490) / 50000, delta=0.1)
        self.assertEqual(r["datetime"], "2026-11-03T04:15:00+00:00")

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=EIA_JSON)
    def test_eia(self, _):
        r = grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z")
        self.assertAlmostEqual(r["carbonIntensity"], (5000 * 490 * 1.074 + 3000 * 24) / 8000, delta=0.1)
        self.assertEqual(r["source"], "eia")

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=EIA_PARTIAL_LATEST_JSON)
    def test_eia_skips_partial_latest_hour(self, _):
        r = grid.intensity("US-CAL-CISO", "2026-11-03T05:30:00Z")
        self.assertEqual(r["datetime"], "2026-11-03T04:00Z")
        expected = (5000 * 490 * 1.074 + 3000 * 24 + 1000 * 45 + 1000 * 12) / 10000
        self.assertAlmostEqual(r["carbonIntensity"], expected, delta=0.1)

    @mock.patch("grid.secret", fake_secret)
    @mock.patch("grid._get", return_value=EIA_JSON)
    def test_direct_basis(self, _):
        r = grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z", basis="direct")
        self.assertAlmostEqual(r["carbonIntensity"], 5000 * 370 * 1.074 / 8000, delta=0.1)

    @mock.patch("grid.secret", fake_secret)
    def test_failed_lookup_not_cached(self):
        with mock.patch("grid._get", side_effect=TimeoutError("transient")):
            self.assertIsNone(grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z"))
        with mock.patch("grid._get", return_value=EIA_JSON):
            r = grid.intensity("US-CAL-CISO", "2026-11-03T04:30:00Z")
            self.assertIsNotNone(r)
            self.assertEqual(r["source"], "eia")

    def test_resolve_cloud_region(self):
        with mock.patch("grid.data_centers", return_value={"gcp-us-central1": {"zoneKey": "US-CENT-SWPP"}}):
            self.assertEqual(grid.resolve_zone("gcp:us-central1"), "US-CENT-SWPP")
            self.assertEqual(grid.resolve_zone("SE-SE3"), "SE-SE3")

    @mock.patch("grid.intensity", return_value=None)
    def test_fallback(self, _):
        gen = {"model": "meta-llama/llama-3.1-70b-instruct", "provider_name": "X", "tokens_prompt": 10,
               "tokens_completion": 400, "generation_time": 5200, "created_at": "2026-11-03T05:00:00Z"}
        fp = tc.footprint(gen, zones=["FR"])
        self.assertTrue(fp.zones[0]["source"].startswith("fallback-ember-"))
        self.assertAlmostEqual(fp.usage_g_mid, tc.FALLBACK_INTENSITY["FR"] * fp.energy_wh / 1000)

    @mock.patch("grid.intensity", return_value=None)
    def test_even_length_true_median(self, _):
        gen = {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "X", "tokens_prompt": 10,
               "tokens_completion": 100, "generation_time": 1000, "created_at": "2026-11-03T05:00:00Z"}
        fp = tc.footprint(gen, zones=["FR", "SG"])
        expected_mid = ((tc.FALLBACK_INTENSITY["FR"] + tc.FALLBACK_INTENSITY["SG"]) / 2) * fp.energy_wh / 1000
        self.assertAlmostEqual(fp.usage_g_mid, expected_mid)
        self.assertLess(fp.usage_g_mid, fp.usage_g_high)
        self.assertGreater(fp.usage_g_mid, fp.usage_g_low)

    @mock.patch("grid.intensity", return_value=None)
    def test_unresolved_cloud_region_does_not_crash(self, _):
        gen = {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "X", "tokens_prompt": 10,
               "tokens_completion": 100, "generation_time": 1000, "created_at": "2026-11-03T05:00:00Z"}
        with mock.patch("grid.data_centers", return_value={}), mock.patch.dict("grid.REGION_FALLBACK", {}, clear=True):
            fp = tc.footprint(gen, zones=["aws:us-east-1", "FR"])
        self.assertAlmostEqual(fp.usage_g_mid, tc.FALLBACK_INTENSITY["FR"] * fp.energy_wh / 1000)
        self.assertTrue(any("aws:us-east-1" in n for n in fp.notes))

    @mock.patch("grid.intensity", return_value=None)
    def test_quantization_and_custom_silicon_notes(self, _):
        gen = {"model": "deepseek/deepseek-chat", "provider_name": "Groq", "tokens_prompt": 100,
               "tokens_completion": 200, "latency": 500, "generation_time": 2000,
               "created_at": "2026-11-03T05:00:00Z"}
        fp_native = tc.footprint(gen, zones=["FR"])
        fp_fp16 = tc.footprint(gen, zones=["FR"], quantization="fp16")
        # DeepSeek V3 natively FP8 uses half the GPUs of FP16 (16 vs 32)
        self.assertLess(fp_native.energy_wh, fp_fp16.energy_wh * 0.6)
        self.assertTrue(any("Groq LPU" in n for n in fp_native.notes))
        self.assertTrue(any("FP8" in n for n in fp_native.notes))

    def test_annual_fallbacks_all_lifecycle(self):
        # All fallback annual intensities must share a single lifecycle basis (no 8-32% direct/lifecycle bias).
        for z, rec in tc.ANNUAL_INTENSITY.items():
            with self.subTest(zone=z):
                self.assertEqual(rec["basis"], "lifecycle")
        self.assertGreaterEqual(tc.FALLBACK_INTENSITY["CA-QC"], 20.0)
        self.assertLess(tc.FALLBACK_INTENSITY["US-NW-BPAT"], 100.0)
        self.assertGreater(tc.FALLBACK_INTENSITY["US-NY-NYIS"], 200.0)

    def test_electricitymaps_passes_basis_and_env_beats_keychain(self):
        grid.secret.cache_clear()
        with mock.patch.dict("os.environ", {"ELECTRICITYMAPS_API_KEY": "env-key"}):
            with mock.patch("subprocess.run") as mock_sub:
                self.assertEqual(grid.secret("electricitymaps-api-key", "ELECTRICITYMAPS_API_KEY"), "env-key")
                mock_sub.assert_not_called()
        grid.secret.cache_clear()
        captured = {}
        def fake_get(url, headers=None, timeout=30):
            captured["url"] = url
            return json.dumps({"carbonIntensity": 120.0, "datetime": "2026-11-03T04:00:00Z", "emissionFactorType": "direct"}).encode()
        with mock.patch("grid.secret", return_value="k"), mock.patch("grid._get", side_effect=fake_get):
            r = grid.intensity("FR", "2026-11-03T04:20:00Z", basis="direct")
        self.assertIn("emissionFactorType=direct", captured["url"])
        self.assertEqual(r["basis"], "direct")
        self.assertEqual(r["accounting"], "consumption")

    def test_openelectricity_nem_mix_and_rooftop_lag(self):
        captured = {}
        def fake_get(url, headers=None, timeout=30):
            captured["url"], captured["headers"] = url, headers
            return OE_JSON
        with mock.patch("grid.secret", side_effect=lambda svc, *e: "oe-key" if svc == "openelectricity-api-key" else None), \
             mock.patch("grid._get", side_effect=fake_get):
            r = grid.intensity("AU-NSW", "2026-11-03T04:12:00Z", basis="lifecycle")
        self.assertIn("/v4/data/network/NEM?", captured["url"])
        self.assertIn("network_region=NSW1", captured["url"])
        self.assertIn("interval=5m", captured["url"])
        self.assertIn("date_end=2026-11-03T14%3A12%3A00", captured["url"])   # network-local (UTC+10), naive
        self.assertEqual(captured["headers"], {"Authorization": "Bearer oe-key"})
        self.assertEqual(r["source"], "openelectricity")
        self.assertEqual(r["accounting"], "production")
        # Newest fully reported slot is 14:05 local (04:05Z), with rooftop solar; pumps/charging skipped.
        self.assertEqual(r["datetime"], "2026-11-03T04:05:00+00:00")
        self.assertEqual(set(r["mix_mw"]), {"coal", "gas", "solar", "wind"})
        expect = (6000 * 820 + 500 * 490 + 2500 * 45 + 1000 * 11) / 10000
        self.assertAlmostEqual(r["carbonIntensity"], round(expect, 1), places=1)

    def test_openelectricity_needs_key_and_mapped_zone(self):
        with mock.patch("grid.secret", return_value=None), mock.patch("grid._get") as g:
            self.assertIsNone(grid._openelectricity("AU-NSW", grid._parse_at("2026-11-03T04:12:00Z"), False, "lifecycle"))
            g.assert_not_called()
        with mock.patch("grid.secret", return_value="k"), mock.patch("grid._get") as g:
            self.assertIsNone(grid._openelectricity("AU-NT", grid._parse_at("2026-11-03T04:12:00Z"), False, "lifecycle"))
            g.assert_not_called()

    def test_australian_annual_fallbacks(self):
        for z in ("AU-NSW", "AU-VIC", "AU-QLD", "AU-SA", "AU-WA", "AU-TAS", "AU-NT"):
            with self.subTest(zone=z):
                rec = tc.ANNUAL_INTENSITY[z]
                self.assertEqual(rec["source"], "dcceew_nga_lc")
                self.assertGreater(rec["intensity"], rec["direct_intensity"])
        self.assertGreater(tc.FALLBACK_INTENSITY["AU-VIC"], tc.FALLBACK_INTENSITY["AU-NSW"])
        self.assertLess(tc.FALLBACK_INTENSITY["AU-TAS"], tc.FALLBACK_INTENSITY["AU-SA"])

    def test_uk_neso_converts_to_lifecycle(self):
        payload = json.dumps({"data": [{"from": "2026-11-03T04:00Z", "intensity": {"actual": 180, "forecast": 185}}]}).encode()
        with mock.patch("grid.secret", return_value=None), mock.patch("grid._get", return_value=payload):
            r_lc = grid.intensity("GB", "2026-11-03T04:10:00Z", basis="lifecycle")
            r_dir = grid.intensity("GB", "2026-11-03T04:10:00Z", basis="direct")
        # 180 g in Britain is about half gas; the mix with lifecycle factors gives about 237.
        self.assertAlmostEqual(r_lc["carbonIntensity"], 180 * 1.22 + 17.5, delta=0.1)
        self.assertEqual(r_dir["carbonIntensity"], 180)
        self.assertIn("lifecycle", r_lc["basis"])
        self.assertIn("direct", r_dir["basis"])

    def test_mixed_basis_note(self):
        gen = {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "X", "tokens_prompt": 10,
               "tokens_completion": 100, "generation_time": 1000, "created_at": "2026-11-03T05:00:00Z"}
        def fake_grid(z, at_iso=None):
            if z == "FR":
                return {"zone": "FR", "carbonIntensity": 41.4, "basis": "lifecycle", "source": "entso-e", "datetime": at_iso}
            return {"zone": z, "carbonIntensity": 180.0, "basis": "direct", "source": "uk-carbon-intensity", "datetime": at_iso}
        with mock.patch("token_carbon.grid_intensity", side_effect=fake_grid):
            fp = tc.footprint(gen, zones=["FR", "GB"])
        self.assertTrue(any("mix lifecycle and direct" in n for n in fp.notes))


if __name__ == "__main__":
    unittest.main()
