"""Offline checks for data/provider_zones.json. Run: python3 -m unittest test_provider_zones -v"""
import json
import unittest
from unittest import mock
from pathlib import Path

import grid
import token_carbon as tc

HERE = Path(__file__).parent
CODES = json.loads((HERE / "zone_codes.json").read_text())
# Zones with data without paid or extra keys: EIA (US), NESO (GB), or a sourced annual fallback value.
KNOWN = {z for z in CODES["eia"] if z.startswith("US-")} | set(tc.FALLBACK_INTENSITY) | {"GB"}
SNAPSHOT = HERE / "data" / "openrouter_snapshot_2026-12-04" / "providers.json"
CONFIDENCE = {"official", "declared", "reported", "inferred", "unknown"}


def all_zone_lists(entry):
    yield entry["zones"]
    yield from entry.get("tags", {}).values()
    yield from entry.get("data_region", {}).values()


class ProviderZones(unittest.TestCase):
    def test_names_match_openrouter(self):
        raw = json.loads(SNAPSHOT.read_text())
        names = {p["name"] for p in raw.get("data", raw)}
        self.assertEqual([n for n in tc.PROVIDER_ZONES if n not in names], [])

    def test_all_declared_providers_are_mapped(self):
        raw = json.loads(SNAPSHOT.read_text())
        declared = [p["name"] for p in raw.get("data", raw) if p.get("datacenters")]
        missing = [n for n in declared if n not in tc.PROVIDER_ZONES]
        self.assertEqual(missing, [])

    def test_entries_well_formed(self):
        for name, e in tc.PROVIDER_ZONES.items():
            with self.subTest(name):
                self.assertIn(e["confidence"], CONFIDENCE)
                self.assertTrue(e["basis"])
                self.assertIsInstance(e["sources"], list)
                self.assertTrue(set(e.get("data_region", {})) <= {"us", "europe", "global"})

    def _check_all_zones_resolve(self):
        for name, e in tc.PROVIDER_ZONES.items():
            for zs in all_zone_lists(e):
                for z in tc._expand(zs):
                    with self.subTest(provider=name, zone=z):
                        self.assertIn(grid.resolve_zone(z), KNOWN)

    def test_every_zone_resolves_without_the_downloaded_map(self):
        # grid.REGION_FALLBACK must cover every cloud region a provider lists, so no zone drops out
        # of a range (or out of this test) when the Electricity Maps map is not cached.
        with mock.patch.object(grid, "data_centers", return_value={}):
            self._check_all_zones_resolve()

    def test_every_zone_resolves_with_the_downloaded_map(self):
        if not grid.data_centers(offline=True):
            self.skipTest("Electricity Maps data centre map not cached (the fallback test covers this case)")
        self._check_all_zones_resolve()


    def test_procurement_blocks_well_formed(self):
        n = 0
        for name, e in tc.PROVIDER_ZONES.items():
            pr = e.get("procurement")
            if not pr:
                continue
            n += 1
            with self.subTest(provider=name):
                self.assertIn(pr["matching"], {"hourly", "annual", "none", "unknown"})
                self.assertTrue(pr["claim"])
                self.assertTrue(pr["source"].startswith("https://"))
                self.assertIsInstance(pr["report_year"], int)
                self.assertIsInstance(pr["instruments"], list)
                if pr.get("via_host"):
                    self.assertIn(pr["via_host"], tc.PROVIDER_ZONES)
                if pr.get("hourly_cfe"):
                    self.assertEqual(pr["hourly_cfe"], "google")
        self.assertGreaterEqual(n, 10)

    def test_google_regions_used_have_cfe(self):
        for name in ("Google",):
            e = tc.PROVIDER_ZONES[name]
            for zs in all_zone_lists(e):
                for z in zs:
                    if z.startswith("gcp:"):
                        self.assertIn(z.split(":", 1)[1], tc.GOOGLE_CFE, z)

    def test_lookup_order_and_multisegment_tags(self):
        self.assertEqual(tc.provider_zones("Amazon Bedrock", "amazon-bedrock/eu-west-1")[0], ["aws:eu-west-1"])
        self.assertEqual(tc.provider_zones("Amazon Bedrock", None, "europe")[0], ["aws:eu-west-1"])
        self.assertEqual(tc.provider_zones("Amazon Bedrock")[0], ["aws:us-east-1", "aws:us-east-2", "aws:us-west-2"])
        self.assertEqual(tc.provider_zones("Azure", "azure/global"),
                         (tc._DB["groups"]["GLOBAL"], "unknown (endpoint tag azure/global)"))
        self.assertEqual(tc.provider_zones("Google", "google-vertex/global/flex"),
                         (tc._DB["groups"]["GLOBAL"], "unknown (endpoint tag google-vertex/global/flex)"))
        self.assertEqual(tc.provider_zones("Google", "google-vertex/global/priority")[0], tc._DB["groups"]["GLOBAL"])
        self.assertEqual(tc.provider_zones("Alibaba", "alibaba/fp8/us-east-1")[0], ["US-MIDA-PJM"])
        self.assertEqual(tc.provider_zones("Mistral", "mistral/nvfp4/eu")[0], ["FR"])
        self.assertEqual(tc.provider_zones("Mistral")[0], tc._DB["groups"]["GLOBAL"])
        self.assertEqual(tc.provider_zones("Fireworks")[0], tc._DB["groups"]["GLOBAL"])
        self.assertEqual(tc.provider_zones("Fireworks", "fireworks/us")[0],
                         ["US-MIDW-MISO", "US-MIDA-PJM", "US-CAL-CISO", "US-NW-BPAT", "US-SE-SOCO", "US-SW-AZPS"])
        self.assertEqual(tc.provider_zones("Nebius")[1], "official")
        self.assertEqual(tc.provider_zones("CoreWeave")[1], "official")
        self.assertEqual(tc.provider_zones("Amazon Nova")[1], "official")
        self.assertEqual(tc.provider_pue("Amazon Nova"), 1.14)
        self.assertEqual(tc.provider_pue("Nebius"), 1.25)
        self.assertEqual(tc.provider_pue_band("Baidu")[1], "class:chinese_hyperscale")
        self.assertEqual(tc.provider_pue("Azure"), 1.17)
        self.assertEqual(tc.provider_zones("Together", "together/us")[0], tc._DB["groups"]["US"])
        self.assertEqual(tc.provider_zones("DeepSeek"), (["CN"], "official"))
        self.assertIsNone(tc.provider_zones("No Such Provider"))

    def test_pinned_tag_extraction(self):
        self.assertEqual(tc._pinned_tag({"only": ["amazon-bedrock/eu-west-1"]}), "amazon-bedrock/eu-west-1")
        self.assertEqual(tc._pinned_tag({"order": ["azure/swedencentral"], "allow_fallbacks": False}),
                         "azure/swedencentral")
        self.assertIsNone(tc._pinned_tag({"order": ["azure/swedencentral"]}))
        self.assertIsNone(tc._pinned_tag({"only": ["amazon-bedrock/eu-west-1", "azure/swedencentral"]}))


class ServedModelsTests(unittest.TestCase):
    """Dated served-model catalogues for direct cloud presets (Bedrock, Vertex, Azure)."""

    def test_catalogues_are_recent(self):
        """Clouds retire and add models monthly; a catalogue older than 180 days needs re-checking."""
        import datetime
        today = datetime.date.today()
        for name, e in tc.PROVIDER_ZONES.items():
            sv = e.get("serves")
            if sv:
                with self.subTest(provider=name):
                    age = (today - datetime.date.fromisoformat(sv["as_of"])).days
                    self.assertLessEqual(age, 180, f"{name} served-models list is {age} days old; re-check and update as_of")

    def test_catalogues_are_well_formed(self):
        for name, e in tc.PROVIDER_ZONES.items():
            sv = e.get("serves")
            if not sv:
                continue
            with self.subTest(provider=name):
                self.assertRegex(sv["as_of"], r"^\d{4}-\d{2}-\d{2}$")
                self.assertTrue(sv["sources"])
                for tag, cat in sv.items():
                    if tag in ("as_of", "sources"):
                        continue
                    self.assertIn(tag, e["tags"], f"{name}: serves tag {tag!r} has no zone mapping")
                    for slug in cat["models"] + list(cat.get("notes", {})):
                        self.assertIn(slug, tc.MODELS, f"{name}/{tag}: unknown model {slug!r}")

    def test_stockholm_preset(self):
        self.assertEqual(tc.provider_zones("Amazon Bedrock", "amazon-bedrock/eu-north-1")[0], ["aws:eu-north-1"])
        self.assertEqual(tc.provider_pue_band("Amazon Bedrock", zones=["aws:eu-north-1"])[0], (1.07, 1.09, 1.12))
        self.assertTrue(tc.provider_serves("Amazon Bedrock", "amazon-bedrock/eu-north-1", "z-ai/glm-5")[0])
        self.assertFalse(tc.provider_serves("Amazon Bedrock", "amazon-bedrock/eu-north-1",
                                            "meta-llama/llama-3.3-70b-instruct")[0])

    def test_azure_open_models_are_global_only(self):
        self.assertEqual(tc.provider_serves("Azure", "azure/swedencentral", "moonshotai/kimi-k2.5")[0], False)
        ok, note, as_of = tc.provider_serves("Azure", "azure/global", "deepseek/deepseek-r1")
        self.assertTrue(ok)
        self.assertIn("V3.2", note)
        self.assertEqual(as_of, "2026-12-10")

    def test_unchecked_presets_are_not_gated(self):
        self.assertEqual(tc.provider_serves("Mistral", "mistral/eu", "qwen/qwen3-32b"), (None, None, None))
        self.assertEqual(tc.provider_serves("Amazon Bedrock", "amazon-bedrock/us-east-1", "qwen/qwen3-32b")[0], None)

    def test_footprint_notes_unserved_pairing(self):
        from unittest import mock
        gen = {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "Amazon Bedrock",
               "tokens_prompt": 1000, "tokens_completion": 200, "generation_time": 5000}
        with mock.patch("grid.intensity", return_value=None), \
             mock.patch("grid.data_centers", return_value={"aws-eu-north-1": {"zoneKey": "SE-SE3"}}):
            fp = tc.footprint(gen, endpoint_tag="amazon-bedrock/eu-north-1")
        self.assertTrue(any("does not offer" in n for n in fp.notes), fp.notes)

    def test_zone_dates_are_well_formed(self):
        import re
        for name, e in tc.PROVIDER_ZONES.items():
            listed = {z for zl in all_zone_lists(e) for z in zl}
            for z, d in e.get("zone_dates", {}).items():
                self.assertIn(z, listed, f"{name}: dated zone {z} is not a candidate")
                self.assertRegex(d["start_date"], r"^\d{4}-\d{2}-\d{2}$", f"{name} {z}")
                if d.get("end_date"):
                    self.assertLess(d["start_date"], d["end_date"], f"{name} {z}")
                self.assertTrue(d.get("basis"), f"{name} {z}: no basis")

    def test_anthropic_zones_follow_call_date(self):
        zones = lambda at: tc.provider_zones("Anthropic", at_iso=at)[0]
        self.assertNotIn("US-TEN-TVA", zones("2026-05-05T23:00:00+00:00"))      # before the Colossus rental
        self.assertIn("US-TEN-TVA", zones("2026-05-06T00:00:00+00:00"))
        self.assertNotIn("US-NY-NYIS", zones("2026-06-30T12:00:00+00:00"))
        self.assertIn("US-MIDW-MISO", zones("2026-01-01T00:00:00+00:00"))
        self.assertEqual(len(zones(None)), len(tc.PROVIDER_ZONES["Anthropic"]["zones"]))   # no date: every zone
        # Nothing in service yet: the location is unknown, not every later site.
        self.assertIsNone(tc.provider_zones("Anthropic", at_iso="2020-01-01T00:00:00+00:00"))
        f = tc.footprint({"model": "openai/gpt-oss-120b", "provider_name": "Anthropic",
                          "created_at": "2020-01-01T00:00:00+00:00", "native_tokens_prompt": 100,
                          "native_tokens_completion": 100}, offline=True)
        self.assertIn("unknown", f.location_confidence)
        # Colossus gas share follows xAI's dated phases
        spec = tc.provider_btm_spec("Anthropic")
        self.assertEqual(tc._dated_btm_f_range(spec, "US-TEN-TVA", "2026-07-01T00:00:00Z"), (0.40, 0.85))
        self.assertEqual(tc._dated_btm_f_range(spec, "US-TEN-TVA", "2026-12-01T00:00:00Z"), (0.10, 0.60))


if __name__ == "__main__":
    unittest.main()
