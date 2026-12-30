"""Host grades, service identity and physical attribution are separate claims."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import router
import token_carbon as tc

DATA = Path(__file__).resolve().parents[1] / "data"
CLAUDE = "Claude Platform on AWS"
MODEL = "qwen/qwen3-coder-30b-a3b-instruct"
HOSTS = {
    "Relace": (0, 1), "Morph": (0, 2), "Wafer": (1, 1), "Particle AI": (1, 0),
    "InferenceNet": (1, 1), "Sail Research": (1, 0), "Pareto Inference": (0, 1),
    "Pearl Research": (1, 0),
}


def estimate(provider, **kwargs):
    return tc.footprint({"provider_name": provider, "model": MODEL,
                         "native_tokens_prompt": 1500, "native_tokens_completion": 500}, offline=True, **kwargs)


class HostExpansionTests(unittest.TestCase):
    def test_public_evidence_and_chip_boundaries(self):
        disclosure = json.loads((DATA / "disclosure.json").read_text())["providers"]
        facts = json.loads((DATA / "host_facts.json").read_text())["hosts"]
        self.assertEqual(set(facts), {n for n, r in disclosure.items() if r["role"] == "host"})
        for name, (location, hw) in HOSTS.items():
            with self.subTest(name=name):
                row = disclosure[name]
                grades = {k: v["g"] for k, v in row["grades"].items()}
                self.assertEqual(grades, dict(location=location, hardware=hw, pue=0, model_size="na",
                                              per_request_energy=0, accounting=0, water_embodied=0, training="na"))
                self.assertEqual(set(row["reviews"][0]["criteria"]), {k for k, g in grades.items() if g == 0})
                self.assertEqual(facts[name]["facts"]["chips"]["value"], "bought" if hw else "not_found")
                slug = tc.CATALOGUE["services"][name]["slug"]
                self.assertEqual(tc.provider_key(slug), name)
                for model in ("morph-ergo-uncensored", "qwen/qwen3.5-397b-a17b", MODEL):
                    self.assertEqual(tc.resolve_hardware(slug, model, 400, 20),
                                     tc.resolve_hardware(None, model, 400, 20))
        for model in ("morph/prism", "morph/reflex", "typesafe/jev-router"):
            with self.assertRaisesRegex(ValueError, "Unsupported workload"):
                tc.footprint({"model": model, "provider_name": "Morph"}, offline=True)

    def test_services_are_not_extra_companies(self):
        services = tc.CATALOGUE["services"]
        self.assertEqual(services[CLAUDE]["operator_group"], "Anthropic")
        self.assertEqual(tc.provider_key("claude-on-aws"), CLAUDE)
        self.assertEqual(tc.provider_key("amazon-bedrock"), "Amazon Bedrock")
        self.assertEqual(services["Modular"]["operator_group"], services["ModelRun"]["operator_group"])
        self.assertEqual(tc.provider_zones("Modular"), tc.provider_zones("ModelRun"))
        ranked = json.loads((DATA / "disclosure.json").read_text())["providers"]
        self.assertFalse({CLAUDE, "ModelRun", "Modular"} & ranked.keys())
        self.assertEqual(ranked["Anthropic"]["role"], "maker")
        self.assertEqual(ranked["AWS (Bedrock)"]["role"], "host")

    def test_policy_requires_confirmed_direct_execution(self):
        for name in ("Wafer", "Particle AI", "InferenceNet", CLAUDE, "Sail Research", "Pearl Research"):
            scope = "EU" if name == "Pearl Research" else "US"
            with self.subTest(name=name):
                normal = tc.candidate_zones(name)
                self.assertEqual(tc.candidate_zones(name, "route/" + scope.lower(), scope.lower()), normal)
                self.assertEqual(tc.candidate_zones(name, "route/global", scope.lower()), normal)
                pin = tc.verified_direct_zones(name, scope)
                self.assertEqual(pin, tc._expand(["@" + scope]))
                self.assertNotEqual(pin, normal[0])
                self.assertFalse(estimate(name, zones=pin).provenance["grid_missing_zones"])
        with self.assertRaises(ValueError):
            tc.verified_direct_zones("Morph", "US")
        for n in ("Morph", "Pareto Inference", "ModelRun", "Modular", "Relace"):
            self.assertEqual(tc.candidate_zones(n), (tc.DEFAULT_CANDIDATES, "unknown"))
            self.assertGreaterEqual(estimate(n).usage_g_high,
                                    estimate(n, zones=tc._expand(["@US"])).usage_g_high)

    def test_partial_grid_coverage(self):
        self.assertEqual(tc.ANNUAL_INTENSITY["TH"]["intensity"], 545.74)
        particle = tc.candidate_zones("particle-ai")[0]
        self.assertEqual(set(particle), {*tc._expand(["@US"]), "TH"})
        self.assertTrue({"SE-SE2", "SE-SE3", "AU-NSW", "AU-WA"} <= set(tc.candidate_zones("Pearl Research")[0]))
        lookup = tc.grid_intensity

        def missing_th(zone, at=None):
            row = lookup(zone, at)
            return {**row, "carbonIntensity": None} if zone == "TH" else row

        with tc.grid.offline_mode(pinned=True), patch.object(tc, "grid_intensity", missing_th):
            for name in ("Particle AI", "InferenceNet"):
                self.assertTrue(estimate(name).provenance["grid_missing_zones"])
                score = router.score_endpoint({"provider_name": name, "model_id": MODEL, "tag": "example/us"})
                self.assertEqual(score.missing_zones, 1)
                self.assertEqual(score.intensity_high, max(x["intensity"] for x in tc.ANNUAL_INTENSITY.values()))

    def test_workspace_uncertainty_survives_rss(self):
        self.assertIsNone(tc.provider_procurement(CLAUDE))
        self.assertTrue(tc.provider_procurement("Amazon Bedrock"))
        fp = estimate(CLAUDE)
        self.assertEqual(fp.pue_band, (1.08, 1.25, 1.54))
        self.assertEqual(fp.provenance["pue_source"], "scenario_union")
        self.assertEqual(estimate(CLAUDE, pue=1.2).pue_band, (1.2,) * 3)
        for key in ("Amazon Bedrock", "Relace"):
            with patch.dict(tc.PROVIDER_ZONES, {CLAUDE: {**tc.PROVIDER_ZONES[key], "zones": ["@GLOBAL"]}}):
                scenario = estimate(CLAUDE)
            self.assertLessEqual(fp.energy_wh_low, scenario.energy_wh_low)
            self.assertGreaterEqual(fp.energy_wh_high, scenario.energy_wh_high)
            self.assertLessEqual(fp.usage_g_low, scenario.usage_g_low)
            self.assertGreaterEqual(fp.usage_g_high, scenario.usage_g_high)
