"""Counterexamples for claims that can survive arithmetic parity and generator checks."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import router
import token_carbon as tc
from scripts import scientific_checks as checks, scorecard, validate_mlperf_power as ml


def endpoint(name, mid):
    return router.EndpointScore(name, name, "bf16", hardware_class="h100", model="m",
                                carbon_g_low=mid * .99, carbon_g_mid=mid, carbon_g_high=mid * 1.01,
                                it_wh_low=mid * .99, it_wh_mid=mid, it_wh_high=mid * 1.01, energy_wh_mid=mid, intensity_low=1000,
                                intensity_mid=1000, intensity_high=1000)


class DecisionTests(unittest.TestCase):
    def test_wider_uncertainty_never_turns_into_certainty_at_zero(self):
        a, b = endpoint("a", 1), endpoint("b", 4)
        values = [router.paired_prob_lower(a, replace(b, carbon_g_low=x)) for x in (2.9, 1, 1e-9, 0)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(values[-1], .5)
        for kw in (dict(carbon_g_low=None), dict(carbon_g_high=None), dict(carbon_g_low=-1),
                   dict(carbon_g_high=2), dict(carbon_g_high=float("nan"))):
            other = replace(b, **kw)
            self.assertTrue(router.confidence_tie_set([a, other])["abstain"])
            self.assertEqual(router.paired_prob_lower(other, a), .5)
        self.assertEqual(router.paired_prob_lower(a, replace(a, tag="b", intensity_low=0)), .5)
        self.assertEqual(router.paired_prob_lower(a, replace(b, carbon_g_mid=None)), .5)

    def test_each_veto_applies_even_when_score_clears(self):
        a, b = endpoint("a", 1), endpoint("b", 4)
        self.assertFalse(router.confidence_tie_set([a, b])["abstain"])
        for change, reason in [
            (dict(intensity_low=100), "placement can erase lead"),
            (dict(hardware_class="non_gpu"), "unsupported load"),
            (dict(power_limit_exceeded=True), "reference power exceeds limit"),
            (dict(missing_zones=1), "missing grid data"),
            (dict(zones=[dict(basis="direct"), dict(basis="lifecycle")]), "mixed grid factor boundaries"),
            (dict(grid_accounting=["production", "consumption"]), "mixed grid accounting"),
            (dict(includes_embodied=True), "different carbon boundaries"),
            (dict(quantization="int4"), "different precision"),
        ]:
            with self.subTest(reason=reason):
                pair = [a, replace(b, **change)]
                result = router.confidence_tie_set(pair)
                self.assertGreater(result["min_prob_lower"], .85)
                self.assertTrue(result["abstain"])
                self.assertIn(reason, result["comparison_limits"]["b"])
                self.assertIn(reason, router.format_table(pair))
                self.assertNotIn("Recommended OpenRouter", router.format_table(pair))

    def test_embodied_totals_survive_shared_electricity_and_placement_checks(self):
        a = replace(endpoint("a", 1), includes_embodied=True)
        b = replace(endpoint("b", 4), includes_embodied=True, it_wh_mid=1, energy_wh_mid=1,
                    embodied_g=3, intensity_low=500)
        self.assertGreater(router.paired_prob_lower(a, b), .85)
        self.assertFalse(router.confidence_tie_set([a, b])["abstain"])
        self.assertTrue(router.confidence_tie_set([replace(a, intensity_high=6000), b])["abstain"])

    def test_frozen_gemma_has_two_independent_reasons_to_withhold(self):
        groups, _ = checks.routing_study.inputs()
        scores = groups["google/gemma-3-12b-it"]
        self.assertTrue(router.confidence_tie_set(scores)["abstain"])
        self.assertIn("placement can erase lead", router._comparison_limits(*scores[:2]))
        self.assertIn("different precision", router._comparison_limits(*scores[:2]))


class PhysicalTests(unittest.TestCase):
    def test_peak_cache_includes_cached_prompt_and_output(self):
        gen = dict(model="meta-llama/llama-3.1-8b-instruct", tokens_prompt=10000,
                   tokens_completion=1500, native_tokens_cached=9900)
        options = dict(offline=True, zones=["FR"], hardware="h100", gpus=1, batch=64)
        for prompt in [10000, 7000]:
            with self.assertRaisesRegex(ValueError, "unshared KV cache"):
                tc.footprint({**gen, "tokens_prompt": prompt, "native_tokens_cached": prompt}, **options)
        with patch.object(tc, "resolve_hardware", return_value=tc._pack_hw({"h100": .5, "h200": .5}, False, "test")):
            with self.assertRaisesRegex(ValueError, "fleet average"):
                tc.footprint(gen, **options)
        ok = tc.footprint(gen, **{**options, "batch": 16})
        self.assertEqual(ok.provenance["hw_gpus"], 1)

    def test_queue_delay_cannot_consume_unused_decode_budget(self):
        gen = dict(model="meta-llama/llama-3.1-8b-instruct", tokens_prompt=500,
                   tokens_completion=500, streamed=True, generation_time=5000)
        fast, slow = [tc.footprint(dict(gen, latency=delay), offline=True, zones=["FR"])
                      for delay in (100, 30000)]
        self.assertEqual(fast.embodied_g, slow.embodied_g)
        self.assertTrue(any("first token capped" in n for n in slow.notes))

    def test_idle_switch_has_the_expected_effect_on_identical_runs(self):
        result = ml.evaluate(ml.load())
        self.assertAlmostEqual(result["with_idle"]["system_mean"],
                               result["headline"]["system_mean"] * tc.IDLE_OVERHEAD_MID)
        self.assertEqual(result["with_idle"]["by_system"].keys(), result["headline"]["by_system"].keys())
        self.assertGreater(checks.idle_stress(10000, 1500)[0], checks.idle_stress(100, 300)[0])


class EvidenceTests(unittest.TestCase):
    def test_api_evidence_requires_a_method_and_source(self):
        api = dict(field="energy (J)", boundary="GPU", method="Token share",
                   fallback="Null", checked="2026-12-31", source="https://example.org/energy")
        grade = dict(g=3, evidence_kind="allocated_gpu_reading")
        scorecard.check_energy_kind("host", dict(grade, api_evidence=api))
        with self.assertRaises(ValueError):
            scorecard.check_energy_kind("host", grade)
        for bad in [None, {}, dict(api, source="file:///tmp/x"), dict(api, checked="2026-02-30"),
                    dict(api, checked="20261231"), dict(api, method=" "), dict(api, extra="x")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scorecard.check_energy_kind("host", dict(grade, api_evidence=bad))
        with self.assertRaises(ValueError):
            scorecard.check_energy_kind("host", dict(g=1, evidence_kind="emissions_only", api_evidence=api))

    def test_reject_missing_or_incompatible_evidence(self):
        for kind, grade in [(None, 1), ("unclassified", 1), ("allocated_gpu_reading", 1),
                            ("modelled_request", 3), ("emissions_only", 2), ("modelled_request", 2),
                            ("product_statistic", 0)]:
            with self.assertRaises(ValueError):
                scorecard.check_energy_kind("example", dict(evidence_kind=kind, g=grade))

    def test_published_ranks_and_unit_sensitivity(self):
        companies = json.loads((checks.ROOT / "data/disclosure_index.json").read_text())["companies"]
        for role in ("maker", "host"):
            rows = [r for r in companies if r["role"] == role]
            self.assertEqual(checks.ranks(rows), {r["name"]: r["rank"] for r in rows})
        makers = [r for r in companies if r["role"] == "maker"]
        self.assertGreater(checks.ranks(makers, electricity_only=True)["Mistral"], checks.ranks(makers)["Mistral"])

    def test_report_reproduces_and_stale_copy_fails(self):
        self.assertEqual(checks.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(checks, "REPORT", Path(tmp) / "report.md"):
            self.assertEqual(checks.main(["--write"]), 0)
            checks.REPORT.write_text("stale")
            with patch("sys.stderr"):
                self.assertEqual(checks.main(["--check"]), 1)
            self.assertEqual(checks.REPORT.read_text(), "stale")
