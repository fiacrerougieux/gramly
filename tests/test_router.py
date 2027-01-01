"""Offline tests for router.py. Run: python3 -m unittest test_router -v"""
import unittest
from unittest import mock

import router
import token_carbon as tc

FAKE_DCS = {
    "azure-swedencentral": {"zoneKey": "SE-SE3"},
    "aws-eu-west-1": {"zoneKey": "IE"},
    "aws-us-east-1": {"zoneKey": "US-MIDA-PJM"},
    "gcp-europe-west1": {"zoneKey": "BE"},
}

SAMPLE_ENDPOINTS = [
    {"provider_name": "Azure", "tag": "azure/swedencentral", "quantization": "bf16", "status": 0},
    {"provider_name": "Amazon Bedrock", "tag": "amazon-bedrock/eu-west-1", "quantization": "bf16", "status": 0},
    {"provider_name": "Google", "tag": "google-vertex/europe", "quantization": "bf16", "status": 0},
    {"provider_name": "Google", "tag": "google-vertex/global/flex", "quantization": "bf16", "status": 0},
    {"provider_name": "DeepSeek", "tag": "deepseek/fp8", "quantization": "fp8", "status": 0},
    {"provider_name": "Amazon Bedrock", "tag": "amazon-bedrock/us-east-1", "quantization": "bf16", "status": -1},
]


class RouterTests(unittest.TestCase):
    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_conservative_ranking_prefers_pinned_clean_regions(self, *_):
        ranked = router.rank_endpoints(SAMPLE_ENDPOINTS, strategy="high")
        tags = [s.tag for s in ranked]
        # Offline endpoint (status=-1) excluded.
        self.assertNotIn("amazon-bedrock/us-east-1", tags)
        # SE-SE3 (~35) < BE (~150) < IE (~257) < global (~497 max) < CN (~525).
        self.assertEqual(tags[:3], ["azure/swedencentral", "google-vertex/europe", "amazon-bedrock/eu-west-1"])
        self.assertTrue(ranked[0].pinned)
        self.assertEqual(ranked[0].provider_preference(), {"only": ["azure/swedencentral"], "allow_fallbacks": False})

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_pinned_only_and_confidence_filters(self, *_):
        pinned = router.rank_endpoints(SAMPLE_ENDPOINTS, pinned_only=True)
        self.assertTrue(all(s.pinned for s in pinned))
        self.assertNotIn("google-vertex/global/flex", [s.tag for s in pinned])

        official = router.rank_endpoints(SAMPLE_ENDPOINTS, min_confidence="official")
        self.assertTrue(all(s.confidence_base == "official" for s in official))

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_format_table(self, *_):
        ranked = router.rank_endpoints(SAMPLE_ENDPOINTS)
        out = router.format_table(ranked)
        self.assertIn("azure/swedencentral", out)
        self.assertIn("PUE", out)
        # Without a model there is no energy estimate, so a cleaner grid alone is not a pick.
        self.assertIn("energy unknown, so only the grids were compared", out)
        self.assertNotIn("Recommended OpenRouter provider filter", out)
        ranked[0].grid_accounting = ["production"]
        ranked[1].grid_accounting = ["consumption"]
        self.assertIn("mix production and consumption", router.format_table(ranked))

    @mock.patch("grid.intensity", return_value=None)
    def test_btm_flag_and_pue_on_endpoint(self, *_):
        eps = [
            {"provider_name": "xAI", "tag": "xai/us", "quantization": "fp8", "status": 0},
            {"provider_name": "Google", "tag": "google-vertex/europe", "quantization": "bf16", "status": 0},
        ]
        with mock.patch("grid.data_centers", return_value=FAKE_DCS):
            ranked = router.rank_endpoints(eps)
        by_tag = {s.tag: s for s in ranked}
        self.assertEqual(by_tag["google-vertex/europe"].pue, 1.09)
        self.assertEqual(by_tag["google-vertex/europe"].pue_high, 1.11)
        self.assertEqual(by_tag["google-vertex/europe"].pue_source, "published_region")
        self.assertEqual(by_tag["xai/us"].pue, 1.18)
        self.assertEqual(by_tag["xai/us"].pue_high, 1.30)
        self.assertEqual(by_tag["xai/us"].pue_source, "class:ai_factory")
        self.assertTrue(by_tag["xai/us"].btm_power)
        self.assertTrue(by_tag["xai/us"].btm_blended)
        # BTM gas blend lifts xAI upper intensity above raw TVA/MISO grid (~423) to 600 direct.
        self.assertGreater(by_tag["xai/us"].intensity_high, 500.0)
        table = router.format_table(ranked)
        self.assertIn("[BTM!]", table)
        self.assertIn("1.10–1.30", table)
        self.assertIn("Provenance:", table)

    @mock.patch("grid.intensity", return_value=None)
    def test_published_pue_beats_unpublished_pue_band_on_same_zone(self, *_):
        # Same single grid zone (IE = 256): AWS published PUE 1.15 must beat an unpublished provider (high PUE 1.56).
        eps = [
            {"provider_name": "Amazon Bedrock", "tag": "amazon-bedrock/eu-west-1", "status": 0},
            {"provider_name": "DeepSeek", "tag": "deepseek", "status": 0},
        ]
        with mock.patch("grid.data_centers", return_value=FAKE_DCS), \
             mock.patch("token_carbon.provider_zones", return_value=(["IE"], "official")):
            ranked = router.rank_endpoints(eps, strategy="high")
        self.assertEqual(ranked[0].tag, "amazon-bedrock/eu-west-1")

    @mock.patch("grid.intensity", return_value=None)
    def test_full_task_carbon_can_override_cleaner_grid_and_compare_baselines(self, *_):
        # Endpoint A (cleaner grid IE=257, older/heavier H100 BF16) vs Endpoint B (dirtier grid US-CAL-CISO=272? Use GB=185 vs IE=257 or DE=385 vs IE=257)
        # Together runs GB200 on DeepSeek-R1 (~2.5x more efficient than DeepSeek H800). Give Together IE (257) and DeepSeek BE (150):
        # Grid-only prefers BE (150 * 1.26 = 189) < IE (257 * 1.40 = 360), whereas full task carbon prefers GB200 on IE!
        eps = [
            {
                "provider_name": "DeepSeek", "tag": "deepseek/fp8", "model_id": "deepseek/deepseek-r1",
                "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.0000005", "completion": "0.000002"},
                "throughput_last_30m": {"p50": 45.0}, "latency_last_30m": {"p50": 800.0},
            },
            {
                "provider_name": "Together", "tag": "together/fp8", "model_id": "deepseek/deepseek-r1",
                "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.0000010", "completion": "0.000003"},
                "throughput_last_30m": {"p50": 95.0}, "latency_last_30m": {"p50": 420.0},
            },
        ]
        zone_map = {
            "DeepSeek": (["BE"], "official"),     # ~150 gCO2e/kWh (cleaner grid)
            "Together": (["IE"], "official"),     # ~257 gCO2e/kWh (dirtier grid, GB200 hardware)
        }
        with mock.patch("token_carbon.provider_zones", side_effect=lambda p, *_: zone_map[p]):
            by_grid = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="grid")
            by_carbon = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="carbon")
            by_price = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="price")
            by_tps = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="throughput")
            by_lat = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="latency")
            by_emb = router.rank_endpoints(eps, model="deepseek/deepseek-r1", strategy="mid", rank_by="carbon", include_embodied=True)

        self.assertEqual(by_grid[0].tag, "deepseek/fp8")
        self.assertEqual(by_carbon[0].tag, "together/fp8")
        self.assertEqual(by_price[0].tag, "deepseek/fp8")
        self.assertEqual(by_tps[0].tag, "together/fp8")
        self.assertEqual(by_lat[0].tag, "together/fp8")
        self.assertGreater(by_emb[0].carbon_g_mid, by_carbon[0].carbon_g_mid)

        cmp = router.compare_policies(by_carbon, strategy="mid")
        self.assertTrue(cmp["grid_only"]["disagrees_with_carbon"])
        self.assertGreater(cmp["grid_only"]["attributed_carbon_mid_diff_pct"], 0.0)
        self.assertTrue(cmp["cheapest"]["disagrees_with_carbon"])
        self.assertGreater(cmp["cheapest"]["cost_delta_pct"], 0.0)
        self.assertEqual(cmp["fastest"]["tag"], "together/fp8")
        self.assertEqual(cmp["lowest_latency"]["tag"], "together/fp8")
        table = router.format_table(by_carbon, strategy="mid")
        self.assertIn("mgCO2e", table)
        self.assertIn("Baselines", table)
        self.assertNotIn("CO2e saved", table)

    @mock.patch("grid.intensity", return_value=None)
    def test_abstention_flags_overlapping_endpoints_and_passes_pinned_gap(self, *_):
        # Overlapping unpinned endpoints of the same model must trigger abstention.
        eps_overlap = [
            {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8", "status": 0},
            {"provider_name": "Together", "tag": "together/fp8", "quantization": "fp8", "status": 0},
        ]
        ranked_ov = router.rank_endpoints(eps_overlap, model="qwen/qwen3-32b", strategy="high", rank_by="carbon")
        tie_ov = router.confidence_tie_set(ranked_ov)
        self.assertTrue(tie_ov["abstain"])
        self.assertEqual(len(tie_ov["tie_tags"]), 2)
        table_ov = router.format_table(ranked_ov)
        self.assertIn("Abstention: no confident carbon winner", table_ov)
        self.assertIn(f"loses its lead if its server uses more than {tie_ov['load_check']['flip_ratio']:.2f}x", table_ov)

        # Two pinned single-zone endpoints on identical hardware with a large grid gap (SE-SE3 vs IE) should not abstain.
        with mock.patch("grid.data_centers", return_value=FAKE_DCS):
            grid_only = router.rank_endpoints(SAMPLE_ENDPOINTS[:2], strategy="high")
            ranked_clear = router.rank_endpoints(SAMPLE_ENDPOINTS[:2], model="qwen/qwen3-32b", strategy="high", rank_by="carbon")
        for score in ranked_clear:
            score.hardware_class = "h100"  # their usual mix has chips without load readings, which also stops a pick
        self.assertTrue(router.confidence_tie_set(grid_only)["abstain"])
        self.assertIn("Recommended OpenRouter provider filter", router.format_table(ranked_clear))
        tie_clear = router.confidence_tie_set(ranked_clear)
        self.assertFalse(tie_clear["abstain"])
        self.assertEqual(tie_clear["tie_tags"], ["azure/swedencentral"])

    def test_no_pick_when_moderate_load_could_reverse_it(self):
        def endpoint(tag, mg, **kw):
            return router.EndpointScore(tag, tag, "fp8", carbon_g_low=mg * 0.99, carbon_g_mid=mg, carbon_g_high=mg * 1.01, it_wh_mid=mg,
                                        serving_regime="single_node", **{"hardware_class": "h200", **kw})

        best = endpoint("best", 1.0)
        tie = router.confidence_tie_set([best, endpoint("near", 1.7), endpoint("far", 4.0)])
        self.assertGreaterEqual(tie["min_prob_lower"], 0.85)   # the score alone would recommend it
        self.assertTrue(tie["abstain"])
        self.assertEqual((tie["tie_tags"], tie["load_ties"]), (["best", "near"], ["near"]))
        table = router.format_table([best, endpoint("near", 1.7)])
        self.assertIn("Moderate server load could reverse 1 more.", table)
        self.assertNotIn("Recommended OpenRouter provider filter", table)
        self.assertIn("Conservative upper-bound pick only", table)
        # Sorted by price, the cheapest comes first. It must not be presented as the carbon pick.
        by_price = router.format_table([endpoint("cheap", 1.005), endpoint("best", 1.0)])
        self.assertIn("First-listed endpoint under this sort, not a carbon pick", by_price)
        self.assertNotIn("upper-bound pick", by_price)
        self.assertFalse(router.confidence_tie_set([best, endpoint("far", 4.0)])["abstain"])
        # The same checks apply when another endpoint leads.
        for other, beaten in ((endpoint("low", 0.3), ["low"]), (endpoint("low", 0.6), []), (endpoint("low", 0.3, hardware_class="non_gpu"), [])):
            tie = router.confidence_tie_set([best, other])
            self.assertEqual((tie["defeated_by"], tie["abstain"]), (beaten, True))
        self.assertIn("First-listed endpoint is not the carbon winner", router.format_table([best, endpoint("low", 0.3)]))
        # Missing load evidence must not relax the decision.
        unsupported = router.confidence_tie_set([best, endpoint("chip", 2.0, hardware_class="non_gpu")])
        self.assertTrue(unsupported["abstain"])
        self.assertEqual(unsupported["comparison_limits"], {"chip": ["unsupported load"]})

    def test_load_check_says_when_load_could_reverse_a_pick(self):
        self.assertIsNone(tc.load_check(0.0, 1.0))
        close, clear, huge = tc.load_check(1.0, 1.5), tc.load_check(1.0, 4.0), tc.load_check(1.0, 500.0)
        self.assertEqual(close["flip_ratio"], 1.5)
        self.assertEqual([c["holds_at_moderate_load"] for c in (close, clear, huge)], [False, True, True])
        self.assertEqual([c["holds_quiet_against_busy"] for c in (close, clear, huge)], [False, False, True])

    @mock.patch("grid.intensity", return_value=None)
    def test_exact_carbon_tie_breaks_by_cheaper_price(self, *_):
        eps = [
            {
                "provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.0000005", "completion": "0.0000010"},
            },
            {
                "provider_name": "DeepInfra", "tag": "deepinfra/fp8/flex", "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.0000004", "completion": "0.0000008"},
            },
        ]
        ranked = router.rank_endpoints(eps, model="qwen/qwen3-32b", strategy="high", rank_by="carbon")
        self.assertEqual(ranked[0].tag, "deepinfra/fp8/flex")

    @mock.patch("grid.intensity", return_value=None)
    def test_non_gpu_tier5_moe_does_not_undercut_measured_b200_fp4(self, *_):
        # Regression: SambaNova (Tier-5 non-GPU proxy) on gpt-oss-120b must anchor to the calibrated
        # routing-aware H100 MoE baseline, not legacy EcoLogits, so B200 FP4 on Nebius stays lower-carbon.
        eps = [
            {"provider_name": "SambaNova", "tag": "sambanova", "quantization": "fp4", "status": 0},
            {"provider_name": "Nebius", "tag": "nebius/fp4", "quantization": "fp4", "status": 0},
        ]
        ranked = router.rank_endpoints(eps, model="openai/gpt-oss-120b", strategy="high", rank_by="carbon")
        self.assertEqual(ranked[0].tag, "nebius/fp4")
        by_tag = {s.tag: s for s in ranked}
        self.assertEqual(by_tag["sambanova"].energy_tier, 5)
        self.assertGreater(by_tag["sambanova"].it_wh_mid, by_tag["nebius/fp4"].it_wh_mid)

    def test_disclosure_study_monotonicity(self):
        from scripts import disclosure_study as ds
        res = ds.run_study(seed=7, n_pairs=120)
        by_lv = {r["level"]: r for r in res["ladder_same_ix"]}
        self.assertGreater(by_lv["L5_telemetry"]["acc_mid_pct"], by_lv["L4_infra"]["acc_mid_pct"])
        self.assertGreater(by_lv["L4_infra"]["acc_mid_pct"], by_lv["L0a_opaque"]["acc_mid_pct"])
        self.assertLess(by_lv["L4_infra"]["mean_regret_pct"], by_lv["L0a_opaque"]["mean_regret_pct"])
        self.assertGreater(res["asymmetric_same_ix"]["high_false_disclosure_reward_pct"], 0.0)

    def test_swebench_pareto_study_offline(self):
        from scripts import pareto_study as ps
        self.assertTrue(ps.DATA_PATH.exists(), "Cached SWE-bench Pareto dataset missing")
        dataset = ps.load_dataset()
        # Use a deterministic 100-instance slice + 200 bootstrap resamples so unit tests stay fast (<2s)
        ids_100 = dataset["sample_ids"][::max(1, len(dataset["sample_ids"]) // 100)][:100]
        sub = {
            "_meta": {**dataset["_meta"], "n_sample": len(ids_100)},
            "sample_ids": ids_100,
            "models": {
                k: {**v, "instances": {iid: v["instances"][iid] for iid in ids_100}}
                for k, v in dataset["models"].items()
            },
        }
        res = ps.analyze(sub, n_boot=200)
        self.assertEqual(len(res["open_models"]), 10)
        self.assertEqual(len(res["models"]), 15)
        self.assertGreaterEqual(len(dataset["sample_ids"]), 400)
        by_key = {r["key"]: r for r in res["open_models"]}
        # Bootstrap CIs and McNemar p-values are populated
        self.assertIn("res_ci_lo", by_key["minimax-m2.5"])
        self.assertIn("pf_prob_pct", by_key["minimax-m2.5"])
        self.assertIn("mcnemar_vs_ref_p", by_key["glm-5"])
        # Cheapest model (DeepSeek V3.2 Reasoner) is strictly higher carbon than MiniMax M2.5
        self.assertLess(by_key["deepseek-v3.2-reasoner"]["cost_per_solved_usd"], by_key["minimax-m2.5"]["cost_per_solved_usd"])
        self.assertGreater(by_key["deepseek-v3.2-reasoner"]["std_pjm_g_per_solved"], by_key["minimax-m2.5"]["std_pjm_g_per_solved"] * 5.0)
        # Pareto dominance holds strictly for every reported frontier model
        pf = set(res["pareto"]["std_pjm_per_solved"])
        self.assertIn("minimax-m2.5", pf)
        for k in pf:
            rk = by_key[k]
            for other in res["open_models"]:
                if other["key"] == k:
                    continue
                self.assertFalse(
                    other["std_pjm_g_per_solved"] <= rk["std_pjm_g_per_solved"]
                    and other["resolved_sample_pct"] >= rk["resolved_sample_pct"]
                    and (
                        other["std_pjm_g_per_solved"] < rk["std_pjm_g_per_solved"]
                        or other["resolved_sample_pct"] > rk["resolved_sample_pct"]
                    )
                )
        # Oracle cascade MiniMax M2.5 -> GLM 5 has noisy-verifier fields and beats GLM 5 under oracle gate
        mm_glm = next(c for c in res["cascades"] if c["stage1"] == "minimax-m2.5" and c["stage2"] == "glm-5")
        self.assertGreater(mm_glm["resolved_pct"], by_key["glm-5"]["resolved_sample_pct"])
        self.assertLess(mm_glm["g_per_solved"], by_key["glm-5"]["std_pjm_g_per_solved"])
        self.assertLess(mm_glm["noisy_resolved_pct"], mm_glm["resolved_pct"])

    @mock.patch("grid.intensity", return_value=None)
    def test_same_hardware_retains_unshared_serving_load_uncertainty(self, *_):
        # Two pinned endpoints on identical HW (h200 fp8) with a modest ~1.4x grid gap (BE vs IE? Use CISO ~255 vs MIDA-PJM ~355)
        eps_modest = [
            {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8", "status": 0},
            {"provider_name": "Together", "tag": "together/fp8", "quantization": "fp8", "status": 0},
        ]
        # Pin both to single zones with ~1.4x intensity ratio and identical H200 hardware
        zone_modest = {"DeepInfra": (["US-CAL-CISO"], "official"), "Together": (["US-MIDA-PJM"], "official")}
        with mock.patch("token_carbon.provider_zones", side_effect=lambda p, *_: zone_modest[p]), \
             mock.patch("token_carbon.resolve_hardware", return_value={
                 "hardware_class": "h200", "weights": {"h200": 1.0}, "mult_band": (0.8, 0.9, 1.0),
                 "hardware_source": "test", "is_non_gpu": False,
             }):
            ranked_m = router.rank_endpoints(eps_modest, model="qwen/qwen3-32b", strategy="mid", rank_by="carbon")
            tie_m = router.confidence_tie_set(ranked_m)
            # Modest grid gap on same hardware must abstain because provider serving load is unobserved.
            self.assertTrue(tie_m["abstain"])
            self.assertLess(tie_m["min_prob_lower"], 0.85)

            # Matching throughput telemetry narrows unshared load sigma vs diverging throughput telemetry.
            eps_matched = [
                {**eps_modest[0], "throughput_last_30m": {"p50": 80.0}},
                {**eps_modest[1], "throughput_last_30m": {"p50": 85.0}},
            ]
            eps_div = [
                {**eps_modest[0], "throughput_last_30m": {"p50": 30.0}},
                {**eps_modest[1], "throughput_last_30m": {"p50": 120.0}},
            ]
            r_match = router.rank_endpoints(eps_matched, model="qwen/qwen3-32b", strategy="mid", rank_by="carbon")
            r_div = router.rank_endpoints(eps_div, model="qwen/qwen3-32b", strategy="mid", rank_by="carbon")
            self.assertGreater(router.paired_prob_lower(r_match[0], r_match[1]),
                               router.paired_prob_lower(r_div[0], r_div[1]))

        # Large ~7x grid gap (SE-SE3 vs IE) on same hardware still yields a confident winner.
        zone_wide = {"DeepInfra": (["SE-SE3"], "official"), "Together": (["IE"], "official")}
        with mock.patch("token_carbon.provider_zones", side_effect=lambda p, *_: zone_wide[p]), \
             mock.patch("token_carbon.resolve_hardware", return_value={
                 "hardware_class": "h200", "weights": {"h200": 1.0}, "mult_band": (0.8, 0.9, 1.0),
                 "hardware_source": "test", "is_non_gpu": False,
             }):
            ranked_w = router.rank_endpoints(eps_modest, model="qwen/qwen3-32b", strategy="mid", rank_by="carbon")
            tie_w = router.confidence_tie_set(ranked_w)
            self.assertFalse(tie_w["abstain"])
            self.assertGreaterEqual(tie_w["min_prob_lower"], 0.85)

    @mock.patch("grid.intensity", return_value=None)
    def test_cache_aware_session_stickiness_penalizes_switching(self, *_):
        # Incumbent DeepInfra on dirtier grid (US-MIDA-PJM) vs challenger Together on cleaner grid (US-CAL-CISO),
        # identical hardware, 16k prompt with 15k cached tokens and 200 output tokens.
        eps = [
            {
                "provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.000001", "completion": "0.000002", "input_cache_read": "0.0000001"},
            },
            {
                "provider_name": "Together", "tag": "together/fp8", "quantization": "fp8", "status": 0,
                "pricing": {"prompt": "0.000001", "completion": "0.000002", "input_cache_read": "0.0000001"},
            },
        ]
        zmap = {"DeepInfra": (["US-MIDA-PJM"], "official"), "Together": (["US-CAL-CISO"], "official")}
        with mock.patch("token_carbon.provider_zones", side_effect=lambda p, *_: zmap[p]), \
             mock.patch("token_carbon.resolve_hardware", return_value={
                 "hardware_class": "h200", "weights": {"h200": 1.0}, "mult_band": (0.8, 0.9, 1.0),
                 "hardware_source": "test", "is_non_gpu": False,
             }):
            # Without session stickiness, cleaner-grid Together wins.
            stateless = router.rank_endpoints(
                eps, model="meta-llama/llama-3.3-70b-instruct", strategy="mid", rank_by="carbon",
                prompt_tokens=16000, cached_tokens=15000, output_tokens=200,
            )
            self.assertEqual(stateless[0].tag, "together/fp8")

            # With warm cache on DeepInfra, switching to Together incurs cold prefill -> DeepInfra stays #1!
            sticky = router.rank_endpoints(
                eps, model="meta-llama/llama-3.3-70b-instruct", strategy="mid", rank_by="carbon",
                prompt_tokens=16000, cached_tokens=15000, output_tokens=200,
                current_provider="DeepInfra",
            )
            self.assertEqual(sticky[0].tag, "deepinfra/fp8")
            self.assertTrue(sticky[0].cache_warm)
            self.assertIsNotNone(sticky[0].cache_breakeven_grid_ratio)
            self.assertLess(sticky[0].cache_breakeven_grid_ratio, 0.9)
            self.assertFalse(sticky[1].cache_warm)
            self.assertGreater(sticky[1].cache_switch_penalty_g, 0.0)
            self.assertGreater(sticky[1].cache_switch_penalty_usd, 0.0)
            tbl = router.format_table(sticky, strategy="mid")
            self.assertIn("Cache stickiness:", tbl)
            self.assertIn("[cold-cache]", tbl)

    @mock.patch("grid.intensity", return_value=None)
    def test_feasibility_gates_filter_and_min_violation_fallback(self, *_):
        eps = [
            {
                "provider_name": "Azure", "tag": "azure/swedencentral", "quantization": "bf16", "status": 0,
                "latency_last_30m": {"p50": 6000.0}, "throughput_last_30m": {"p50": 15.0}, "uptime_last_30m": 92.0,
            },
            {
                "provider_name": "Amazon Bedrock", "tag": "amazon-bedrock/eu-west-1", "quantization": "bf16", "status": 0,
                "latency_last_30m": {"p50": 900.0}, "throughput_last_30m": {"p50": 65.0}, "uptime_last_30m": 99.8,
            },
            {
                "provider_name": "Google", "tag": "google-vertex/europe", "quantization": "bf16", "status": 0,
                "latency_last_30m": {"p50": 1200.0}, "throughput_last_30m": {"p50": 55.0}, "uptime_last_30m": 99.5,
            },
        ]
        with mock.patch("grid.data_centers", return_value=FAKE_DCS):
            # Strict gate excludes slow/flaky azure/swedencentral even though Sweden has the cleanest grid.
            gated = router.rank_endpoints(eps, max_latency_ms=2000.0, min_tps=40.0, min_uptime=0.99)
            self.assertEqual([s.tag for s in gated], ["google-vertex/europe", "amazon-bedrock/eu-west-1"])
            self.assertTrue(all(s.feasible for s in gated))

            # Impossible gate triggers GAR-style minimum-violation fallback rather than returning empty.
            fallback = router.rank_endpoints(eps, max_latency_ms=500.0)
            self.assertEqual(len(fallback), 3)
            self.assertFalse(fallback[0].feasible)
            # 900ms has smallest violation vs 1200ms and 6000ms.
            self.assertEqual(fallback[0].tag, "amazon-bedrock/eu-west-1")
            self.assertIn("Feasibility fallback:", router.format_table(fallback))

    @mock.patch("grid.intensity", return_value=None)
    def test_compare_policies_includes_carbon_blind_default_and_audit_static(self, *_):
        from scripts import audit_router_baselines as arb
        with mock.patch("grid.data_centers", return_value=FAKE_DCS):
            ranked = router.rank_endpoints(SAMPLE_ENDPOINTS[:4], model="meta-llama/llama-3.3-70b-instruct", rank_by="carbon")
        cmp = router.compare_policies(ranked, strategy="high")
        self.assertIsNotNone(cmp["carbon_blind_mean"])
        self.assertIsNotNone(cmp["median_endpoint"])
        self.assertGreater(cmp["carbon_blind_mean"]["attributed_carbon_high_diff_pct"], 0.0)

        audit = arb.run_audit({"meta-llama/llama-3.3-70b-instruct": SAMPLE_ENDPOINTS[:4]}, offline_grid=True)
        self.assertIn("static_annual", audit["summary_high"])
        self.assertIn("carbon_blind_mean", audit["summary_high"])

    @mock.patch("grid.intensity", return_value=None)
    def test_capacity_limits_are_hard_and_survive_fallback(self, *_):
        import json
        from pathlib import Path
        snap = json.loads((Path(__file__).resolve().parents[1] / "data" / "openrouter_endpoints_snapshot.json").read_text())
        eps = snap["models"]["deepseek/deepseek-chat"]
        self.assertIn(16384, [e.get("max_completion_tokens") for e in eps])
        excluded: list = []
        ranked = router.rank_endpoints(
            eps, model="deepseek/deepseek-chat", prompt_tokens=1000, output_tokens=20000,
            rank_by="throughput", capacity_excluded=excluded,
        )
        tags = [s.tag for s in ranked]
        self.assertNotIn("deepinfra/fp4", tags)
        self.assertNotIn("streamlake", tags)
        self.assertIn("deepinfra/fp4/flex", tags)
        ex_tags = {e["tag"] for e in excluded}
        self.assertEqual(ex_tags, {"deepinfra/fp4", "streamlake"})
        self.assertTrue(any("max_completion_tokens 16384" in v for e in excluded for v in e["violations"]))
        # Impossible soft gate triggers min-violation fallback, which must not re-admit excluded endpoints.
        fb = router.rank_endpoints(
            eps, model="deepseek/deepseek-chat", prompt_tokens=1000, output_tokens=20000,
            rank_by="throughput", max_latency_ms=1.0,
        )
        self.assertTrue(fb)
        self.assertFalse({"deepinfra/fp4", "streamlake"} & {s.tag for s in fb})
        # Context window: prompt + output beyond context_length is also excluded.
        self.assertTrue(router.endpoint_capacity_violations(
            {"context_length": 8192}, prompt_tokens=8000, output_tokens=500))
        self.assertEqual(router.endpoint_capacity_violations(
            {"max_completion_tokens": 16384, "context_length": 163840}, prompt_tokens=1000, output_tokens=16000), [])


if __name__ == "__main__":
    unittest.main()
