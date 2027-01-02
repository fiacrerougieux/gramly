"""Offline tests for token_carbon.py. Run: python3 -m unittest test_token_carbon -v"""
import json
from pathlib import Path
import unittest
from unittest import mock

import token_carbon as tc

FAKE_DCS = {
    "aws-eu-west-1": {"zoneKey": "IE"},
    "aws-us-east-1": {"zoneKey": "US-MIDA-PJM"},
    "gcp-europe-west1": {"zoneKey": "BE"},
    "azure-eastus": {"zoneKey": "US-MIDA-PJM"},
    "azure-eastus2": {"zoneKey": "US-MIDA-PJM"},
}


class TokenCarbonTests(unittest.TestCase):
    def test_flop_prefill_invariant_to_gpu_count_and_no_moe_inflation(self):
        # Compute-bound FLOP prefill must be invariant to GPU count (e.g. DeepSeek-R1 16 GPUs vs 8 GPUs).
        ls, lk = tc.model_context_profile("deepseek/deepseek-r1", 671, 37)
        e_16 = tc.energy(671, 37, out_tokens=1000, gen_time_s=40.0, quant_bits=8,
                         uncached_in_tokens=1000, l_star=ls, l_kv=lk)
        e_8 = tc.energy(335, 37, out_tokens=1000, gen_time_s=40.0, quant_bits=8,
                        uncached_in_tokens=1000, l_star=ls, l_kv=lk)
        self.assertEqual(e_16.gpus, 16)
        self.assertEqual(e_8.gpus, 8)
        self.assertAlmostEqual(e_16.prefill_wh, e_8.prefill_wh, places=12)
        # Short-context MoE prefill per token is ~1.5-2.5% of decode (not 12% * 16 GPUs!)
        ratio = e_16.prefill_wh / e_16.decode_wh
        self.assertGreater(ratio, 0.01)
        self.assertLess(ratio, 0.03)
        self.assertAlmostEqual(e_16.gpu_wh, e_16.decode_wh + e_16.prefill_wh, places=12)

    def test_prompt_cache_pays_cache_read_and_cross_attention(self):
        # Appending 1k uncached tokens onto a 100k cached prefix must pay both cache-read energy
        # AND quadratic cross-attention 2*C*U / L* (so prefill >> 1k standalone).
        ls, lk = tc.model_context_profile("deepseek/deepseek-r1", 671, 37)
        e_standalone = tc.energy(671, 37, out_tokens=100, gen_time_s=5.0, quant_bits=8,
                                 uncached_in_tokens=1000, cached_in_tokens=0, l_star=ls, l_kv=lk)
        e_cached = tc.energy(671, 37, out_tokens=100, gen_time_s=5.0, quant_bits=8,
                             uncached_in_tokens=1000, cached_in_tokens=100_000, l_star=ls, l_kv=lk)
        e_full_uncached = tc.energy(671, 37, out_tokens=100, gen_time_s=5.0, quant_bits=8,
                                    uncached_in_tokens=101_000, cached_in_tokens=0, l_star=ls, l_kv=lk)
        self.assertGreater(e_cached.cache_read_wh, 0.0)
        self.assertEqual(e_standalone.cache_read_wh, 0.0)
        # Cross-attention multiplier: 1 + (2*100k + 1k)/30k = 7.7x
        self.assertGreater(e_cached.context_prefill_mult, 7.0)
        self.assertGreater(e_cached.prefill_wh, 5.0 * e_standalone.prefill_wh)
        # Still much cheaper than recomputing all 101k tokens uncached!
        self.assertLess(e_cached.prefill_wh, 0.20 * e_full_uncached.prefill_wh)

    def test_low_batch_increases_energy(self):
        e_sat = tc.energy(70, 70, out_tokens=100, gen_time_s=2.0, quant_bits=8, batch=64)
        e_int = tc.energy(70, 70, out_tokens=100, gen_time_s=2.0, quant_bits=8, batch=8)
        self.assertGreater(e_int.server_wh, e_sat.server_wh)
        self.assertGreater(e_int.embodied_g, e_sat.embodied_g)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_generation_time_not_double_counted_with_latency(self, *_):
        # Mirrors actual OpenRouter non-streamed Bedrock probe where latency == generation_time == 1772 ms.
        gen = {
            "model": "openai/gpt-oss-120b",
            "provider_name": "Amazon Bedrock",
            "native_tokens_prompt": 82,
            "native_tokens_completion": 136,
            "native_tokens_cached": 0,
            "native_tokens_reasoning": 19,
            "latency": 1772,
            "generation_time": 1772,
            "data_region": "europe",
        }
        fp = tc.footprint(gen, endpoint_tag="amazon-bedrock/eu-west-1")
        # Hardware-specific embodied carbon: Amazon Bedrock's default is a Trainium-led mix
        # (trainium2/trainium3/b200/h200) with 1.11x fleet idle overhead.
        hw_res = tc.resolve_hardware("Amazon Bedrock", "openai/gpt-oss-120b", 117, 5.1, quant_bits=4)
        _, hw_emb_kg = tc.hardware_embodied_profile(117, 4, hw_res["weights"])
        exp_emb = (1.772 / (tc.BATCH * tc.LIFETIME_S)) * hw_emb_kg * 1000.0 * tc.IDLE_OVERHEAD_MID
        self.assertAlmostEqual(fp.embodied_g, exp_emb, places=9)
        # Published AWS Ireland regional PUE (1.11, non-zero band 1.09-1.14) applied automatically.
        self.assertEqual(fp.pue, 1.11)
        self.assertEqual(fp.pue_band, (1.09, 1.11, 1.14))
        self.assertLess(fp.energy_wh_low, fp.energy_wh)
        self.assertGreater(fp.energy_wh_high, fp.energy_wh)
        self.assertIsNotNone(fp.inferencex_benchmark)
        self.assertEqual(fp.provenance["pue_source"], "published_region")
        self.assertEqual(fp.provenance["quant_source"], "model_native")
        self.assertTrue(fp.provenance["quant_widened_to_16bit"])
        # Trainium has no measured sweep, so the Bedrock mix is scaled (tier 2), not measured.
        self.assertEqual(fp.provenance["energy_tier"], 2)
        self.assertIn("provenance:", fp.summary())

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_cached_prompt_reduces_prefill_energy(self, *_):
        base = {
            "model": "deepseek/deepseek-chat-v3",
            "provider_name": "DeepInfra",
            "native_tokens_prompt": 10000,
            "native_tokens_completion": 50,
            "latency": 300,
            "generation_time": 900,
        }
        fp_uncached = tc.footprint({**base, "native_tokens_cached": 0})
        fp_cached = tc.footprint({**base, "native_tokens_cached": 9500})
        self.assertEqual(fp_cached.tokens_in_cached, 9500)
        self.assertEqual(fp_cached.tokens_in_uncached, 500)
        self.assertLess(fp_cached.prefill_wh, fp_uncached.prefill_wh)
        self.assertLess(fp_cached.energy_wh, fp_uncached.energy_wh)
        self.assertIn("9500/10000 input tokens served from cache", " ".join(fp_cached.notes))

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_zone_scoped_btm_gas_blending(self, *_):
        # xAI blends US-TEN-TVA and US-MIDW-MISO with 30-100% simple-cycle gas.
        gen_xai = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "xAI",
            "native_tokens_prompt": 50,
            "native_tokens_completion": 50,
            "generation_time": 500,
        }
        fp_xai = tc.footprint(gen_xai)
        self.assertTrue(fp_xai.provenance["btm_blended"])
        self.assertTrue(any("behind-the-meter" in n for n in fp_xai.notes))
        # Upper carbon bound must exceed raw grid max (423.2 gCO2e/kWh) because BTM high = 600 direct.
        raw_hi_g = 423.2 * fp_xai.energy_wh_high / 1000
        self.assertGreater(fp_xai.usage_g_high, raw_hi_g)

        # OpenAI blends ONLY US-TEX-ERCO; Azure eastus (US-MIDA-PJM) remains unblended!
        gen_oai = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "OpenAI",
            "native_tokens_prompt": 50,
            "native_tokens_completion": 50,
            "generation_time": 500,
        }
        fp_oai_pjm = tc.footprint(gen_oai, zones=["US-MIDA-PJM"])
        fp_oai_erco = tc.footprint(gen_oai, zones=["US-TEX-ERCO"])
        self.assertFalse(fp_oai_pjm.provenance["btm_blended"])
        self.assertTrue(fp_oai_erco.provenance["btm_blended"])
        self.assertGreater(fp_oai_erco.usage_g_high, 334.1 * fp_oai_erco.energy_wh_high / 1000)

        # Crusoe is explicitly unflagged for BTM.
        fp_crusoe = tc.footprint({**gen_oai, "provider_name": "Crusoe"}, zones=["US-TEX-ERCO"])
        self.assertFalse(fp_crusoe.provenance["btm_blended"])
        self.assertFalse(tc.provider_btm("Crusoe"))

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_tier2_never_substitutes_fp4_for_bf16(self, *_):
        request = dict(model="deepseek/deepseek-r1", provider_name="Together",
                       native_tokens_prompt=1000, native_tokens_completion=1000)
        fp4, fp8, bf16 = [tc.footprint(request, quantization=q, offline=True) for q in ("fp4", "fp8", "bf16")]
        self.assertLess(fp4.energy_wh, fp8.energy_wh)
        self.assertLess(fp8.energy_wh, bf16.energy_wh)
        self.assertGreater(bf16.data_quality["energy"], 2)

    @mock.patch("grid.intensity", return_value=None)
    def test_zero_mid_and_negative_timings(self, *_):
        _, high = tc._combine_log_rss(0, [(0.001, 0.002, 0.004), (0, 0, 10)])
        self.assertAlmostEqual(high, 0.04)
        fp = tc.footprint({"model": "qwen/qwen3-14b", "native_tokens_prompt": 300,
                           "native_tokens_completion": 5, "native_tokens_reasoning": -3,
                           "generation_time": -30, "latency": -50}, zones=["FR"])
        self.assertGreaterEqual(fp.embodied_g, 0)
        self.assertEqual(fp.token_split_g["reasoning"], 0)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_inferred_quant_widens_high_only_when_unreported(self, *_):
        base = {
            "model": "openai/gpt-oss-120b",
            "provider_name": "Amazon Bedrock",
            "native_tokens_prompt": 500,
            "native_tokens_completion": 200,
            "generation_time": 2000,
        }
        fp_inferred = tc.footprint(base, endpoint_tag="amazon-bedrock/eu-west-1")
        fp_reported = tc.footprint({**base, "quantization": "fp4"}, endpoint_tag="amazon-bedrock/eu-west-1")
        fp_tag = tc.footprint(base, endpoint_tag="amazon-bedrock/fp4/eu-west-1")

        # Same low/mid (all FP4), but unreported precision widens high to allow 16-bit sizing.
        self.assertAlmostEqual(fp_inferred.energy_wh, fp_reported.energy_wh, places=9)
        self.assertGreater(fp_inferred.energy_wh_high, fp_reported.energy_wh_high)
        self.assertAlmostEqual(fp_reported.energy_wh_high, fp_tag.energy_wh_high, places=9)
        self.assertTrue(fp_inferred.provenance["quant_widened_to_16bit"])
        self.assertFalse(fp_reported.provenance["quant_widened_to_16bit"])
        self.assertFalse(fp_tag.provenance["quant_widened_to_16bit"])

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_pue_class_bands_and_non_stacking_idle(self, *_):
        gen = {
            "model": "meta-llama/llama-3.3-70b-instruct",
            "provider_name": "DeepInfra",
            "native_tokens_prompt": 1000,
            "native_tokens_completion": 200,
            "generation_time": 4000,
        }
        fp = tc.footprint(gen, zones=["FR"])
        # DeepInfra uses neocloud_colo PUE class (1.15-1.40, mid 1.25).
        self.assertEqual(fp.pue_band, tc.PUE_CLASS_BANDS["neocloud_colo"])
        self.assertEqual(fp.pue, 1.25)
        self.assertEqual(fp.provenance["pue_source"], "class:neocloud_colo")
        # Unknown/decentralized provider still gets default_band (1.10-1.56).
        fp_chutes = tc.footprint({**gen, "provider_name": "Chutes"}, zones=["FR"])
        self.assertEqual(fp_chutes.pue_band, tc.DEFAULT_PUE_BAND)
        self.assertEqual(fp_chutes.provenance["pue_source"], "default_band")
        # Published fleet PUEs carry non-zero bands; regional overrides narrow/shift by campus.
        g_fleet, g_src = tc.provider_pue_band("Google")
        self.assertEqual(g_src, "published")
        self.assertLess(g_fleet[0], g_fleet[1])
        self.assertLess(g_fleet[1], g_fleet[2])
        g_iowa, g_iowa_src = tc.provider_pue_band("Google", zones=["gcp:us-central1"])
        self.assertEqual(g_iowa_src, "published_region")
        self.assertEqual(g_iowa[1], 1.11)  # Council Bluffs published TTM PUE
        neb_fi, neb_fi_src = tc.provider_pue_band("Nebius", zones=["FI"])
        self.assertEqual(neb_fi_src, "published_region")
        self.assertEqual(neb_fi[1], 1.20)  # Mantsala published PUE
        # Facility-scoped OpenAI PUE: Azure US uses Azure hyperscaler band; Abilene uses AI factory band.
        oai_az, oai_az_src = tc.provider_pue_band("OpenAI", zones=["azure:eastus"])
        oai_tx, oai_tx_src = tc.provider_pue_band("OpenAI", zones=["US-TEX-ERCO"])
        self.assertEqual(oai_az_src, "facility_scoped")
        self.assertEqual(oai_tx_src, "facility_scoped")
        self.assertEqual(oai_az, (1.14, 1.17, 1.23))
        self.assertEqual(oai_tx, (1.10, 1.18, 1.30))
        # Hardware-specific embodied carbon: 671B FP8 fits on 8 B200s vs 16 H100s -> distinct embodied footprints.
        fp_r1_h100 = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
            "native_tokens_prompt": 1000, "native_tokens_completion": 500, "generation_time": 10000,
        }, zones=["FR"], hardware="h100")
        fp_r1_b200 = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
            "native_tokens_prompt": 1000, "native_tokens_completion": 500, "generation_time": 10000,
        }, zones=["FR"], hardware="b200")
        self.assertEqual(fp_r1_h100.provenance["hw_gpus"], 16.0)
        self.assertEqual(fp_r1_b200.provenance["hw_gpus"], 8.0)
        self.assertLess(fp_r1_b200.embodied_g, fp_r1_h100.embodied_g)
        # High must NOT stack 1.25x idle on top of B=8.
        ls, lk = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
        e_b8_stacked = tc.energy(70, 70, 200, 4.0, quant_bits=16, uncached_in_tokens=1000,
                                 batch=tc.BATCH_LOW_CONCURRENCY, prefill_mfu=tc.PREFILL_MFU_BAND[2],
                                 l_star=ls, l_kv=lk, idle_overhead=tc.IDLE_OVERHEAD_HIGH_B64)
        hw_hi = tc.resolve_hardware("DeepInfra", "meta-llama/llama-3.3-70b-instruct", 70, 70)["mult_band"][2]
        self.assertLess(fp.energy_wh_high, fp.pue_band[2] * e_b8_stacked.server_wh * hw_hi)

    @mock.patch("grid.intensity", return_value=None)
    def test_hardware_tiers_and_provenance(self, *_):
        # Tier 1: DeepInfra DeepSeek-R1 -> 50/50 B200+H200 exact empirical match
        fp_t1 = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000,
        }, zones=["FR"])
        self.assertEqual(fp_t1.provenance["energy_tier"], 1)
        self.assertEqual(fp_t1.provenance["hardware_class"], "mix:b200+h200")
        self.assertEqual(fp_t1.provenance["hardware_source"], "provider_default")
        self.assertIsNotNone(fp_t1.provenance["inferencex_run_id"])
        self.assertEqual(fp_t1.provenance["inferencex_scenario"], "8k/1k")
        # Measured Tier-1 band: the sweep IQR widened to a 5-95% interval (audit 14); it must stay
        # centred on the measured median and well short of a 16x bottom-heavy sweep.
        self.assertLess(fp_t1.energy_wh_high / fp_t1.energy_wh_low, 12.0)

        # Tier 2: Together GB200 (scaled from B200) must never score worse than DeepInfra B200/H200
        fp_gb = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "Together",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000,
        }, zones=["FR"])
        self.assertEqual(fp_gb.provenance["energy_tier"], 2)
        self.assertEqual(fp_gb.provenance["hardware_class"], "gb200")
        self.assertLess(fp_gb.energy_wh, fp_t1.energy_wh)

        # Tier 2: DeepSeek 1P -> scenario blend of H800 and Huawei Ascend 910C, scaled from H200 empirical
        fp_t2 = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepSeek",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 20000,
        }, zones=["CN"])
        self.assertEqual(fp_t2.provenance["energy_tier"], 2)
        self.assertEqual(fp_t2.provenance["hardware_class"], "mix:ascend_910c+h800")
        # H800 should use substantially more energy per token than B200/H200 and GB200
        self.assertGreater(fp_t2.energy_wh, 1.5 * fp_t1.energy_wh)

        # Tier 3: Unlisted MoE (qwen3-235b-a22b) -> calibrated routing-aware MoE physics
        fp_t3 = tc.footprint({
            "model": "qwen/qwen3-235b-a22b", "provider_name": "DeepInfra",
            "native_tokens_prompt": 2000, "native_tokens_completion": 500, "generation_time": 5000,
        }, zones=["FR"])
        self.assertEqual(fp_t3.provenance["energy_tier"], 3)
        self.assertEqual(fp_t3.provenance["energy_source"], "tier3_moe_routing_physics")

        # Large-EP disaggregated serving regime matches DeepSeek Day-6 fleet disclosure scale (~1.0-2.5 Wh for 2k/4k R1)
        fp_ep = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepSeek",
            "native_tokens_prompt": 2000, "native_tokens_completion": 4000, "generation_time": 40000,
        }, zones=["CN"], serving_regime="large_ep")
        self.assertEqual(fp_ep.provenance["serving_regime"], "large_ep")
        self.assertLess(fp_ep.energy_wh, 3.0)
        self.assertGreater(fp_ep.energy_wh, 0.8)

        # Tier 4: Dense model (Llama 3.1 8B) on DeepInfra -> parametric_hw
        fp_t4 = tc.footprint({
            "model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
            "native_tokens_prompt": 20000, "native_tokens_completion": 100, "generation_time": 3000,
        }, zones=["FR"])
        self.assertEqual(fp_t4.provenance["energy_tier"], 4)
        self.assertGreater(fp_t4.provenance["context_prefill_mult"], 1.25)
        self.assertGreater(fp_t4.provenance["context_decode_mult"], 2.0)
        self.assertTrue(any("long-context scaling applied" in n for n in fp_t4.notes))
        self.assertEqual(fp_t4.provenance["grid_live_zones"], 0)
        self.assertEqual(fp_t4.provenance["grid_total_zones"], 1)
        self.assertEqual(fp_t4.provenance["grid_live_share"], 0.0)
        self.assertEqual(fp_t4.provenance["lca_scope"], "inference_operational_and_infrastructure_embodied")

        # Tier 5: Non-GPU providers -> vendor-specific evidenced H100 proxy bands
        expected_bands = {
            "Groq": (0.80, 2.50, 10.00),
            "Cerebras": (0.90, 2.50, 8.00),
            "SambaNova": (0.60, 1.40, 5.00),
            "Tenstorrent": (1.20, 2.00, 3.80),
        }
        for prov, band in expected_bands.items():
            fp_t5 = tc.footprint({
                "model": "meta-llama/llama-3.1-8b-instruct", "provider_name": prov,
                "native_tokens_prompt": 500, "native_tokens_completion": 200, "generation_time": 500,
            }, zones=["FR"])
            self.assertEqual(fp_t5.provenance["energy_tier"], 5)
            self.assertEqual(fp_t5.provenance["hardware_class"], "non_gpu")
            self.assertEqual(fp_t5.provenance["hardware_source"], "non_gpu_evidenced_proxy")
            self.assertEqual(fp_t5.provenance["hardware_multiplier"], band[1])
            self.assertTrue(any(f"mid {band[1]:.2f}x" in n for n in fp_t5.notes))

        # User hardware override
        fp_ov = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepSeek",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000,
        }, zones=["CN"], hardware="b200")
        self.assertEqual(fp_ov.provenance["hardware_class"], "b200")
        self.assertEqual(fp_ov.provenance["hardware_source"], "user")
        self.assertEqual(fp_ov.provenance["energy_tier"], 1)

    @mock.patch("grid.intensity", return_value=None)
    def test_streamed_sums_ttft_and_decode_and_caps_queue_stall(self, *_):
        # Mirrors actual OpenRouter streamed probe: latency=29 ms (TTFT), generation_time=47 ms (decode).
        streamed = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "DeepInfra",
            "streamed": True,
            "native_tokens_prompt": 46,
            "native_tokens_completion": 60,
            "latency": 29,
            "generation_time": 47,
        }
        fp_s = tc.footprint(streamed, zones=["FR"])
        ls8, lk8 = tc.model_context_profile("meta-llama/llama-3.1-8b-instruct", 8, 8)
        e_expected = tc.energy(8, 8, 60, 0.076, quant_bits=16, uncached_in_tokens=46,
                               l_star=ls8, l_kv=lk8, idle_overhead=tc.IDLE_OVERHEAD_MID,
                               gpu_mem_gb=141,
                               gpu_embodied_kg=tc.PROVIDER_HARDWARE["hardware"]["h200"]["gpu_embodied_kg"],
                               server_embodied_kg=tc.PROVIDER_HARDWARE["hardware"]["h200"]["server_embodied_kg"])
        self.assertAlmostEqual(fp_s.embodied_g, e_expected.embodied_g, places=9)

        # Runaway queue stall (60 s TTFT on a short 60-token call) is capped at the EcoLogits bound.
        stalled = {**streamed, "latency": 60000}
        fp_cap = tc.footprint(stalled, zones=["FR"])
        self.assertTrue(any("capped at EcoLogits bound" in n for n in fp_cap.notes))
        self.assertLess(fp_cap.embodied_g, tc.energy(8, 8, 60, 60.047, quant_bits=16, uncached_in_tokens=46).embodied_g)

        # Legitimate long-prefill / short-output call is NOT clipped because prefill tokens enter the bound.
        long_pre = {
            "model": "meta-llama/llama-3.3-70b-instruct",
            "provider_name": "DeepInfra",
            "streamed": True,
            "native_tokens_prompt": 16000,
            "native_tokens_completion": 10,
            "latency": 2000,
            "generation_time": 200,
        }
        fp_lp = tc.footprint(long_pre, zones=["FR"])
        self.assertFalse(any("capped at EcoLogits bound" in n for n in fp_lp.notes))
        ls70, lk70 = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
        e_lp = tc.energy(70, 70, 10, 2.2, quant_bits=16, uncached_in_tokens=16000,
                         l_star=ls70, l_kv=lk70, idle_overhead=tc.IDLE_OVERHEAD_MID,
                         gpu_mem_gb=141,
                         gpu_embodied_kg=tc.PROVIDER_HARDWARE["hardware"]["h200"]["gpu_embodied_kg"],
                         server_embodied_kg=tc.PROVIDER_HARDWARE["hardware"]["h200"]["server_embodied_kg"])
        self.assertAlmostEqual(fp_lp.embodied_g, e_lp.embodied_g, places=9)

    @mock.patch("grid.intensity", return_value=None)
    def test_log_rss_tighter_than_corner_stacking_and_closed_model_labeled(self, *_):
        # Closed/unlisted model requires user-supplied sizes, widens band by ±50% in log-RSS, and prints [estimated size].
        gen_closed = {
            "model": "openai/gpt-4o",
            "provider_name": "OpenAI",
            "native_tokens_prompt": 1000,
            "native_tokens_completion": 500,
            "generation_time": 10000,
        }
        fp_closed = tc.footprint(gen_closed, total_b=200, active_b=200, zones=["US-TEX-ERCO"])
        self.assertEqual(fp_closed.provenance["model_size_source"], "user_estimated")
        self.assertEqual(fp_closed.provenance["uncertainty_method"], "log_rss")
        self.assertIn("[estimated size]", fp_closed.summary())
        self.assertTrue(any("user-estimated" in n for n in fp_closed.notes))

        # Log-RSS multi-factor energy band is strictly tighter than multiplying every worst corner.
        gen_r1 = {
            "model": "deepseek/deepseek-r1",
            "provider_name": "DeepSeek",
            "native_tokens_prompt": 8000,
            "native_tokens_completion": 1000,
            "generation_time": 20000,
        }
        fp_r1 = tc.footprint(gen_r1, zones=["CN"])
        self.assertLess(fp_r1.energy_wh_high / fp_r1.energy_wh_low, 15.0)

        # Single-request speed must not swing the estimate by 3x or make congested calls look greener.
        slow = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 40000,  # 25 tok/s
        }, zones=["FR"], hardware="h200")
        fast = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 7937,   # 126 tok/s
        }, zones=["FR"], hardware="h200")
        self.assertLess(abs(slow.energy_wh - fast.energy_wh) / fast.energy_wh, 0.20)
        self.assertGreaterEqual(slow.energy_wh, fast.energy_wh)
        self.assertIsNone(slow.provenance["streamed_speed_sensitivity_j"])
        self.assertIsNone(fast.provenance["streamed_speed_sensitivity_j"])

        # Streamed calls report informational speed sensitivity without shifting the core estimate.
        str_slow = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "streamed": True, "latency": 400,
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 40000,
        }, zones=["FR"], hardware="h200")
        str_fast = tc.footprint({
            "model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "streamed": True, "latency": 400,
            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 7937,
        }, zones=["FR"], hardware="h200")
        self.assertIsNotNone(str_slow.provenance["streamed_speed_sensitivity_j"])
        self.assertIsNotNone(str_fast.provenance["streamed_speed_sensitivity_j"])
        self.assertGreater(str_fast.provenance["streamed_speed_sensitivity_j"],
                           str_slow.provenance["streamed_speed_sensitivity_j"])

        # Precision monotonicity on Qwen3.5 B200 (fp4 < fp8 < bf16)
        q4 = tc.footprint({"model": "qwen/qwen3.5-397b-a17b", "provider_name": "DeepInfra",
                           "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000},
                          zones=["FR"], hardware="b200", quantization="fp4")
        q8 = tc.footprint({"model": "qwen/qwen3.5-397b-a17b", "provider_name": "DeepInfra",
                           "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000},
                          zones=["FR"], hardware="b200", quantization="fp8")
        q16 = tc.footprint({"model": "qwen/qwen3.5-397b-a17b", "provider_name": "DeepInfra",
                            "native_tokens_prompt": 8000, "native_tokens_completion": 1000, "generation_time": 12000},
                           zones=["FR"], hardware="b200", quantization="bf16")
        self.assertLess(q4.energy_wh, q8.energy_wh)
        self.assertLess(q8.energy_wh, q16.energy_wh)

    @mock.patch("grid.intensity", return_value=None)
    def test_footprint_zones_deduplicated(self, *_):
        fake_dcs = {
            "azure-eastus": {"zoneKey": "US-MIDA-PJM"},
            "azure-eastus2": {"zoneKey": "US-MIDA-PJM"},
        }
        with mock.patch("grid.data_centers", return_value=fake_dcs):
            fp = tc.footprint({
                "model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "OpenAI",
                "native_tokens_prompt": 1000, "native_tokens_completion": 500, "generation_time": 10000,
            })
        z_keys = [z["zone"] for z in fp.zones]
        self.assertEqual(z_keys, ["US-MIDA-PJM", "US-TEX-ERCO"])

    def test_qwen3_coder_checkpoint_routing_and_precision(self):
        for raw, canonical, sizes, experts, kv_bytes, bits in (
            ("Qwen/Qwen3-Coder-30B-A3B-Instruct:free", "qwen/qwen3-coder-30b-a3b-instruct",
             (30.5, 3.3), 128, 98_304, 16),
            ("Qwen/Qwen3-Coder-480B-A35B-Instruct", "qwen/qwen3-coder",
             (480, 35), 160, 253_952, 16),
            ("Qwen3-Coder-480B-A35B-Instruct-FP8", "qwen/qwen3-coder-480b-a35b-instruct-fp8",
             (480, 35), 160, 253_952, 8),
        ):
            with self.subTest(checkpoint=raw):
                gen = {"model": raw, "provider_name": "DeepInfra",
                       "native_tokens_prompt": 300, "native_tokens_completion": 256}
                fp = tc.footprint(gen, hardware="h100", offline=True, batch=8)
                self.assertEqual(fp.model, canonical)
                self.assertEqual(tc.MODELS[canonical], sizes)
                self.assertEqual(tc.MOE_ROUTING[canonical][:2], (experts, 8))
                self.assertEqual(tc.model_kv_bytes_per_tok(canonical, *sizes), kv_bytes)
                self.assertEqual(fp.provenance["energy_source"], "tier3_moe_routing_physics")
                self.assertEqual(fp.provenance["quant_bits"], bits)
                self.assertEqual(any("480B estimates" in note for note in fp.notes), experts == 160)
                override = tc.footprint(gen, offline=True, quantization="bf16")
                self.assertEqual(override.provenance["quant_bits"], 16)
        for unknown in ("qwen/qwen3-coder-next", "qwen/qwen3-coder-flash",
                        "qwen/qwen3-coder-99b-a3b-instruct"):
            self.assertNotIn(tc.resolve_model_id(unknown), tc.MODELS)

    @mock.patch("grid.intensity", return_value=None)
    def test_resolve_model_id_strips_openrouter_suffixes_without_fuzzy_matching(self, *_):
        self.assertEqual(tc.resolve_model_id("meta-llama/llama-3.3-70b-instruct:nitro"), "meta-llama/llama-3.3-70b-instruct")
        self.assertEqual(tc.resolve_model_id("openai/gpt-oss-120b:free"), "openai/gpt-oss-120b")
        self.assertEqual(tc.resolve_model_id("deepseek/deepseek-r1:floor"), "deepseek/deepseek-r1")
        # Never fuzzy-match an unknown model or mismatched parameter count
        self.assertEqual(tc.resolve_model_id("openai/gpt-oss-999b"), "openai/gpt-oss-999b")
        with self.assertRaises(ValueError):
            tc.footprint({"model": "openai/gpt-oss-999b", "provider_name": "DeepInfra",
                          "native_tokens_prompt": 100, "native_tokens_completion": 100}, zones=["FR"])
        fp = tc.footprint({"model": "meta-llama/llama-3.3-70b-instruct:nitro", "provider_name": "DeepInfra",
                           "native_tokens_prompt": 500, "native_tokens_completion": 200}, zones=["FR"])
        self.assertEqual(fp.model, "meta-llama/llama-3.3-70b-instruct")
        self.assertTrue(any("normalized OpenRouter model slug" in n for n in fp.notes))

    @mock.patch("grid.intensity", return_value=None)
    def test_serving_regime_and_explicit_batch_scale_energy(self, *_):
        gen = {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "DeepInfra",
               "native_tokens_prompt": 1000, "native_tokens_completion": 500, "generation_time": 10000}
        fp_b1 = tc.footprint(gen, zones=["FR"], serving_regime="single_stream")
        fp_b8 = tc.footprint(gen, zones=["FR"], serving_regime="interactive")
        fp_b64 = tc.footprint(gen, zones=["FR"], serving_regime="single_node")
        fp_custom = tc.footprint(gen, zones=["FR"], batch=4)
        self.assertGreater(fp_b1.energy_wh, fp_custom.energy_wh)
        self.assertGreater(fp_custom.energy_wh, fp_b8.energy_wh)
        self.assertGreater(fp_b8.energy_wh, fp_b64.energy_wh)
        self.assertEqual(fp_b1.provenance["batch"], 1)
        self.assertEqual(fp_custom.provenance["batch"], 4)
        self.assertEqual(fp_b8.provenance["batch"], 8)
        self.assertEqual(fp_b64.provenance["batch"], 64)
        # Tier-1 empirical MoE also scales monotonically with explicit batch
        gen_moe = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra",
                   "native_tokens_prompt": 1000, "native_tokens_completion": 500, "generation_time": 10000}
        m_b1 = tc.footprint(gen_moe, zones=["FR"], hardware="h200", quantization="fp8", serving_regime="single_stream")
        m_b64 = tc.footprint(gen_moe, zones=["FR"], hardware="h200", quantization="fp8", serving_regime="single_node")
        self.assertGreater(m_b1.energy_wh, m_b64.energy_wh)

    @mock.patch("grid.intensity", return_value=None)
    def test_additive_kv_law_batch_independent_and_model_specific(self, *_):
        # KV decode delta is additive & batch-independent: (E(8k) - E(1k)) per decode token is identical at B=8 and B=64.
        kv_llama = tc.model_kv_bytes_per_tok("meta-llama/llama-3.1-8b-instruct", 8.0, 8.0)
        e_b8_1k = tc.energy(8.0, 8.0, 500, 5.0, quant_bits=16, uncached_in_tokens=1000, batch=8, kv_bytes_per_tok=kv_llama)
        e_b8_8k = tc.energy(8.0, 8.0, 500, 5.0, quant_bits=16, uncached_in_tokens=8000, batch=8, kv_bytes_per_tok=kv_llama)
        e_b64_1k = tc.energy(8.0, 8.0, 500, 5.0, quant_bits=16, uncached_in_tokens=1000, batch=64, kv_bytes_per_tok=kv_llama)
        e_b64_8k = tc.energy(8.0, 8.0, 500, 5.0, quant_bits=16, uncached_in_tokens=8000, batch=64, kv_bytes_per_tok=kv_llama)
        delta_b8 = (e_b8_8k.decode_wh - e_b8_1k.decode_wh) * 3600.0 / 500.0
        delta_b64 = (e_b64_8k.decode_wh - e_b64_1k.decode_wh) * 3600.0 / 500.0
        self.assertAlmostEqual(delta_b8, delta_b64, places=9)
        expected_delta = tc.KV_BETA_J_PER_GB * kv_llama * 7000.0 / 1e9
        self.assertAlmostEqual(delta_b64, expected_delta, places=9)
        # Cached tokens reduce prefill only while decode KV still sees full attended history (c + u + 0.5*o).
        e_cached = tc.energy(8.0, 8.0, 500, 5.0, quant_bits=16, uncached_in_tokens=1000, cached_in_tokens=7000,
                             batch=64, kv_bytes_per_tok=kv_llama)
        self.assertAlmostEqual(e_cached.decode_wh, e_b64_8k.decode_wh, places=12)
        self.assertLess(e_cached.prefill_wh, e_b64_8k.prefill_wh)
        # Every catalog model has verified KV bytes/tok
        for m in tc.MODELS:
            self.assertIn(m, tc.MODEL_KV_BYTES_PER_TOK)

    @mock.patch("grid.intensity", return_value=None)
    def test_realised_time_sensitivity_and_opt_in_speculative_decoding(self, *_):
        base = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "DeepInfra",
            "streamed": True,
            "latency": 120,
            "generation_time": 4000,
            "native_tokens_prompt": 1000,
            "native_tokens_completion": 400,
        }
        fp_none = tc.footprint(base, zones=["FR"])
        fp_mtp = tc.footprint(base, zones=["FR"], speculative="mtp")
        fp_eagle = tc.footprint(base, zones=["FR"], speculative="eagle")
        fp_mtp_b1 = tc.footprint(base, zones=["FR"], serving_regime="single_stream", speculative="mtp")
        fp_none_b1 = tc.footprint(base, zones=["FR"], serving_regime="single_stream")

        # Token-Energy Law P_tau*tau sensitivity populated on streamed calls without shifting static energy
        self.assertIsNotNone(fp_none.provenance["token_energy_time_j"])
        self.assertIsNotNone(fp_none.provenance["token_energy_law_j"])
        self.assertGreater(fp_none.provenance["token_energy_time_j"], 0.0)
        self.assertGreater(fp_none.provenance["token_energy_law_j"], fp_none.provenance["token_energy_time_j"])

        # Speculative decoding is opt-in, saves energy on decode, and saves a larger fraction at B=1 than B=64
        self.assertEqual(fp_none.provenance["speculative_mode"], "none")
        self.assertEqual(fp_none.provenance["speculative_mult"], 1.0)
        self.assertLess(fp_mtp.energy_wh, fp_none.energy_wh)
        self.assertLess(fp_eagle.energy_wh, fp_none.energy_wh)
        self.assertAlmostEqual(fp_mtp.prefill_wh, fp_none.prefill_wh, places=9)
        self.assertLess(fp_mtp_b1.energy_wh / fp_none_b1.energy_wh, fp_mtp.energy_wh / fp_none.energy_wh)
        with self.assertRaises(ValueError):
            tc.footprint(base, zones=["FR"], speculative="ngram")

    def test_sliding_window_kv_bytes_match_gemma2_report(self):
        # Gemma 2 9B: 42 layers alternating local(4096)/global, 8 KV heads x 256 dim (Gemma 2 report, Table 1).
        m = "google/gemma-2-9b-it"
        tot, act = tc.MODELS[m]
        self.assertEqual(tc.model_kv_bytes_per_tok(m, tot, act), 2 * 21 * 8 * 256 * 2)  # 172,032
        loc_b, win = tc.model_kv_local(m)
        self.assertEqual((loc_b, win), (172_032.0, 4096.0))
        # Below the window every layer's attended history grows: 344,064 bytes per extra context token.
        below = tc.kv_attended_bytes(172_032, 2001, 0, loc_b, win) - tc.kv_attended_bytes(172_032, 2000, 0, loc_b, win)
        self.assertAlmostEqual(below, 344_064.0, places=6)
        # Above the window only the 21 global layers grow.
        above = tc.kv_attended_bytes(172_032, 9001, 0, loc_b, win) - tc.kv_attended_bytes(172_032, 9000, 0, loc_b, win)
        self.assertAlmostEqual(above, 172_032.0, places=6)
        # Decode-trajectory mean straddling the window matches numeric integration.
        l0, o = 3000.0, 2000.0
        num = sum(min(l0 + o * (i + 0.5) / 20000, win) for i in range(20000)) / 20000
        self.assertAlmostEqual(tc._mean_min_window(l0, o, win), num, places=3)
        # Models without local layers are unchanged.
        self.assertEqual(tc.model_kv_local("meta-llama/llama-3.1-8b-instruct"), (0.0, 0.0))

    def test_speculative_bands_allow_energy_cost_and_match_web(self):
        # arXiv:2610.40287 Section 4: EAGLE3 costs energy on Qwen3-14B at B=64, so the band must reach above 1.0x.
        for moe in (False, True):
            self.assertGreater(tc.speculative_decode_band("eagle", 64, moe)[2], 1.0)
            self.assertLess(tc.speculative_decode_band("mtp", 64, moe)[2], 1.0)
        import re
        html = (Path(__file__).resolve().parents[1] / "docs" / "calculator.html").read_text()
        m = re.search(r"\{l:'EAGLE'[^}]*m:(\[\[[^}]*\]\])\}", html)
        live, batch = json.loads(re.sub(r"(?<![\d])\.", "0.", m.group(1)))
        for web, b in ((live, 8), (batch, 64)):
            py = tc.speculative_decode_band("eagle", b, False)
            for w, p in zip(web, py):
                self.assertAlmostEqual(w, p, delta=0.006)

    def test_speculative_never_discounts_prefill_only_requests(self):
        # Review of aefd0ae: a request with zero output tokens has no decode to accelerate, so every
        # speculative mode must return identical IT energy (parametric and empirical tiers alike).
        cases = [
            ("meta-llama/llama-3.1-8b-instruct", "h100"),
            ("deepseek/deepseek-r1", "h200"),
        ]
        for model, hw in cases:
            tot, act = tc.MODELS[model]
            with self.subTest(model=model, hw=hw):
                res = {
                    mode: tc.estimate_it_energy(
                        model, None, tot, act, 0, 4096, 0, 1.0, 16, "test", False,
                        hardware=hw, batch=1, speculative=mode,
                    )["it_wh_mid"]
                    for mode in ("none", "mtp", "eagle")
                }
                self.assertGreater(res["none"], 0.0)
                self.assertAlmostEqual(res["mtp"], res["none"], places=12)
                self.assertAlmostEqual(res["eagle"], res["none"], places=12)
                # And the discount still applies once decode tokens exist.
                with_out = {
                    mode: tc.estimate_it_energy(
                        model, None, tot, act, 500, 4096, 0, 5.0, 16, "test", False,
                        hardware=hw, batch=1, speculative=mode,
                    )["it_wh_mid"]
                    for mode in ("none", "mtp")
                }
                self.assertLess(with_out["mtp"], with_out["none"])

    @mock.patch("grid.intensity", return_value=None)
    def test_agentic_single_stream_regime_uplift(self, *_):
        gen = {
            "model": "meta-llama/llama-3.3-70b-instruct",
            "provider_name": "DeepInfra",
            "native_tokens_prompt": 4000,
            "native_tokens_completion": 500,
            "generation_time": 12000,
        }
        fp_b64 = tc.footprint(gen, zones=["FR"], serving_regime="single_node")
        fp_b1 = tc.footprint(gen, zones=["FR"], serving_regime="single_stream")
        fp_ag = tc.footprint(gen, zones=["FR"], serving_regime="agentic_single_stream")
        self.assertGreater(fp_ag.energy_wh, fp_b1.energy_wh)
        self.assertGreater(fp_b1.energy_wh, fp_b64.energy_wh)
        self.assertAlmostEqual(fp_ag.energy_wh / fp_b1.energy_wh, tc.AGENTIC_SINGLE_STREAM_HOST_BAND[1], places=4)
        self.assertTrue(any("agentic" in n or "dedicated single-stream agent" in n for n in fp_ag.notes))


class ProviderContractsTests(unittest.TestCase):
    """Renewable contracts are an accounting overlay: they must never move the physical headline."""
    GEN = {"model": "openai/gpt-oss-120b", "provider_name": "Google", "native_tokens_prompt": 1500,
           "native_tokens_completion": 500, "generation_time": 12000, "latency": 12000}

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_headline_identical_with_or_without_procurement_data(self, *_):
        with_fp = tc.footprint(self.GEN, endpoint_tag="google-vertex/europe")
        self.assertIsNotNone(with_fp.contract_views["hourly_cfe"])
        stripped = {k: {kk: vv for kk, vv in v.items() if kk != "procurement"} for k, v in tc.PROVIDER_ZONES.items()}
        with mock.patch.dict(tc.PROVIDER_ZONES, stripped), mock.patch.dict(tc.GOOGLE_CFE, {}, clear=True):
            bare = tc.footprint(self.GEN, endpoint_tag="google-vertex/europe")
        self.assertIsNone(bare.contract_views)
        for k in ("usage_g_low", "usage_g_mid", "usage_g_high", "embodied_g",
                  "g_per_out_token_low", "g_per_out_token_mid", "g_per_out_token_high"):
            self.assertEqual(getattr(with_fp, k), getattr(bare, k), k)

    def test_cfe_intensity_edges(self):
        self.assertEqual(tc.cfe_intensity(300.0, 0.0), (300.0, 300.0))     # no matching: physical value
        self.assertEqual(tc.cfe_intensity(300.0, 1.0), (0.0, 0.0))         # fully matched every hour
        lo, mid = tc.cfe_intensity(149.8, 0.79)                             # Belgium, europe-west1 2025
        self.assertAlmostEqual(lo, 31.46, places=2)
        self.assertAlmostEqual(mid, 0.21 * tc.EF_GAS_LIFECYCLE, places=6)
        self.assertLessEqual(lo, mid)
        # Mid is capped at the physical value even when CFE is below the grid's own clean share.
        self.assertEqual(tc.cfe_intensity(40.0, 0.05)[1], 40.0)
        for i_lb in (25.0, 150.0, 500.0, 860.0):
            for c in (0.0, 0.2, 0.5, 0.8, 0.99, 1.0):
                lo, mid = tc.cfe_intensity(i_lb, c)
                self.assertTrue(0.0 <= lo <= mid <= i_lb, (i_lb, c))

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_annual_claims_are_text_never_zero_grams(self, *_):
        fp = tc.footprint({**self.GEN, "provider_name": "Amazon Bedrock", "data_region": "europe"},
                          endpoint_tag="amazon-bedrock/eu-west-1")
        cv = fp.contract_views
        self.assertEqual(cv["matching"], "annual")
        self.assertIsNone(cv["hourly_cfe"])
        self.assertIn("annual", tc.contract_line(cv))
        self.assertGreater(fp.usage_g_mid, 0)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_user_zones_get_no_provider_overlay(self, *_):
        fp = tc.footprint(self.GEN, zones=["gcp:europe-west1"])
        self.assertIsNone(fp.contract_views)


class StandardsReportingTests(unittest.TestCase):
    """Token-type split, per-MTok figures, grid-factor provenance, data quality and infrastructure embodied."""
    GEN = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "native_tokens_prompt": 3000,
           "native_tokens_cached": 2000, "native_tokens_completion": 2000, "native_tokens_reasoning": 1500,
           "generation_time": 40000}

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_token_split_sums_to_headline_and_per_mtok(self, *_):
        fp = tc.footprint(self.GEN)
        ts = fp.token_split_g
        self.assertAlmostEqual(sum(ts.values()), fp.usage_g_mid + fp.embodied_g, places=12)
        self.assertTrue(all(v > 0 for v in ts.values()))
        self.assertAlmostEqual(ts["reasoning"] / (ts["output"] + ts["reasoning"]), 1500 / 2000, places=9)
        lo, mid, hi = fp.g_per_mtok["output"]
        self.assertAlmostEqual(mid, (ts["output"] + ts["reasoning"]) / 2000 * 1e6, places=6)
        self.assertLess(lo, mid)
        self.assertLess(mid, hi)
        self.assertAlmostEqual(fp.g_per_mtok["input"][1], (ts["input_uncached"] + ts["input_cached"]) / 3000 * 1e6, places=6)
        # Generated tokens cost far more per token than prompt tokens.
        self.assertGreater(fp.g_per_mtok["output"][1], 10 * fp.g_per_mtok["input"][1])

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_grid_provenance_and_data_quality(self, *_):
        fp = tc.footprint(self.GEN)
        self.assertEqual(fp.grid_factor["basis"], "lifecycle")
        self.assertEqual(fp.grid_factor["accounting"], "location-based")
        self.assertEqual(fp.grid_factor["td_losses"], "excluded")
        self.assertTrue(all("annual" in x for x in fp.grid_factor["sources"]))
        dq = fp.data_quality
        self.assertEqual(set(dq), {"energy", "grid", "location", "PUE", "hardware", "model_size", "embodied"})
        self.assertTrue(all(1 <= v <= 5 for v in dq.values()))
        self.assertEqual(dq["energy"], 2)       # Tier 1 empirical row
        self.assertEqual(dq["grid"], 3)         # all annual fallback
        self.assertEqual(dq["model_size"], 1)   # published parameters
        self.assertIn("64–94%", fp.summary())
        self.assertIn("64% of other GPU readings", fp.summary())
        unknown = tc.data_quality({"grid_live_share": 0.0}, "unknown – range over default candidates")
        self.assertEqual(unknown["grid"], 5)
        # Audit 61: live data for every possible zone of an unlocated provider is not a measurement.
        live_unloc = tc.data_quality({"grid_live_share": 1.0}, "provider table: unknown")
        self.assertEqual(live_unloc["location"], 5)
        self.assertEqual(live_unloc["grid"], 5)

    def test_infrastructure_uplift_skips_all_in_lca(self):
        h100 = tc._embodied_profile_detailed(70, 16, {"h100": 1.0})
        # The host is counted on its own, so the uplift covers the GPUs only.
        gpus, chip = h100["gpus"], tc.PROVIDER_HARDWARE["hardware"]["h100"]["gpu_embodied_kg"]
        for key, uplift in zip(("emb_kg_low", "emb_kg_mid", "emb_kg_high"), tc.INFRA_EMBODIED_UPLIFT_BAND, strict=True):
            self.assertAlmostEqual(h100[key], gpus / 8 * tc.SERVER_EMBODIED_KG + gpus * chip * uplift, places=6)
        tpu = tc._embodied_profile_detailed(70, 16, {"tpu_v5e": 1.0})
        self.assertEqual(tpu["emb_kg_low"], tpu["emb_kg_high"])   # Google LCA already covers host + DC
        self.assertEqual(tpu["infra_kg_mid"], 0.0)


class PrecisionNameTests(unittest.TestCase):
    CALL = {"model": "openai/gpt-oss-120b", "provider_name": "DeepInfra", "native_tokens_prompt": 1500, "native_tokens_completion": 500}

    def test_an_unknown_name_never_becomes_16_bit(self):
        plain = tc.footprint(self.CALL, offline=True).energy_wh
        with self.assertRaisesRegex(ValueError, "Unknown quantization 'banana'"):
            tc.footprint(self.CALL, quantization="banana", offline=True)
        logged = tc.footprint({**self.CALL, "quantization": "nf4"}, offline=True)
        self.assertEqual(logged.energy_wh, plain)
        self.assertTrue(any("'nf4'" in n and "unreported" in n for n in logged.notes))
        for name in ("unknown", " "):
            self.assertEqual(tc.footprint(self.CALL, quantization=name, offline=True).energy_wh, plain)
        self.assertEqual(tc.footprint(self.CALL, quantization="FP8 ", offline=True).energy_wh, tc.footprint(self.CALL, quantization="fp8", offline=True).energy_wh)

    def test_logs_and_endpoint_lists_drop_names_without_a_size(self):
        self.assertEqual([tc.known_precision(x) for x in (" FP8", "nf4", None, "unknown")], ["fp8", None, None, None])


class EmpiricalCalibration2026Tests(unittest.TestCase):
    """Tests for 2026 opt-in hardware additions, batch-aware IT/GPU, duty-cycle idle, and draft_model."""

    def test_new_opt_in_hardware_entries_and_evidence_grades(self):
        hw = tc.PROVIDER_HARDWARE["hardware"]
        for key in ("rtx6000pro", "h100_nvl", "h100_pcie", "h200_nvl", "a100", "l40s", "l4",
                    "mi350x", "gaudi3", "gaudi2", "ascend_910b", "ascend_950dt", "kunlun_p800",
                    "cambricon_mlu590", "zhenwu_m890", "inferentia2", "furiosa_rngd",
                    "qualcomm_ai100_ultra", "mi455x", "maia300", "mtia300", "mtia400",
                    "jalapeno", "qualcomm_ai200"):
            self.assertIn(key, hw, key)
            self.assertTrue(hw[key].get("opt_in"), f"{key} should be opt_in")
            self.assertTrue(hw[key].get("evidence_grade"), f"{key} missing evidence_grade")

    def test_batch_aware_gpu_load_and_it_to_gpu(self):
        self.assertEqual(tc.gpu_load_fraction_band(64), tc.GPU_LOAD_FRACTION_BAND)
        self.assertEqual(tc.gpu_load_fraction_band(1), tc.GPU_LOAD_FRACTION_B1_BAND)
        self.assertLess(tc.gpu_load_fraction_band(1)[1], tc.gpu_load_fraction_band(8)[1])
        self.assertLess(tc.gpu_load_fraction_band(8)[1], tc.gpu_load_fraction_band(64)[1])
        self.assertGreater(tc.it_to_gpu_band(700.0, "air_node", batch=1)[1],
                           tc.it_to_gpu_band(700.0, "air_node", batch=8)[1])
        self.assertGreater(tc.it_to_gpu_band(700.0, "air_node", batch=8)[1],
                           tc.it_to_gpu_band(700.0, "air_node", batch=64)[1])

    def test_agentic_duty_cycle(self):
        lo, mid, hi = tc.agentic_idle_duty_band(0.50, "h100")
        self.assertTrue(1.0 < lo < mid < hi)
        self.assertGreater(tc.agentic_idle_duty_band(0.50, "gaudi3")[1], mid)
        self.assertEqual(tc.agentic_idle_duty_band(0.0, "h100"), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            tc.agentic_idle_duty_band(1.0, "h100")
        # tool_wait_share must reject non-agentic regimes and stack on top of active B=1 host uplift (never below single_stream)
        gen = {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "DeepInfra",
               "native_tokens_prompt": 4000, "native_tokens_completion": 500, "generation_time": 12000}
        with self.assertRaises(ValueError):
            tc.footprint(gen, zones=["FR"], serving_regime="single_node", tool_wait_share=0.5, offline=True)
        fp_b1 = tc.footprint(gen, zones=["FR"], serving_regime="single_stream", offline=True)
        fp_ag0 = tc.footprint(gen, zones=["FR"], serving_regime="agentic_single_stream", tool_wait_share=0.0, offline=True)
        fp_ag50 = tc.footprint(gen, zones=["FR"], serving_regime="agentic_single_stream", tool_wait_share=0.5, offline=True)
        self.assertGreater(fp_ag0.energy_wh, fp_b1.energy_wh)
        self.assertGreater(fp_ag50.energy_wh, fp_ag0.energy_wh)

    def test_waiting_power_is_for_the_whole_server(self):
        lo, mid, hi = tc.waiting_power_share("h100")
        # 122 W waiting and 300 W with one request, each with 150 W of host and a slope of 1.35
        self.assertAlmostEqual(mid, (150 + 1.35 * 0.17 * 700) / (150 + 1.35 * 0.43 * 700), places=3)
        # Time and energy shares from arXiv:2604.04745 Figure 5 give the GPU-only ratio. The host raises it.
        gpu_only = [e / (1 - e) / (t / (1 - t)) for t, e in ((.61, .48), (.13, .06), (.12, .07), (.76, .65), (.72, .52), (.29, .17))]
        self.assertGreater(mid, sum(gpu_only) / len(gpu_only))
        self.assertLess(mid, 1.0)
        # Eight of these waiting should draw about what the ORFEO server's meter read with models loaded: 2,526 W
        self.assertAlmostEqual(8 * (150 + 1.35 * 0.17 * 700) / 2526, 1.0, delta=0.05)
        # A smaller card leaves more of the power to the host
        self.assertGreater(tc.waiting_power_share("l4")[1], mid)
        for chip in [*tc.PROVIDER_HARDWARE["hardware"], *tc.NON_GPU_IDLE_FLOORS, "mix:b200+h100", None]:
            lo, mid, hi = tc.waiting_power_share(chip)
            self.assertTrue(0 < lo <= mid <= hi <= 1, chip)
        # No idle reading for TPUs or a mixed fleet, so both take the H100's
        for chip in ("tpu_v6e", "mix:b200+h100"):
            self.assertEqual(tc.waiting_power_share(chip), tc.waiting_power_share("h100"))

    def test_waiting_power_reaches_providers_with_their_own_chips(self):
        # These share one hardware class. Each has to get its own waiting power through footprint(), not the GPU's.
        gen = {"model": "meta-llama/llama-3.3-70b-instruct", "native_tokens_prompt": 4000, "native_tokens_completion": 500,
               "generation_time": 12000}

        def rise(provider):
            none, half = (tc.footprint({**gen, "provider_name": provider}, zones=["FR"], serving_regime="agentic_single_stream",
                                       tool_wait_share=w, offline=True).energy_wh for w in (0.0, 0.5))
            return half / none

        self.assertAlmostEqual(rise("Cerebras"), 1.80, delta=0.01)             # 80% waiting, 100% writing
        self.assertAlmostEqual(rise("SambaNova"), 1 + 0.40 / 0.75, delta=0.01)
        self.assertAlmostEqual(rise("Groq"), 1.55, delta=0.01)

    def test_draft_model_band_covers_measured_savings_and_costs(self):
        # arXiv:2602.09113 Table 1, GPU energy saving factors, CoGA-20/DyGA-20 on decoder-only pairs
        saving = [.83, .72, .89, .80, .73, .82, .93, .75, .89, .88, .71, .85, 1.23, 1.10, .79, 1.26, 1.06, .80,
                  1.33, 1.12, .64, 1.38, 1.14, .64, 1.05, 1.14, .84, .79, .90, .66]
        mult = sorted(1 / s for s in saving)
        for batch in (1, 64):
            for moe in (False, True):
                lo, mid, hi = tc.speculative_decode_band("draft_model", batch, is_moe=moe)
                self.assertAlmostEqual(lo, mult[0], delta=0.01)
                self.assertAlmostEqual(mid, (mult[14] + mult[15]) / 2, delta=0.01)
                self.assertGreaterEqual(hi, mult[-1])
                # EAGLE-3 on Llama-70B summarisation: whole-system saving factor 0.77
                self.assertGreaterEqual(tc.speculative_decode_band("eagle", batch, is_moe=moe)[2], round(1 / .77, 2))

    def test_no_provider_default_uses_an_opt_in_chip(self):
        hw = tc.PROVIDER_HARDWARE["hardware"]
        for provider, tiers in tc.PROVIDER_HARDWARE["provider_defaults"].items():
            for tier in ("large_moe", "dense_or_small"):
                chips = tiers.get(tier) or {}
                for chip in ([chips] if isinstance(chips, str) else chips):
                    self.assertFalse(hw.get(chip, {}).get("opt_in"), (provider, chip))


if __name__ == "__main__":
    unittest.main()
