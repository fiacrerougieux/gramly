"""Property-based numerical invariant tests for the core carbon estimator.

Uses deterministic seeded sampling (stdlib ``random.Random`` only, no third-party
dependencies) so every test runs reproducibly and strictly offline across Python 3.11-3.13.

Covers:
  - Interval ordering (0 <= low <= mid <= high) and finiteness across random models,
    providers, hardware, regimes, speculative modes, token counts and grid zones.
  - Physical monotonicity: output tokens, uncached input tokens, cached input tokens,
    prompt caching savings, batch size, quantization precision, PUE, grid intensity,
    and dense parameter scale.
  - Dimensional & accounting consistency: GPU decode + prefill sum, token-split conservation,
    per-output-token ratios, per-million-token bands, training bands, data-quality bounds.
  - Boundary safety: zero tokens, cached > prompt clamping, extreme contexts, and
    normalized OpenAI / Anthropic / Gemini response parity.
"""
from __future__ import annotations

import math
import random
import unittest
from unittest import mock

import token_carbon as tc

FAKE_DCS = {
    "aws-eu-west-1": {"zoneKey": "IE"},
    "aws-us-east-1": {"zoneKey": "US-MIDA-PJM"},
    "aws-us-west-2": {"zoneKey": "US-NW-PACW"},
    "gcp-europe-west1": {"zoneKey": "BE"},
    "gcp-us-central1": {"zoneKey": "US-MIDW-MISO"},
    "azure-eastus": {"zoneKey": "US-MIDA-PJM"},
    "azure-swedencentral": {"zoneKey": "SE"},
}

ALL_MODELS = sorted(tc.MODELS.keys())
ALL_PROVIDERS = sorted(tc.PROVIDER_ZONES.keys())
ALL_ZONES = sorted(tc.ANNUAL_INTENSITY.keys())
ALL_REGIMES = sorted(tc.SERVING_REGIME_BATCH.keys())
ALL_SPEC_MODES = sorted(tc.SPECULATIVE_MODES)
QUANT_CHOICES = (4, 8, 16)


def _assert_finite_ordered(test: unittest.TestCase, lo: float, mid: float, hi: float, label: str) -> None:
    for name, val in (("low", lo), ("mid", mid), ("high", hi)):
        test.assertTrue(math.isfinite(val), f"{label}.{name} is not finite: {val!r}")
        test.assertGreaterEqual(val, 0.0, f"{label}.{name} is negative: {val!r}")
    eps = max(1e-12, 1e-9 * max(abs(lo), abs(mid), abs(hi)))
    test.assertLessEqual(lo, mid + eps, f"{label}: low {lo} > mid {mid}")
    test.assertLessEqual(mid, hi + eps, f"{label}: mid {mid} > high {hi}")


class TestEnergyInvariants(unittest.TestCase):
    """Randomized physical invariants on low-level token_carbon.energy()."""

    def test_energy_finiteness_non_negativity_and_accounting(self):
        rng = random.Random(20261219)
        for trial in range(120):
            is_moe = rng.random() < 0.5
            total_b = rng.choice([7.0, 8.0, 24.0, 32.0, 70.0, 120.0, 230.0, 405.0, 671.0])
            active_b = round(total_b * rng.uniform(0.05, 0.35), 2) if is_moe else total_b
            q_bits = rng.choice(QUANT_CHOICES)
            batch = rng.choice([1, 2, 8, 16, 64, 256, 4096])
            u_in = rng.choice([0, 1, 50, 500, 4_000, 32_000, 128_000])
            c_in = rng.choice([0, 0, 1_000, 16_000, 100_000])
            out_tok = rng.choice([0, 1, 32, 512, 4_096])
            gen_s = rng.uniform(0.05, 120.0) if (u_in + c_in + out_tok) > 0 else 0.0
            routing = (128, 8, 1.0, 2.0) if (is_moe and rng.random() < 0.7) else None

            e = tc.energy(
                total_b, active_b, out_tok, gen_s, quant_bits=q_bits,
                uncached_in_tokens=u_in, cached_in_tokens=c_in, batch=batch,
                routing=routing,
            )
            with self.subTest(trial=trial, total_b=total_b, active_b=active_b, q=q_bits, batch=batch):
                self.assertGreaterEqual(e.gpus, 1)
                self.assertEqual(e.gpus & (e.gpus - 1), 0, "gpus must be a power of two")
                for attr in ("gpu_wh", "server_wh", "embodied_g", "prefill_wh", "decode_wh", "cache_read_wh"):
                    val = getattr(e, attr)
                    self.assertTrue(math.isfinite(val), f"{attr} not finite: {val}")
                    self.assertGreaterEqual(val, 0.0, f"{attr} negative: {val}")
                self.assertAlmostEqual(e.gpu_wh, e.decode_wh + e.prefill_wh, places=11)
                self.assertLessEqual(e.cache_read_wh, e.prefill_wh + 1e-12)
                if out_tok == 0:
                    self.assertEqual(e.decode_wh, 0.0)
                if u_in == 0 and c_in == 0:
                    self.assertEqual(e.prefill_wh, 0.0)
                    self.assertEqual(e.cache_read_wh, 0.0)

    def test_energy_monotonic_in_output_uncached_cached_and_batch(self):
        rng = random.Random(20260701)
        for trial in range(60):
            model = rng.choice(ALL_MODELS)
            total_b, active_b = tc.MODELS[model]
            l_star, l_kv = tc.model_context_profile(model, total_b, active_b)
            routing = tc.MOE_ROUTING.get(model)
            q_bits = rng.choice(QUANT_CHOICES)
            batch_lo, batch_hi = sorted(rng.sample([1, 4, 8, 16, 64, 256, 1024], 2))
            u1, u2 = sorted(rng.sample([0, 100, 1_000, 8_000, 32_000], 2))
            c1, c2 = sorted(rng.sample([0, 500, 4_000, 32_000, 100_000], 2))
            o1, o2 = sorted(rng.sample([1, 50, 500, 2_000, 8_000], 2))
            kv_b = tc.model_kv_bytes_per_tok(model, total_b, active_b)
            kw = dict(quant_bits=q_bits, l_star=l_star, l_kv=l_kv, routing=routing, kv_bytes_per_tok=kv_b)

            with self.subTest(trial=trial, model=model, q=q_bits):
                # More output tokens => non-decreasing decode and total server energy (with >= gen_time).
                e_o1 = tc.energy(total_b, active_b, o1, 1.0 + o1 * 0.02, uncached_in_tokens=u1, cached_in_tokens=c1, batch=64, **kw)
                e_o2 = tc.energy(total_b, active_b, o2, 1.0 + o2 * 0.02, uncached_in_tokens=u1, cached_in_tokens=c1, batch=64, **kw)
                self.assertGreaterEqual(e_o2.decode_wh, e_o1.decode_wh)
                self.assertGreaterEqual(e_o2.server_wh, e_o1.server_wh)

                # More uncached input tokens => non-decreasing prefill and server energy.
                e_u1 = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c1, batch=64, **kw)
                e_u2 = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u2, cached_in_tokens=c1, batch=64, **kw)
                self.assertGreaterEqual(e_u2.prefill_wh, e_u1.prefill_wh)
                self.assertGreaterEqual(e_u2.server_wh, e_u1.server_wh)

                # More cached context => non-decreasing cache read and server energy.
                e_c1 = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c1, batch=64, **kw)
                e_c2 = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c2, batch=64, **kw)
                self.assertGreaterEqual(e_c2.cache_read_wh, e_c1.cache_read_wh)
                self.assertGreaterEqual(e_c2.server_wh, e_c1.server_wh)

                # Caching part of a prompt never uses more prefill energy than sending all tokens uncached.
                e_cached = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c2, batch=64, **kw)
                e_all_uncached = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1 + c2, cached_in_tokens=0, batch=64, **kw)
                self.assertLessEqual(e_cached.prefill_wh, e_all_uncached.prefill_wh + 1e-12)

                # Higher concurrency batch => non-increasing per-token decode & server energy.
                e_b_lo = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c1, batch=batch_lo, **kw)
                e_b_hi = tc.energy(total_b, active_b, o1, 5.0, uncached_in_tokens=u1, cached_in_tokens=c1, batch=batch_hi, **kw)
                self.assertGreaterEqual(e_b_lo.decode_wh + 1e-12, e_b_hi.decode_wh)
                self.assertGreaterEqual(e_b_lo.server_wh + 1e-12, e_b_hi.server_wh)
                self.assertGreaterEqual(e_b_lo.embodied_g + 1e-12, e_b_hi.embodied_g)

    def test_decode_kernels_monotonic_in_precision_and_size(self):
        rng = random.Random(20260702)
        for _ in range(40):
            p1, p2 = sorted(rng.sample([7.0, 14.0, 27.0, 32.0, 70.0, 120.0, 405.0], 2))
            batch = rng.choice([1, 8, 16, 64, 256])
            # Dense decode J/tok increases with precision (4 <= 8 <= 16) and parameter count (p1 <= p2).
            j4 = tc.dense_decode_j(p1, 4, batch)
            j8 = tc.dense_decode_j(p1, 8, batch)
            j16 = tc.dense_decode_j(p1, 16, batch)
            self.assertLessEqual(j4, j8)
            self.assertLessEqual(j8, j16)
            self.assertLessEqual(tc.dense_decode_j(p1, 8, batch), tc.dense_decode_j(p2, 8, batch))

        # MoE decode kernel monotonic in precision and non-increasing in batch.
        for model, routing in tc.MOE_ROUTING.items():
            if model not in tc.MODELS:
                continue
            tot, act = tc.MODELS[model]
            j4 = tc.moe_decode_j_raw(tot, act, routing, quant_bits=4, batch=64)
            j8 = tc.moe_decode_j_raw(tot, act, routing, quant_bits=8, batch=64)
            j16 = tc.moe_decode_j_raw(tot, act, routing, quant_bits=16, batch=64)
            self.assertLessEqual(j4, j8 + 1e-12, model)
            self.assertLessEqual(j8, j16 + 1e-12, model)
            self.assertGreaterEqual(
                tc.moe_decode_j_raw(tot, act, routing, quant_bits=8, batch=8) + 1e-12,
                tc.moe_decode_j_raw(tot, act, routing, quant_bits=8, batch=256),
                model,
            )


class TestEstimateAndFootprintInvariants(unittest.TestCase):
    """Randomized end-to-end invariants on estimate_it_energy() and footprint()."""

    def test_estimate_it_energy_bands_valid_across_regimes_and_speculative_modes(self):
        rng = random.Random(20260703)
        for trial in range(80):
            model = rng.choice(ALL_MODELS)
            provider = rng.choice([None, *ALL_PROVIDERS])
            total_b, active_b = tc.MODELS[model]
            regime = rng.choice(ALL_REGIMES)
            spec = rng.choice(ALL_SPEC_MODES)
            q_bits = rng.choice(QUANT_CHOICES)
            u_in = rng.choice([0, 64, 1_000, 12_000, 64_000])
            c_in = rng.choice([0, 0, 2_000, 40_000])
            t_out = rng.choice([0, 1, 128, 1_000, 4_000])
            gen_s = rng.uniform(0.1, 60.0) if (u_in + c_in + t_out) > 0 else 0.0

            est = tc.estimate_it_energy(
                model, provider, total_b, active_b,
                t_out, u_in, c_in, gen_s, q_bits, "model_native",
                widen_quant=(q_bits < 16 and rng.random() < 0.5),
                serving_regime=regime, speculative=spec,
            )
            with self.subTest(trial=trial, model=model, provider=provider, regime=regime, spec=spec):
                _assert_finite_ordered(self, est["it_wh_low"], est["it_wh_mid"], est["it_wh_high"], "it_wh")
                _assert_finite_ordered(
                    self, est["embodied_g_low"], est["embodied_g_mid"], est["embodied_g_high"], "embodied_g"
                )
                self.assertIn(est["energy_tier"], (1, 2, 3, 4, 5))
                self.assertGreaterEqual(est["prefill_it_wh"], 0.0)
                self.assertLessEqual(est["prefill_it_wh"], est["it_wh_mid"] + 1e-9)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_footprint_invariants_across_random_requests(self, *_):
        rng = random.Random(20260704)
        for trial in range(75):
            model = rng.choice(ALL_MODELS)
            provider = rng.choice([None, *ALL_PROVIDERS])
            prompt = rng.choice([0, 10, 500, 8_000, 80_000])
            cached = rng.randint(0, prompt) if prompt > 0 and rng.random() < 0.6 else 0
            out = rng.choice([0, 1, 120, 1_500])
            reasoning = rng.randint(0, out) if out > 0 and rng.random() < 0.4 else 0
            gen_ms = rng.uniform(50.0, 25_000.0) if (prompt + out) > 0 else 0.0
            gen = {
                "model": model,
                "provider_name": provider,
                "native_tokens_prompt": prompt,
                "native_tokens_completion": out,
                "native_tokens_cached": cached,
                "native_tokens_reasoning": reasoning,
                "generation_time": gen_ms,
                "latency": gen_ms,
            }
            fp = tc.footprint(gen, offline=True)
            with self.subTest(trial=trial, model=model, provider=provider, prompt=prompt, cached=cached, out=out):
                _assert_finite_ordered(self, fp.energy_wh_low, fp.energy_wh, fp.energy_wh_high, "energy_wh")
                _assert_finite_ordered(self, fp.usage_g_low, fp.usage_g_mid, fp.usage_g_high, "usage_g")
                _assert_finite_ordered(self, fp.pue_band[0], fp.pue, fp.pue_band[2], "pue")
                self.assertTrue(math.isfinite(fp.embodied_g))
                self.assertGreaterEqual(fp.embodied_g, 0.0)
                self.assertEqual(fp.tokens_in_cached + fp.tokens_in_uncached, fp.tokens_in)
                self.assertGreaterEqual(fp.tokens_in_uncached, 0)

                if out > 0:
                    self.assertIsNotNone(fp.g_per_out_token_mid)
                    _assert_finite_ordered(
                        self,
                        fp.g_per_out_token_low,   # type: ignore[arg-type]
                        fp.g_per_out_token_mid,   # type: ignore[arg-type]
                        fp.g_per_out_token_high,  # type: ignore[arg-type]
                        "g_per_out_token",
                    )
                    self.assertAlmostEqual(
                        fp.g_per_out_token_mid, (fp.usage_g_mid + fp.embodied_g) / out, places=10
                    )
                else:
                    self.assertIsNone(fp.g_per_out_token_low)
                    self.assertIsNone(fp.g_per_out_token_mid)
                    self.assertIsNone(fp.g_per_out_token_high)

                if fp.token_split_g:
                    split_sum = sum(fp.token_split_g.values())
                    self.assertAlmostEqual(split_sum, fp.usage_g_mid + fp.embodied_g, places=9)

                for metric, band in fp.g_per_mtok.items():
                    if band is not None:
                        _assert_finite_ordered(self, band[0], band[1], band[2], f"g_per_mtok.{metric}")

                if fp.training is not None:
                    _assert_finite_ordered(
                        self, fp.training["g_low"], fp.training["g_mid"], fp.training["g_high"], "training"
                    )

                for k, score in fp.data_quality.items():
                    self.assertIsInstance(score, int, k)
                    self.assertGreaterEqual(score, 1, k)
                    self.assertLessEqual(score, 5, k)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_pue_and_grid_intensity_linear_scaling_invariants(self, *_):
        rng = random.Random(20260705)
        for trial in range(25):
            model = rng.choice(ALL_MODELS)
            z1, z2 = rng.sample(ALL_ZONES, 2)
            i1 = tc.ANNUAL_INTENSITY[z1]["intensity"]
            i2 = tc.ANNUAL_INTENSITY[z2]["intensity"]
            if i1 <= 0 or i2 <= 0:
                continue
            pue1, pue2 = sorted(rng.sample([1.05, 1.15, 1.25, 1.40, 1.60], 2))
            gen = {
                "model": model,
                "provider_name": "DeepInfra",
                "native_tokens_prompt": 1_200,
                "native_tokens_completion": 400,
                "native_tokens_cached": 200,
                "generation_time": 4_000,
            }
            fp_p1 = tc.footprint(gen, zones=[z1], pue=pue1, offline=True)
            fp_p2 = tc.footprint(gen, zones=[z1], pue=pue2, offline=True)
            fp_z2 = tc.footprint(gen, zones=[z2], pue=pue1, offline=True)
            with self.subTest(trial=trial, model=model, z1=z1, z2=z2, pue1=pue1, pue2=pue2):
                # PUE scales meter energy and operational CO2e linearly; embodied is invariant to PUE.
                self.assertAlmostEqual(fp_p2.energy_wh / fp_p1.energy_wh, pue2 / pue1, places=9)
                self.assertAlmostEqual(fp_p2.usage_g_mid / fp_p1.usage_g_mid, pue2 / pue1, places=9)
                self.assertAlmostEqual(fp_p2.embodied_g, fp_p1.embodied_g, places=12)

                # Grid intensity scales operational CO2e linearly; energy and embodied are invariant to zone.
                self.assertAlmostEqual(fp_z2.energy_wh, fp_p1.energy_wh, places=12)
                self.assertAlmostEqual(fp_z2.embodied_g, fp_p1.embodied_g, places=12)
                self.assertAlmostEqual(fp_z2.usage_g_mid / fp_p1.usage_g_mid, i2 / i1, places=9)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_boundary_and_adversarial_inputs_never_produce_nan_or_inverted_bands(self, *_):
        edge_cases = [
            # All zeros
            {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
             "native_tokens_prompt": 0, "native_tokens_completion": 0, "generation_time": 0},
            # Cached larger than prompt (malformed provider telemetry must clamp cleanly)
            {"model": "deepseek/deepseek-chat-v3", "provider_name": "DeepInfra",
             "native_tokens_prompt": 500, "native_tokens_cached": 9_000, "native_tokens_completion": 100,
             "generation_time": 1_500},
            # Prefill-only cancelled call
            {"model": "qwen/qwen3-coder", "provider_name": "Fireworks",
             "native_tokens_prompt": 25_000, "native_tokens_cached": 20_000, "native_tokens_completion": 0,
             "generation_time": 500},
            # Unknown / unlisted model with explicit user sizing
            {"model": "acme/unlisted-custom-99b", "provider_name": "UnknownHost",
             "native_tokens_prompt": 4_000, "native_tokens_completion": 800, "generation_time": 6_000},
            # Extreme 1M context window (explicit size for closed model)
            {"model": "google/gemini-2.5-pro", "provider_name": "Google",
             "native_tokens_prompt": 1_000_000, "native_tokens_cached": 950_000, "native_tokens_completion": 2_000,
             "generation_time": 30_000},
        ]
        for idx, gen in enumerate(edge_cases):
            kw = (
                {"total_b": 99.0, "active_b": 99.0}
                if gen["model"] not in tc.MODELS
                else {}
            )
            fp = tc.footprint(gen, offline=True, **kw)
            with self.subTest(case=idx, model=gen["model"]):
                _assert_finite_ordered(self, fp.energy_wh_low, fp.energy_wh, fp.energy_wh_high, "energy_wh")
                _assert_finite_ordered(self, fp.usage_g_low, fp.usage_g_mid, fp.usage_g_high, "usage_g")
                self.assertGreaterEqual(fp.tokens_in_uncached, 0)
                self.assertLessEqual(fp.tokens_in_cached, fp.tokens_in)
                self.assertIsInstance(fp.summary(), str)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_sdk_response_adapters_preserve_ordering_and_monotonicity(self, *_):
        # OpenAI, Anthropic, and Gemini response shapes must preserve 0 <= low <= mid <= high
        # and increase monotonically when output tokens grow.
        shapes = [
            ("openai", lambda out: {
                "model": "gpt-5",
                "usage": {"prompt_tokens": 2000, "completion_tokens": out,
                          "prompt_tokens_details": {"cached_tokens": 1000}},
            }),
            ("anthropic", lambda out: {
                "model": "claude-sonnet-4-6",
                "usage": {"input_tokens": 1000, "cache_read_input_tokens": 1000, "output_tokens": out},
            }),
            ("gemini", lambda out: {
                "modelVersion": "gemini-2.5-pro",
                "usageMetadata": {"promptTokenCount": 2000, "cachedContentTokenCount": 1000,
                                  "candidatesTokenCount": out, "thoughtsTokenCount": out // 4},
            }),
        ]
        for label, build in shapes:
            with self.subTest(adapter=label):
                # Closed models require explicit parameter sizes (refuses silent guesswork).
                with self.assertRaises(ValueError):
                    tc.footprint_from_response(build(100), offline=True)
                fp_small = tc.footprint_from_response(build(100), total_b=200, active_b=25, offline=True)
                fp_large = tc.footprint_from_response(build(2_000), total_b=200, active_b=25, offline=True)
                for fp in (fp_small, fp_large):
                    _assert_finite_ordered(self, fp.energy_wh_low, fp.energy_wh, fp.energy_wh_high, f"{label}.energy")
                    _assert_finite_ordered(self, fp.usage_g_low, fp.usage_g_mid, fp.usage_g_high, f"{label}.usage")
                self.assertGreater(fp_large.energy_wh, fp_small.energy_wh)
                self.assertGreater(fp_large.usage_g_mid, fp_small.usage_g_mid)


class TestUncertaintyGridAndValidationInvariants(unittest.TestCase):
    """Mathematical invariants for grid blending, zone weighting, log-RSS, and input guards."""

    def test_blend_zone_intensity_and_weighted_zone_mean_bounds(self):
        rng = random.Random(20260706)
        btm_specs = [None] + [
            tc.provider_btm_spec(p) for p in ALL_PROVIDERS if tc.provider_btm_spec(p) is not None
        ]
        for trial in range(60):
            z = rng.choice(ALL_ZONES)
            ci = float(tc.ANNUAL_INTENSITY[z]["intensity"])
            spec = rng.choice(btm_specs)
            lo, mid, hi = tc.blend_zone_intensity({"zone": z, "carbonIntensity": ci}, spec)
            with self.subTest(trial=trial, zone=z, has_btm=spec is not None):
                _assert_finite_ordered(self, lo, mid, hi, "blend_zone_intensity")
                if spec is None or z not in set(spec.get("zones") or []):
                    self.assertAlmostEqual(lo, ci, places=9)
                    self.assertAlmostEqual(mid, ci, places=9)
                    self.assertAlmostEqual(hi, ci, places=9)

        # Weighted zone mean must always lie within [min(vals), max(vals)].
        for trial in range(40):
            k = rng.randint(1, 8)
            zs = rng.sample(ALL_ZONES, k)
            vals = [float(tc.ANNUAL_INTENSITY[z]["intensity"]) for z in zs]
            provider = rng.choice([None, *ALL_PROVIDERS])
            weights = tc.zone_weights(zs, provider)
            mean, _ = tc.weighted_zone_mean(zs, vals, weights)
            with self.subTest(trial=trial, provider=provider, n=k):
                self.assertTrue(math.isfinite(mean))
                self.assertGreaterEqual(mean, min(vals) - 1e-9)
                self.assertLessEqual(mean, max(vals) + 1e-9)

    def test_log_rss_single_factor_exact_and_monotonic_in_spread(self):
        rng = random.Random(20260707)
        for trial in range(50):
            mid = rng.uniform(0.01, 500.0)
            f_lo = rng.uniform(0.3, 1.0)
            f_hi = rng.uniform(1.0, 3.0)
            lo1, hi1 = tc._combine_log_rss(mid, [(mid * f_lo, mid, mid * f_hi)])
            with self.subTest(trial=trial):
                self.assertAlmostEqual(lo1, mid * f_lo, places=9)
                self.assertAlmostEqual(hi1, mid * f_hi, places=9)
                # Adding a second independent uncertain factor never narrows the band.
                g_lo = rng.uniform(0.5, 0.99)
                g_hi = rng.uniform(1.01, 2.5)
                lo2, hi2 = tc._combine_log_rss(
                    mid, [(mid * f_lo, mid, mid * f_hi), (g_lo, 1.0, g_hi)]
                )
                self.assertLessEqual(lo2, lo1 + 1e-12)
                self.assertGreaterEqual(hi2 + 1e-12, hi1)

    @mock.patch("grid.intensity", return_value=None)
    @mock.patch("grid.data_centers", return_value=FAKE_DCS)
    def test_non_physical_parameters_rejected_with_value_error(self, *_):
        base = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "DeepInfra",
            "native_tokens_prompt": 100,
            "native_tokens_completion": 50,
            "generation_time": 1_000,
        }
        bad_kwargs = [
            {"total_b": 0},
            {"total_b": -8},
            {"total_b": float("nan")},
            {"total_b": 8, "active_b": 16},
            {"pue": 0.95},
            {"pue": float("inf")},
            {"batch": 0},
            {"serving_regime": "nonexistent_regime"},
            {"speculative": "magic_decode"},
        ]
        for kw in bad_kwargs:
            with self.subTest(kwargs=kw):
                with self.assertRaises(ValueError):
                    tc.footprint(base, offline=True, **kw)

        with self.assertRaises(ValueError):
            tc.footprint({**base, "created_at": "not-an-iso-timestamp"}, offline=True)


if __name__ == "__main__":
    unittest.main()
