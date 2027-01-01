"""Regression tests for the repository audit of 8ce09f0 / de0a1c2 (reports/Repository audit 8ce09f0.md)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import grid
import router
import token_carbon as tc


def _ep(provider, tag, latency=450.0, uptime=99.5, quant="fp8"):
    return {
        "provider_name": provider, "tag": tag, "quantization": quant, "status": 0,
        "pricing": {"prompt": "0.0000005", "completion": "0.0000015"},
        "latency_last_30m": {"p50": latency}, "throughput_last_30m": {"p50": 70},
        "uptime_last_30m": uptime,
    }


def _flat_grid(z, at=None):
    return {"zone": z, "carbonIntensity": 400.0, "basis": "lifecycle", "source": "mock"}


class InputLengthContinuityTests(unittest.TestCase):
    """Finding 1: one extra input token must not switch benchmark curves."""

    def _wh(self, model, prompt, hardware):
        total, active = tc.MODELS[model]
        bits = tc.QUANT_TO_BITS[tc.MODEL_NATIVE_QUANT[model]]
        return tc.estimate_it_energy(model, None, total, active, 1000, prompt, 0, 30, bits,
                                     "model_native", False, hardware=hardware)["it_wh_mid"]

    def test_no_jump_and_no_saving_from_padding(self):
        for model in ("moonshotai/kimi-k2.5", "minimax/minimax-m2.5", "openai/gpt-oss-120b"):
            for hw in ("b200", "h200"):
                prev = None
                for n in (500, 1000, 2000, 3999, 4000, 4001, 6000, 8000, 12000):
                    wh = self._wh(model, n, hw)
                    if prev is not None:
                        self.assertGreaterEqual(wh, prev * 0.999, (model, hw, n))
                    prev = wh
                a, b = self._wh(model, 3999, hw), self._wh(model, 4000, hw)
                self.assertLess(abs(b - a) / a, 0.01, (model, hw))



class RouterAuditTests(unittest.TestCase):
    def test_latency_limit_applies_across_models(self):
        """Finding 2: a 5,000 ms route must not outrank a 100 ms route under a 500 ms limit."""
        eps = {
            "meta-llama/llama-3.1-8b-instruct": [_ep("Nebius", "nebius", latency=5000.0)],
            "meta-llama/llama-3.1-405b-instruct": [_ep("Nebius", "nebius", latency=100.0)],
        }
        with mock.patch.object(router.tc, "grid_intensity", side_effect=_flat_grid):
            res = router.rank_models_by_quality(
                list(eps), task="coding", min_quality=0.5, endpoints_by_model=eps,
                quality_scores={m: 0.8 for m in eps}, max_latency_ms=500, strategy="mid",
            )
        self.assertEqual(res["routes"][0].model, "meta-llama/llama-3.1-405b-instruct")
        self.assertFalse(res["slo_fallback"])

    def test_invalid_baseline_reports_unavailable(self):
        """Finding 19."""
        eps = {"meta-llama/llama-3.1-8b-instruct": [_ep("Nebius", "nebius")]}
        with mock.patch.object(router.tc, "grid_intensity", side_effect=_flat_grid):
            res = router.rank_models_by_quality(
                list(eps), task="coding", min_quality=0.1, endpoints_by_model=eps,
                quality_scores={m: 0.8 for m in eps}, baseline_model="no/such-model",
            )
        self.assertEqual(res["baseline_source"], "unavailable")
        self.assertIsNone(res["routes"][0].physical_saved_g_vs_baseline)

    def test_quality_scores_validated(self):
        """Finding 26."""
        with self.assertRaises(ValueError):
            router.rank_models_by_quality(["meta-llama/llama-3.1-8b-instruct"], quality_scores={
                "meta-llama/llama-3.1-8b-instruct": 80}, endpoints_by_model={})
        eps = {"meta-llama/llama-3.1-8b-instruct": [_ep("Nebius", "nebius")]}
        with mock.patch.object(router.tc, "grid_intensity", side_effect=_flat_grid):
            res = router.rank_models_by_quality(
                list(eps), task="coding", endpoints_by_model=eps,
                quality_scores={"meta-llama/llama-3.1-8b-instruct": 0.0},
            )
        self.assertEqual(res["routes"], [])

    def test_other_model_does_not_inherit_cache(self):
        """Finding 16."""
        eps = {
            "meta-llama/llama-3.1-8b-instruct": [_ep("Nebius", "nebius")],
            "meta-llama/llama-3.3-70b-instruct": [_ep("Nebius", "nebius")],
        }
        with mock.patch.object(router.tc, "grid_intensity", side_effect=_flat_grid):
            res = router.rank_models_by_quality(
                list(eps), task="coding", min_quality=0.1, endpoints_by_model=eps,
                quality_scores={m: 0.8 for m in eps}, prompt_tokens=4000, cached_tokens=3500,
                current_provider="nebius", current_model="meta-llama/llama-3.3-70b-instruct",
            )
        by = {r.model: r.endpoint for r in res["routes"]}
        self.assertTrue(by["meta-llama/llama-3.3-70b-instruct"].cache_warm)
        self.assertIsNone(by["meta-llama/llama-3.1-8b-instruct"].cache_switch_penalty_g)

    def test_uptime_observation_is_percent(self):
        """Finding 18: 0.9% observed uptime fails a 50% requirement."""
        s = router.EndpointScore(provider_name="x", tag="x", quantization=None, uptime_30m=0.9)
        ok, _, _ = router._evaluate_feasibility(s, min_uptime=50)
        self.assertFalse(ok)

    def test_tie_set_two_sided_and_singleton(self):
        """Findings 24 and 25."""
        mk = lambda tag, c: router.EndpointScore(
            provider_name=tag, tag=tag, quantization=None, carbon_g_low=c * 0.9, carbon_g_mid=c,
            carbon_g_high=c * 1.1, hardware_class="h100")
        one = router.confidence_tie_set([mk("a", 1.0)])
        self.assertTrue(one["single_candidate"])
        self.assertIsNone(one["min_prob_lower"])
        res = router.confidence_tie_set([mk("a", 3.0), mk("b", 1.0)])
        self.assertEqual(res["defeated_by"], ["b"])
        self.assertEqual(res["tie_tags"], ["a"])

    def test_settlement_identical_grid_no_drift_and_unknown_energy_skipped(self):
        """Findings 6, 7 and 8."""
        chosen = router.EndpointScore(provider_name="OpenAI", tag="openai", quantization=None,
                                      zones=[{"zone": "US-MIDA-PJM"}, {"zone": "US-TEX-ERCO"}],
                                      energy_wh_mid=1.0, intensity_mid=0.0)
        with mock.patch.object(router.tc, "grid_intensity", side_effect=lambda z, at=None: {
                "zone": z, "carbonIntensity": 400.0 if "PJM" in z else 300.0, "basis": "lifecycle",
                "source": "mock"}), \
             mock.patch.object(router.tc, "provider_btm_spec", return_value=None):
            chosen.intensity_mid = 350.0
            with tempfile.TemporaryDirectory() as td:
                led = Path(td) / "l.jsonl"
                router.log_decision(led, chosen, at_iso="2026-12-01T00:00:00Z")
                unknown = router.EndpointScore(provider_name="x", tag="x", quantization=None,
                                               zones=[{"zone": "SE-SE3"}], energy_wh_mid=None)
                router.log_decision(led, unknown, at_iso="2026-12-01T00:00:00Z")
                rep = router.settle_decisions(led, live_grid=True)
        self.assertEqual(rep["forecast_drift_g"], 0.0)
        self.assertEqual(rep["n_unsettleable"], 1)
        self.assertEqual(rep["claim_basis"], "forecast_replay")
        self.assertIn("forecast replay", router.format_settlement(rep))


class GasBlendTests(unittest.TestCase):
    def test_four_corners(self):
        """Finding 27: grid 800, share 0-0.5, factor 490-700 has minimum 645."""
        spec = {"zones": ["Z"], "ef_lifecycle": (490.0, 600.0, 700.0), "ef_direct": (490.0, 600.0, 700.0)}
        with mock.patch.object(tc, "_dated_btm_f_range", return_value=(0.0, 0.5)):
            lo, _, hi = tc.blend_zone_intensity({"zone": "Z", "carbonIntensity": 800.0, "basis": "lifecycle"}, spec)
        self.assertAlmostEqual(lo, 645.0)
        self.assertAlmostEqual(hi, 800.0)



FAKE_DCS = {"aws-eu-west-1": {"zoneKey": "IE"}, "aws-us-east-1": {"zoneKey": "US-MIDA-PJM"},
            "gcp-europe-west1": {"zoneKey": "BE"}}


@mock.patch("grid.intensity", return_value=None)
@mock.patch("grid.data_centers", return_value=FAKE_DCS)
class FootprintAuditTests(unittest.TestCase):
    BASE = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "generation_time": 20000}

    def test_zero_output_has_no_per_output_metric(self, *_):
        """Finding 33."""
        fp = tc.footprint({**self.BASE, "native_tokens_prompt": 2000, "native_tokens_completion": 0})
        self.assertIsNone(fp.g_per_out_token_mid)
        self.assertIn("no output tokens", fp.summary())

    def test_cached_capped_and_usage_fallbacks(self, *_):
        """Findings 34 and 62."""
        fp = tc.footprint({**self.BASE, "native_tokens_prompt": 100, "native_tokens_cached": 200,
                           "native_tokens_completion": 100})
        self.assertEqual(fp.tokens_in_cached, 100)
        usage = {"prompt_tokens": 100, "completion_tokens": 100,
                 "completion_tokens_details": {"reasoning_tokens": 80}}
        fp2 = tc.footprint(dict(self.BASE), usage=usage)
        self.assertEqual(fp2.tokens_out, 100)
        self.assertEqual(fp2.tokens_reasoning, 80)
        self.assertGreater(fp2.token_split_g["reasoning"], 0)

    def test_tpu_note_has_no_uplift(self, *_):
        """Finding 64: an all-in TPU LCA gets no infrastructure uplift, and the note says so."""
        fp = tc.footprint({"model": "openai/gpt-oss-120b", "provider_name": "Google", "native_tokens_prompt": 1500,
                           "native_tokens_completion": 500, "generation_time": 12000},
                          endpoint_tag="google-vertex/europe", hardware="tpu_v6e")
        self.assertEqual(fp.provenance["embodied_infra_kg"], 0)
        note = " ".join(fp.notes)
        self.assertIn("no infrastructure uplift", note)
        self.assertIn(f"{fp.provenance['embodied_lifetime_years']:g}-year life", note)


class ChatWrapperTests(unittest.TestCase):
    def test_rejects_before_dispatch(self):
        """Findings 35 and 36: nothing is sent when the call could not be estimated or parsed."""
        c = tc.CarbonOpenRouter.__new__(tc.CarbonOpenRouter)
        c.key, c.pue = "x", None
        with mock.patch.object(tc, "_http") as http:
            with self.assertRaises(ValueError):
                c.chat("meta-llama/llama-3.1-8b-instruct", [], stream=True)
            with self.assertRaises(ValueError):
                c.chat("meta-llama/llama-3.1-8b-instruct", [], hardware="h1000")
            with self.assertRaises(ValueError):
                c.chat("openai/gpt-5", [])
            http.assert_not_called()



class GridAuditTests(unittest.TestCase):
    def setUp(self):
        grid._mem.clear()

    def test_zero_direct_reading_is_a_record(self):
        """Finding 29."""
        with mock.patch.object(grid, "_CODES", {"eia": {"Z": "BA"}}), \
             mock.patch.object(grid, "secret", return_value="k"), \
             mock.patch.object(grid, "_get", return_value=json.dumps({"response": {"data": [
                 {"period": "2026-12-01T10", "fueltype": "WAT", "value": 100.0}]}}).encode()), \
             mock.patch.object(grid, "_mix_to_intensity", return_value=0.0):
            rec = grid._eia("Z", grid._parse_at("2026-12-01T11:00Z"), False, "direct")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["carbonIntensity"], 0.0)

    def test_historical_reads_keyed_to_the_minute(self):
        """Finding 30: a 10:01 request is not served the 10:14 observation."""
        calls = []

        def fake(zone, t, live, basis):
            calls.append(t)
            return {"carbonIntensity": 100.0 + t.minute, "datetime": t.isoformat(), "source": "x"}

        with mock.patch.object(grid, "_electricitymaps", side_effect=fake):
            a = grid.intensity("Z", "2026-12-01T10:14:00Z")
            b = grid.intensity("Z", "2026-12-01T10:01:00Z")
        self.assertNotEqual(a["carbonIntensity"], b["carbonIntensity"])
        self.assertEqual(len(calls), 2)

    def test_bad_download_keeps_good_cache(self):
        """Finding 32."""
        with tempfile.TemporaryDirectory() as td, mock.patch.object(grid, "CACHE", Path(td)):
            f = Path(td) / "data_centers.json"
            f.write_text(json.dumps({"aws-eu-west-1": {"zoneKey": "IE"}}))
            import os
            os.utime(f, (0, 0))   # stale
            with mock.patch.object(grid, "_get", return_value=b'{"truncated'):
                self.assertEqual(grid.data_centers()["aws-eu-west-1"]["zoneKey"], "IE")
            self.assertEqual(json.loads(f.read_text())["aws-eu-west-1"]["zoneKey"], "IE")
            with mock.patch.object(grid, "_get") as net:
                grid.data_centers(offline=True)
                net.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class StudyConsistencyTests(unittest.TestCase):
    """Finding 4: the site, the report and the advisor read one result."""

    def test_report_and_site_use_pareto_results(self):
        root = Path(__file__).resolve().parents[1]
        pr = json.loads((root / "data" / "pareto_results.json").read_text())
        report = (root / "reports" / "Performance vs CO2e Pareto.md").read_text()
        for key, d in pr["models"].items():
            if d.get("pjm") is not None:
                self.assertIn(f"**{d['pjm']:.2f}**", report, key)
        html = (root / "docs" / "calculator.html").read_text() + (root / "docs" / "estimator.js").read_text()
        self.assertIn("const PARETO_NUM=", html)
        self.assertNotIn("pjm:13.05", html)
        import advisor
        self.assertEqual(advisor.QUALITY_BENCHMARKS["minimax/minimax-m2.5"]["swebench_g_per_solved_pjm"],
                         pr["models"]["minimax-m2.5"]["pjm"])

    def test_zero_solves_and_empty_sample(self):
        """Finding 55."""
        from scripts import pareto_study as ps
        ow = {"turns": [[1000, 0, 100, 0]], "resolved": False, "has_cache_telemetry": True, "providers": {}}
        cl = {"prompt_tokens": 1000, "cached_tokens": 0, "output_tokens": 100, "reasoning_tokens": 0,
              "n_turns": 1, "resolved": False}
        ds = {"_meta": {"n_sample": 1}, "sample_ids": ["i1"],
              "models": {s["key"]: {"instances": {"i1": dict(ow if s["open_weight"] else cl)}, "resolved_500_pct": 50.0}
                         for s in ps.MODEL_SPECS}}
        res = ps.analyze(ds, n_boot=5)
        row = next(r for r in res["models"] if r["open_weight"])
        self.assertIsNone(row["std_pjm_g_per_solved"])
        ds["models"][row["key"]]["instances"] = {}
        with self.assertRaises(ValueError):
            ps.analyze(ds, n_boot=5)


class AdvisorAuditTests(unittest.TestCase):
    def test_combined_total_keeps_trimmed_tail(self):
        """Finding 9: the combined physical saving includes the tail-trimming lever."""
        import advisor
        recs = [{"session_id": "s", "model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
                 "native_tokens_prompt": 100 + 10 * t, "native_tokens_completion": 100,
                 "created_at": f"2026-12-01T10:{t:02d}:00Z"} for t in range(12)]
        rep = advisor.analyze_logs(recs, min_quality=1.0)
        ag = next(lv for lv in rep.levers if lv.lever == "agent_workflow")
        self.assertGreaterEqual(rep.combined_physical_saved_pct, ag.saved_pct - 0.1)

    def test_no_invented_sessions(self):
        """Finding 10: untagged same-model calls are not a session with a shared prefix."""
        import advisor
        recs = [{"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
                 "native_tokens_prompt": 2000, "native_tokens_completion": 100,
                 "created_at": f"2026-12-01T10:0{t}:00Z"} for t in range(2)]
        rep = advisor.analyze_logs(recs)
        self.assertFalse(any(lv.lever == "prompt_caching" for lv in rep.levers))

    def test_parsing_envelope_timestamps_and_cost(self):
        """Findings 13, 48 and 49."""
        import advisor
        rows = advisor.parse_logs_text(json.dumps({"data": {"model": "x/y", "tokens_prompt": 5}}))
        self.assertEqual(rows, [{"model": "x/y", "tokens_prompt": 5}])
        a = advisor.normalize_record({"model": "m", "created_at": "2026-12-01T10:00:00"})
        b = advisor.normalize_record({"model": "m", "created_at": "2026-12-01T10:00:00Z"})
        self.assertEqual(a.timestamp_s, b.timestamp_s)
        c = advisor.normalize_record({"model": "m", "created_at": "1764583200"})
        self.assertTrue(c.created_at.endswith("+00:00"))
        d = advisor.normalize_record({"model": "m", "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01}})
        self.assertEqual(d.cost_usd, 0.01)
