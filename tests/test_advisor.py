"""Offline tests for advisor.py, quality-floored multi-model routing, and decision settlement."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import advisor
import router


def _ep(provider: str, tag: str, quant: str = "fp8", price_in: float = 0.5e-6, price_out: float = 1.5e-6) -> dict:
    return {
        "provider_name": provider,
        "tag": tag,
        "quantization": quant,
        "status": 0,
        "pricing": {"prompt": str(price_in), "completion": str(price_out)},
        "latency_last_30m": {"p50": 450},
        "throughput_last_30m": {"p50": 70},
        "uptime_last_30m": 99.5,
    }


class AdvisorTests(unittest.TestCase):
    def test_parsers_accept_json_jsonl_and_openrouter_csv(self):
        csv_txt = (
            "generation_id,created_at,model,provider_name,tokens_prompt,tokens_cached,tokens_completion,tokens_reasoning,cost_total\n"
            "g1,2026-12-08T10:00:00Z,deepseek/deepseek-r1:nitro,DeepSeek,8000,0,5500,5000,0.02\n"
            "g2,2026-12-08T10:01:00Z,openai/gpt-5.2,OpenAI,2000,0,500,0,0.03\n"
        )
        rows = advisor.parse_logs_text(csv_txt, fmt="auto")
        self.assertEqual(len(rows), 2)
        rep = advisor.analyze_logs(rows, task="coding", min_quality=0.70, live_grid=False)
        self.assertEqual(rep.n_records, 2)
        self.assertEqual(rep.n_scored, 1)
        self.assertEqual(rep.n_excluded_closed, 1)
        self.assertIn("openai/gpt-5.2", rep.excluded_closed_models)

        jsonl_txt = "\n".join(json.dumps(r) for r in advisor.sample_agentic_logs()[:3])
        self.assertEqual(len(advisor.parse_logs_text(jsonl_txt)), 3)

        wrapped_json = json.dumps({"data": advisor.sample_agentic_logs()[:2]})
        self.assertEqual(len(advisor.parse_logs_text(wrapped_json)), 2)

    def test_absent_cache_count_is_unknown_not_a_miss(self):
        def session(cached):
            rows = []
            for i in range(4):
                r = {"session_id": "s", "created_at": f"2026-12-08T10:0{i}:00Z",
                     "model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "DeepInfra",
                     "native_tokens_prompt": 6000 + 500 * i, "native_tokens_completion": 200}
                if cached is not None:
                    r["native_tokens_cached"] = cached
                rows.append(r)
            return advisor.analyze_logs(rows, task="chat", min_quality=0.0, live_grid=False)

        self.assertTrue(advisor.normalize_record({"native_tokens_cached": 0}).cache_observed)
        self.assertTrue(advisor.normalize_record({"usage": {"prompt_tokens_details": {"cached_tokens": 0}}}).cache_observed)
        self.assertFalse(advisor.normalize_record({"native_tokens_prompt": 10}).cache_observed)

        cold, unknown = session(0), session(None)
        # Both are scored uncached, so the footprint is identical...
        self.assertAlmostEqual(cold.total_g_mid, unknown.total_g_mid, places=9)
        # ...but only observed zeros count as cache misses.
        self.assertIn("prompt_caching", [lv.lever for lv in cold.levers])
        self.assertNotIn("prompt_caching", [lv.lever for lv in unknown.levers])
        self.assertEqual((cold.n_cache_unreported, unknown.n_cache_unreported), (0, 4))
        cache_lv = next(lv for lv in cold.levers if lv.lever == "prompt_caching")
        self.assertAlmostEqual(unknown.cache_unreported_g_mid, cache_lv.saved_g_mid, places=9)
        self.assertLess(unknown.combined_physical_saved_g, cold.combined_physical_saved_g)
        self.assertTrue(any("report no cached-token count" in n for n in unknown.notes))

    def test_demo_ranks_physical_levers_and_waterfall_is_stacking_safe(self):
        rep = advisor.analyze_logs(
            advisor.sample_agentic_logs(),
            task="coding",
            min_quality=0.70,
            reasoning_cap=4000,
            context_cap=16000,
            live_grid=False,
        )
        self.assertEqual(rep.n_scored, 12)
        self.assertGreater(rep.total_g_mid, 0.0)
        busy, _, light = rep.load_scenarios
        self.assertLess(busy["usage_g_high"], light["usage_g_low"])
        text = advisor.format_report(rep)
        self.assertIn("By server load", text)
        swap = next(lv for lv in rep.levers if lv.lever == "model_right_sizing")
        def scored(model, provider):
            return advisor._score_call_variant(advisor.normalize_record(
                {"model": model, "provider_name": provider, "tokens_prompt": 1500, "tokens_completion": 500}))

        small, large = "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.1-405b-instruct"
        self.assertEqual([advisor._confirmed_lower(scored(small, p), scored(large, p)) for p in ("Nebius", "Amazon Bedrock")], [True, False])
        confirmed = swap.details["calls_confirmed_lower"]
        self.assertIn(f"confirms the other model is lower for {confirmed} of {swap.affected_calls} calls", text)
        self.assertEqual(confirmed == 0, swap.saved_g_low == 0)
        self.assertGreaterEqual(rep.total_g_lognormal_mean, rep.total_g_mid)
        self.assertGreater(rep.combined_physical_saved_g, 0.0)
        self.assertLess(rep.combined_physical_saved_pct, 100.0)

        by_key = {lv.lever: lv for lv in rep.levers}
        for key in ("model_right_sizing", "reasoning_budget", "prompt_caching", "context_compaction", "agent_workflow", "batch_flex_tier"):
            self.assertIn(key, by_key)
            self.assertEqual(by_key[key].kind, "physical")
            self.assertGreater(by_key[key].saved_g_mid, 0.0)
            self.assertGreater(by_key[key].saved_energy_wh, 0.0)

        self.assertEqual({k for k, lv in by_key.items() if not lv.in_combined}, {"reasoning_budget", "context_compaction"})
        self.assertEqual(text.count("(not in total)"), 2)

        # Provider switches inside the demo session must be flagged specifically.
        self.assertEqual(by_key["prompt_caching"].details["provider_switch_misses"], 2)
        self.assertGreater(by_key["prompt_caching"].details["provider_switch_g"], 0.0)

        # Sequential session turns not tagged batch_eligible must NOT be auto-flagged as burst batching.
        self.assertEqual(by_key["batch_flex_tier"].affected_calls, 4)

        # Attributional grid shift is clearly separated at the end with 0 Wh physical energy cut.
        self.assertEqual(rep.levers[-1].lever, "provider_routing")
        self.assertEqual(rep.levers[-1].kind, "attributional")
        self.assertEqual(rep.levers[-1].saved_energy_wh, 0.0)

        # Physical levers are sorted descending by saved_g_mid.
        phys = [lv.saved_g_mid for lv in rep.levers if lv.kind == "physical"]
        self.assertEqual(phys, sorted(phys, reverse=True))

        txt = advisor.format_report(rep)
        self.assertIn("stacking-safe physical waterfall", txt)
        self.assertEqual(txt.count(advisor.SHARE_NOTE), 1)
        rep.levers = []
        self.assertNotIn(advisor.SHARE_NOTE, advisor.format_report(rep))  # nothing claimed, nothing to qualify
        self.assertIn("attributional", txt)

    def test_agentic_single_stream_regime_flags_parallelisation_savings(self):
        rep = advisor.analyze_logs(
            advisor.sample_agentic_logs()[:6],
            serving_regime="agentic_single_stream",
            live_grid=False,
        )
        by_key = {lv.lever: lv for lv in rep.levers}
        self.assertIn("agent_workflow", by_key)
        self.assertEqual(by_key["agent_workflow"].affected_calls, 6)
        self.assertIn("single-stream", by_key["agent_workflow"].summary)


class QualityRoutingAndSettlementTests(unittest.TestCase):
    def test_rank_models_by_quality_picks_pareto_winner_and_evaluates_cascade(self):
        fake_eps = {
            "deepseek/deepseek-r1": [_ep("DeepSeek", "deepseek", "fp8", 0.55e-6, 2.19e-6)],
            "minimax/minimax-m2.5": [_ep("Nebius", "nebius", "fp8", 0.15e-6, 0.45e-6)],
            "z-ai/glm-5": [_ep("Nebius", "nebius", "fp8", 0.40e-6, 1.20e-6)],
            "meta-llama/llama-3.1-8b-instruct": [_ep("Nebius", "nebius", "fp8", 0.05e-6, 0.08e-6)],
        }
        with mock.patch.object(router.tc, "grid_intensity", side_effect=lambda z, at=None: {
            "zone": z, "carbonIntensity": 415.0, "basis": "lifecycle", "source": "mock"
        }):
            res = router.rank_models_by_quality(
                list(fake_eps.keys()),
                task="coding",
                min_quality=0.70,
                endpoints_by_model=fake_eps,
                baseline_model="deepseek/deepseek-r1",
                # R1 has no coding score of its own (audit 5): supply one as a user evaluation.
                quality_scores={"deepseek/deepseek-r1": 0.70},
                prompt_tokens=4000,
                output_tokens=1500,
                strategy="mid",
            )
        self.assertFalse(res["quality_fallback"])
        self.assertEqual(res["routes"][0].model, "minimax/minimax-m2.5")
        self.assertTrue(res["routes"][0].meets_quality_floor)
        # 8B is below 0.70 coding quality floor so it must be ranked after feasible models.
        llama_r = next(r for r in res["routes"] if r.model == "meta-llama/llama-3.1-8b-instruct")
        self.assertFalse(llama_r.meets_quality_floor)
        self.assertGreater(res["routes"][0].physical_saved_pct_vs_baseline, 50.0)
        self.assertIsNotNone(res["cascade"])
        txt = router.format_quality_table(res)
        self.assertIn("minimax/minimax-m2.5", txt)
        self.assertIn("Cascade check", txt)

    def test_decision_logging_and_historical_settlement_laspeyres_identity(self):
        fake_eps = {
            "deepseek/deepseek-r1": [_ep("DeepSeek", "deepseek", "fp8")],
            "minimax/minimax-m2.5": [_ep("Nebius", "nebius", "fp8")],
        }
        # Dispatch-time grids: DeepSeek CN ~525, Nebius FI ~57.5
        def _dispatch_grid(z, at=None):
            val = 57.5 if z == "FI" else 525.0
            return {"zone": z, "carbonIntensity": val, "basis": "lifecycle", "source": "mock-dispatch"}

        with mock.patch.object(router.tc, "grid_intensity", side_effect=_dispatch_grid):
            res = router.rank_models_by_quality(
                ["deepseek/deepseek-r1", "minimax/minimax-m2.5"],
                task="coding",
                min_quality=0.70,
                endpoints_by_model=fake_eps,
                baseline_model="deepseek/deepseek-r1",
                quality_scores={"deepseek/deepseek-r1": 0.70},
                prompt_tokens=3000,
                output_tokens=1000,
                strategy="mid",
            )
        chosen_r = res["routes"][0]
        base_r = next(r for r in res["routes"] if r.model == "deepseek/deepseek-r1")

        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "decisions.jsonl"
            rec = router.log_decision(
                ledger,
                chosen_r.endpoint,
                baseline=base_r.endpoint,
                at_iso="2026-12-08T12:00:00Z",
                prompt_tokens=3000,
                output_tokens=1000,
                task="coding",
                chosen_quality=chosen_r.quality_score,
                baseline_quality=base_r.quality_score,
            )
            # Exact identity at dispatch: total == physical + attributional
            dd = rec["dispatch_delta"]
            self.assertAlmostEqual(
                dd["total_carbon_delta_g"],
                dd["physical_carbon_saved_g"] + dd["attributional_grid_shift_g"],
                places=5,
            )
            self.assertGreater(dd["physical_energy_saved_wh"], 0.0)
            self.assertGreater(dd["physical_carbon_saved_g"], 0.0)

            # Settle against slightly different realised historical grids (FI rose to 90, CN fell to 480).
            def _settled_grid(z, at=None):
                val = 90.0 if z == "FI" else 480.0
                return {"zone": z, "carbonIntensity": val, "basis": "lifecycle", "source": "entsoe-historical"}

            with mock.patch.object(router.tc, "grid_intensity", side_effect=_settled_grid):
                srep = router.settle_decisions(ledger, live_grid=True)

            self.assertEqual(srep["n_decisions"], 1)
            self.assertEqual(srep["n_settled_live"], 1)
            self.assertEqual(srep["live_zone_share"], 1.0)
            # Exact identity after settlement: settled_total == settled_physical + settled_attributional
            self.assertAlmostEqual(
                srep["settled_total_delta_g"],
                srep["settled_physical_saved_g"] + srep["settled_attributional_grid_g"],
                places=5,
            )
            # Physical Wh saved is invariant to grid changes!
            self.assertAlmostEqual(
                srep["settled_physical_saved_wh"],
                dd["physical_energy_saved_wh"],
                places=5,
            )
            out = router.format_settlement(srep)
            self.assertIn("Physical load difference", out)
            self.assertIn("forecast replay", out)
            self.assertIn("Attributional grid shift", out)


class AvoidableCallTests(unittest.TestCase):
    M = "deepseek/deepseek-chat"

    def _rec(self, i, **kw):
        r = {"id": f"g{i}", "created_at": f"2026-12-08T10:{i:02d}:00Z", "model": self.M, "provider_name": "DeepInfra",
             "tokens_prompt": 3000, "tokens_completion": 400, "tokens_cached": 0, "cost_total": 0.01}
        r.update(kw)
        return r

    def _lever(self, rep):
        return next((l for l in rep.levers if l.lever == "avoidable_calls"), None)

    def test_exact_repeats_are_counted_after_the_first_success(self):
        msgs = [{"role": "user", "content": "summarise this"}]
        rows = [self._rec(0, messages=msgs), self._rec(1, messages=msgs), self._rec(2, messages=msgs),
                self._rec(3, messages=[{"role": "user", "content": "something else"}])]
        rep = advisor.analyze_logs(rows, task="chat", live_grid=False)
        lv = self._lever(rep)
        self.assertEqual(lv.details["repeat_calls"], [1, 2])
        self.assertEqual(lv.affected_calls, 2)
        self.assertAlmostEqual(lv.saved_usd, 0.02)
        self.assertEqual(lv.details["calls_with_prompt_hash"], 4)

    def test_a_failed_first_call_is_not_the_original(self):
        rows = [self._rec(0, prompt_hash="h", error={"code": 502}), self._rec(1, prompt_hash="h"),
                self._rec(2, prompt_hash="h")]
        lv = self._lever(advisor.analyze_logs(rows, task="chat", live_grid=False))
        self.assertEqual(lv.details["repeat_calls"], [2])

    def test_cap_and_compaction_are_shown_but_not_added_up(self):
        """Both could cost accuracy or energy we don't count (arXiv:2611.03330, arXiv:2612.05657)."""
        rows = [self._rec(i, session_id="s", native_tokens_prompt=60000, native_tokens_cached=54000,
                          native_tokens_completion=9000, native_tokens_reasoning=8000) for i in range(3)]
        rep = advisor.analyze_logs(rows, task="coding", min_quality=1.0, live_grid=False)
        shown = {lv.lever: lv for lv in rep.levers if lv.kind == "physical"}
        self.assertEqual(set(shown), {"reasoning_budget", "context_compaction"})
        self.assertGreater(shown["reasoning_budget"].saved_g_mid, 0)
        self.assertEqual(rep.combined_physical_saved_g, 0.0)
        self.assertIn("14-15%", shown["reasoning_budget"].recommendation)

    def test_same_prompt_on_another_model_is_not_a_repeat(self):
        rows = [self._rec(0, prompt_hash="h"), self._rec(1, prompt_hash="h", model="openai/gpt-oss-120b")]
        rep = advisor.analyze_logs(rows, task="chat", live_grid=False)
        self.assertEqual(rep.n_scored, 2)
        self.assertIsNone(self._lever(rep))

    def test_turns_after_acceptance_are_avoidable(self):
        rows = [self._rec(i, session_id="s1", accepted=(i == 2)) for i in range(5)]
        rows += [self._rec(10 + i, session_id="s2", accepted=False) for i in range(3)]
        rep = advisor.analyze_logs(rows, task="coding", live_grid=False)
        lv = self._lever(rep)
        self.assertEqual(lv.details["post_acceptance_calls"], [3, 4])
        self.assertEqual(lv.details["sessions_with_acceptance"], 2)
        self.assertGreater(lv.saved_g_mid, 0)
        self.assertGreaterEqual(rep.combined_physical_saved_g, lv.saved_g_mid - 1e-9)

    def test_logs_without_evidence_say_so(self):
        rep = advisor.analyze_logs([self._rec(0), self._rec(1)], task="chat", live_grid=False)
        self.assertIsNone(self._lever(rep))
        self.assertTrue(any("Avoidable calls not checked" in n for n in rep.notes))


if __name__ == "__main__":
    unittest.main()
