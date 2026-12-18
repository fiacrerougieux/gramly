"""Settlement re-estimates energy from what was executed and reports per accepted result."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import router

SMALL = "meta-llama/llama-3.1-8b-instruct"
LARGE = "meta-llama/llama-3.3-70b-instruct"


def _ep(provider: str, tag: str, model: str) -> router.EndpointScore:
    s = router.score_endpoint({"provider_name": provider, "tag": tag, "quantization": "fp8"},
                              "2026-12-01T00:00:00Z", model=model,
                              prompt_tokens=2000, output_tokens=500)
    assert s is not None and s.energy_wh_mid is not None
    return s


@mock.patch("grid.intensity", return_value=None)
class SettlementTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.led = Path(self._td.name) / "l.jsonl"

    def tearDown(self):
        self._td.cleanup()

    def _log(self, chosen, baseline, ts="2026-12-01T00:00:00Z", **kw):
        return router.log_decision(self.led, chosen, baseline=baseline, at_iso=ts,
                                   prompt_tokens=2000, output_tokens=500, **kw)

    def test_benchmark_credentials_are_scoped_to_the_service(self, *_):
        with mock.patch.object(router.tc, "secret") as secret:
            with self.assertRaises(ValueError):
                router.fetch_openrouter_benchmarks("https://example.invalid")
            secret.assert_not_called()

    def test_free_dispatch_preserves_request_on_estimation_failure(self, *_):
        ep = _ep("DeepInfra", "deepinfra/fp8", SMALL + ":free")
        client = mock.Mock()
        response = {"id": "r1", "choices": [{"finish_reason": "stop"}]}
        client.chat.side_effect = router.tc.FootprintError("unavailable", response)
        resp, execution = router.dispatch_decision(ep, "hello", max_tokens=3, client=client)
        self.assertEqual(client.chat.call_args.args[0], SMALL + ":free")
        self.assertEqual(client.chat.call_count, 1)
        self.assertEqual(execution["request_id"], "r1")
        self.assertIs(resp, response)

    def test_failed_zero_usage_and_invalid_meters(self, *_):
        ep = _ep("DeepInfra", "deepinfra/fp8", SMALL)
        self._log(ep, ep, execution={"request_id": "r", "success": False, "prompt_tokens": 0, "completion_tokens": 0})
        row = router.settle_decisions(self.led, live_grid=False)["decisions"][0]
        self.assertEqual(row["settled_chosen_wh"], 0)
        for bad in ("NaN", "Infinity", "-Infinity"):
            self.assertFalse(router._meter_reading({"metered_energy_wh": bad}, 1.1)["used"])
        with self.assertRaises(ValueError):
            self._log(ep, ep, metric="per_resolved")

    def test_same_tokens_reproduce_dispatch_energy(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        self._log(small, large, execution={"request_id": "r1", "success": True,
                                           "prompt_tokens": 2000, "completion_tokens": 500})
        rep = router.settle_decisions(self.led, live_grid=False)
        row = rep["decisions"][0]
        self.assertEqual(row["energy_basis"], "modelled_observed")
        self.assertAlmostEqual(row["settled_chosen_wh"], row["dispatch_chosen_wh"], places=9)
        self.assertAlmostEqual(rep["settled_chosen_g"], rep["dispatch_chosen_g"], places=6)

    def test_longer_output_than_forecast_raises_settled_energy(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        self._log(small, large, execution={"request_id": "r1", "success": True,
                                           "prompt_tokens": 2000, "completion_tokens": 4000})
        rep = router.settle_decisions(self.led, live_grid=False)
        row = rep["decisions"][0]
        self.assertGreater(row["settled_chosen_wh"], 2 * row["dispatch_chosen_wh"])
        self.assertGreater(rep["forecast_drift_pct"], 100.0)
        # The baseline is re-estimated for the same observed tokens, so the comparison stays like for like.
        self.assertGreater(rep["settled_baseline_g"], rep["dispatch_baseline_g"])

    def test_fallback_provider_is_charged_not_the_chosen_one(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        self._log(small, large, execution={"request_id": "r1", "success": True, "provider_name": "Together",
                                           "tag": "together/fp8", "prompt_tokens": 2000, "completion_tokens": 500})
        rep = router.settle_decisions(self.led, live_grid=False)
        row = rep["decisions"][0]
        self.assertEqual(row["chosen_tag"], "deepinfra/fp8")
        self.assertEqual(row["served_tag"], "together/fp8")

    def test_attempts_grouped_into_tasks_per_accepted_result(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        obs = {"prompt_tokens": 2000, "completion_tokens": 500}
        # Task A: two failed attempts, then accepted. Task B: API success but failed the acceptance check.
        self._log(small, large, task_id="A", execution={"request_id": "a1", "success": False, **obs})
        self._log(small, large, task_id="A", execution={"request_id": "a2", "success": True, "accepted": False, **obs})
        self._log(small, large, task_id="A", execution={"request_id": "a3", "success": True, "accepted": True, **obs})
        self._log(small, large, task_id="B", execution={"request_id": "b1", "success": True, "accepted": False, **obs})
        # A forecast-only decision is not an attempt.
        self._log(small, large)
        rep = router.settle_decisions(self.led, live_grid=False)
        oc = rep["outcomes"]
        per_call = rep["decisions"][0]["attempt_wh"]
        self.assertEqual(rep["n_dispatched"], 4)
        self.assertEqual((oc["n_tasks"], oc["n_accepted"]), (2, 1))
        self.assertAlmostEqual(oc["attempts_per_task"], 2.0)
        self.assertAlmostEqual(oc["wh_per_accepted"], 4 * per_call, places=5)
        self.assertEqual(oc["baseline_basis"], "counterfactual: one attempt per task, all accepted, over the checked tasks")
        # Four small-model calls per accepted result can cost more than one large-model call.
        self.assertIsNotNone(oc["wh_saved_per_accepted_pct"])

    def test_nothing_accepted_reports_totals_but_no_per_result_figure(self, *_):
        small = _ep("DeepInfra", "deepinfra/fp8", SMALL)
        self._log(small, None, task_id="A", execution={"request_id": "a1", "success": False,
                                                       "prompt_tokens": 100, "completion_tokens": 10})
        rep = router.settle_decisions(self.led, live_grid=False)
        oc = rep["outcomes"]
        self.assertIsNone(oc["wh_per_accepted"])
        self.assertGreater(oc["total_wh"], 0.0)
        self.assertIn("n/a (nothing accepted)", router.format_settlement(rep))

    def test_cached_count_absent_is_not_reported_not_zero(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        obs = {"success": True, "prompt_tokens": 2000, "completion_tokens": 500}
        self._log(small, large, cached_tokens=1500, execution={"request_id": "r0", "cached_tokens": 0, **obs})
        self._log(small, large, cached_tokens=1500, execution={"request_id": "r1", **obs})
        self._log(small, large, execution={"request_id": "r2", **obs})
        rep = router.settle_decisions(self.led, live_grid=False)
        rows = rep["decisions"]
        self.assertEqual([r["cache_tokens"] for r in rows], ["observed", "not_reported", "not_reported"])
        # Settled as uncached either way, so the observed zero and the unknown agree on energy.
        self.assertAlmostEqual(rows[0]["attempt_wh"], rows[1]["attempt_wh"], places=9)
        self.assertIsNone(rows[0]["cache_alternative"])
        alt = rows[1]["cache_alternative"]
        self.assertEqual(alt["cached_tokens"], 1500)
        self.assertLess(alt["chosen_wh"], rows[1]["attempt_wh"])
        self.assertIsNone(rows[2]["cache_alternative"])  # nothing assumed at dispatch to compare with
        cu = rep["energy_basis"]["cache_not_reported"]
        self.assertEqual((cu["n"], cu["n_with_dispatch_cache"]), (2, 1))
        self.assertLess(cu["chosen_wh_dispatch_cache"], cu["chosen_wh_uncached"])
        self.assertIn("Cache use not reported   : 2 attempts", router.format_settlement(rep))

    def _metered(self, rid: str, reading: float | None = 0.5, **meter):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        if reading is not None:
            meter["metered_energy_wh"] = reading
        self._log(small, large, execution={"request_id": rid, "success": True, "prompt_tokens": 2000,
                                           "completion_tokens": 500, **meter})

    def test_meter_scope_decides_whether_a_reading_replaces_the_model(self, *_):
        # The same 0.5 Wh under three boundaries must not settle the same way.
        self._metered("gpu", metered_scope="gpu", metered_attribution="request", metered_boundary="GPU board")
        self._metered("fac", metered_scope="facility", metered_attribution="request",
                      metered_boundary="whole facility")
        self._metered("none")
        self._metered("plain", reading=None)
        rep = router.settle_decisions(self.led, live_grid=False)
        gpu, fac, none, plain = rep["decisions"]
        self.assertEqual(fac["energy_basis"], "metered")
        self.assertAlmostEqual(fac["attempt_wh"], 0.5)
        for row in (gpu, none):
            self.assertEqual(row["energy_basis"], "modelled_observed")
            self.assertAlmostEqual(row["attempt_wh"], plain["attempt_wh"], places=9)
            self.assertFalse(row["meter"]["used"])
            self.assertAlmostEqual(row["meter"]["reading_wh"], 0.5)
        self.assertEqual(gpu["meter"]["reason"], "gpu_only")
        self.assertEqual(none["meter"]["reason"], "no_scope")
        self.assertNotEqual(gpu["attempt_g"], fac["attempt_g"])
        eb = rep["energy_basis"]
        self.assertEqual(eb["metered_boundaries"], ["facility: whole facility"])
        self.assertEqual(eb["meter_readings_unused"], {"gpu_only": 1, "no_scope": 1})
        out = router.format_settlement(rep)
        self.assertIn("Metered boundary", out)
        self.assertIn("Meter readings not used", out)

    def test_it_reading_is_scaled_by_modelled_pue(self, *_):
        self._metered("it", metered_scope="it", metered_attribution="allocated")
        row = router.settle_decisions(self.led, live_grid=False)["decisions"][0]
        self.assertEqual(row["energy_basis"], "metered_it")
        self.assertGreater(row["attempt_wh"], 0.5)
        import json
        pue = json.loads(self.led.read_text().splitlines()[0])["chosen"]["pue_mid"]
        self.assertAlmostEqual(row["attempt_wh"], 0.5 * pue)

    def test_shared_window_is_not_charged_in_full_to_each_request(self, *_):
        self._metered("w1", metered_scope="facility", metered_attribution="shared_window")
        self._metered("w2", metered_scope="facility", metered_attribution="shared_window", metered_share=0.25)
        self._metered("w3", metered_scope="facility")
        rep = router.settle_decisions(self.led, live_grid=False)
        w1, w2, w3 = rep["decisions"]
        self.assertEqual(w1["meter"]["reason"], "shared_window_unallocated")
        self.assertEqual(w1["energy_basis"], "modelled_observed")
        self.assertEqual(w2["energy_basis"], "metered")
        self.assertAlmostEqual(w2["attempt_wh"], 0.125)
        self.assertEqual(w3["meter"]["reason"], "no_attribution")

    def test_same_task_in_two_arms_is_two_tasks_and_paired(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        obs = {"prompt_tokens": 2000, "completion_tokens": 500, "success": True}
        self._log(large, None, arm="control", task_id="T1", execution={"request_id": "c1", "accepted": True, **obs})
        self._log(small, None, arm="trial", task_id="T1", execution={"request_id": "t1", "accepted": False, **obs})
        self._log(large, None, arm="control", task_id="T2", execution={"request_id": "c2", "accepted": True, **obs})
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(rep["outcomes"]["n_tasks"], 3)
        self.assertEqual((rep["arms"]["control"]["n_tasks"], rep["arms"]["control"]["n_accepted"]), (2, 2))
        self.assertEqual((rep["arms"]["trial"]["n_tasks"], rep["arms"]["trial"]["n_accepted"]), (1, 0))
        self.assertEqual(rep["paired"]["n_tasks"], 1)
        self.assertEqual(rep["paired"]["arms"]["control"]["n_tasks"], 1)
        self.assertEqual(rep["outcomes"]["n_acceptance_unobserved"], 0)
        self.assertIn("Paired on shared tasks   : 1 tasks", router.format_settlement(rep))

    def test_acceptance_from_api_success_is_reported(self, *_):
        small = _ep("DeepInfra", "deepinfra/fp8", SMALL)
        self._log(small, None, task_id="A", execution={"request_id": "a1", "success": True,
                                                       "prompt_tokens": 100, "completion_tokens": 10})
        rep = router.settle_decisions(self.led, live_grid=False)
        oc = rep["outcomes"]
        # An API success is not a completed task: acceptance stays unknown and per-result figures exclude it.
        self.assertEqual(oc["n_acceptance_unobserved"], 1)
        self.assertEqual(oc["n_unobserved_api_success"], 1)
        self.assertEqual(oc["n_accepted"], 0)
        self.assertIsNone(oc["acceptance_rate"])
        self.assertIsNone(oc["wh_per_accepted"])
        self.assertGreater(oc["total_wh"], 0.0)
        self.assertIsNone(rep["decisions"][0]["accepted"])
        self.assertIn("Acceptance not observed", router.format_settlement(rep))

    def test_unchecked_tasks_do_not_dilute_per_result_figures(self, *_):
        small = _ep("DeepInfra", "deepinfra/fp8", SMALL)
        obs = {"prompt_tokens": 100, "completion_tokens": 10, "success": True}
        self._log(small, None, task_id="A", execution={"request_id": "a1", "accepted": True, **obs})
        self._log(small, None, task_id="B", execution={"request_id": "b1", **obs})
        rep = router.settle_decisions(self.led, live_grid=False)
        oc = rep["outcomes"]
        per_call = rep["decisions"][0]["attempt_wh"]
        self.assertEqual((oc["n_tasks"], oc["n_acceptance_observed"], oc["n_accepted"]), (2, 1, 1))
        self.assertAlmostEqual(oc["acceptance_rate"], 1.0)
        self.assertAlmostEqual(oc["wh_per_accepted"], per_call, places=6)
        self.assertAlmostEqual(oc["total_wh"], 2 * per_call, places=5)

    def test_arms_and_weekly_totals(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        obs = {"prompt_tokens": 2000, "completion_tokens": 500, "success": True, "accepted": True}
        self._log(large, None, arm="control", task_id="c1", execution={"request_id": "c1", **obs})
        self._log(small, None, arm="trial", task_id="t1", execution={"request_id": "t1", **obs})
        self._log(small, None, arm="trial", task_id="t2", ts="2026-12-09T00:00:00Z",
                  execution={"request_id": "t2", **obs})
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(set(rep["arms"]), {"control", "trial"})
        self.assertLess(rep["arms"]["trial"]["wh_per_accepted"], rep["arms"]["control"]["wh_per_accepted"])
        self.assertEqual([w["week"] for w in rep["weekly"]], ["2026-W49", "2026-W50"])
        self.assertEqual([w["attempts"] for w in rep["weekly"]], [2, 1])
        out = router.format_settlement(rep)
        self.assertIn("Arm trial", out)
        self.assertEqual(rep["paired"]["n_tasks"], 0)
        self.assertIn("the arms ran different tasks", out)

    def test_record_without_task_id_or_usage_settles_as_before(self, *_):
        small, large = _ep("DeepInfra", "deepinfra/fp8", SMALL), _ep("DeepInfra", "deepinfra/fp8", LARGE)
        self._log(small, large, execution={"request_id": "r1", "success": True})
        rep = router.settle_decisions(self.led, live_grid=False)
        row = rep["decisions"][0]
        self.assertEqual(row["energy_basis"], "modelled_forecast")
        self.assertEqual(row["task_id"], "r1")
        self.assertEqual(rep["claim_basis"], "realised")
        self.assertEqual(rep["forecast_drift_g"], 0.0)


if __name__ == "__main__":
    unittest.main()
