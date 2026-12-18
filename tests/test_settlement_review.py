"""Regression cases from the 13 December 2026 repository review of settlement (revision 02ceed0).

Each test is one of the review's controlled examples with the result it should have had.
"""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import router

SMALL = "meta-llama/llama-3.1-8b-instruct"
LARGE = "meta-llama/llama-3.3-70b-instruct"
TS = "2026-12-01T00:00:00Z"


def _ep(model: str, prompt: int = 2000, output: int = 500, **kw) -> router.EndpointScore:
    s = router.score_endpoint({"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8"},
                              TS, model=model, prompt_tokens=prompt, output_tokens=output, **kw)
    assert s is not None and s.energy_wh_mid is not None
    return s


@mock.patch("grid.intensity", return_value=None)
class SettlementReviewCases(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.led = Path(self._td.name) / "l.jsonl"

    def tearDown(self):
        self._td.cleanup()

    def test_unchecked_task_is_left_out_of_both_sides(self, *_):
        # Same endpoint as chosen and baseline: the true saving is zero. Before the fix the baseline
        # averaged the unchecked 1,000-token task in and reported a 95.6% saving.
        ep = _ep(SMALL, prompt=100, output=10)
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS, prompt_tokens=100, output_tokens=10,
                            task_id="A", execution={"request_id": "a", "success": True, "accepted": True,
                                                    "prompt_tokens": 100, "completion_tokens": 10,
                                                    "cached_tokens": 0})
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS, prompt_tokens=100, output_tokens=10,
                            task_id="B", execution={"request_id": "b", "success": True,
                                                    "prompt_tokens": 100, "completion_tokens": 1000,
                                                    "cached_tokens": 0})
        oc = router.settle_decisions(self.led, live_grid=False)["outcomes"]
        self.assertEqual(oc["baseline_n_tasks"], 1)
        self.assertEqual(oc["n_acceptance_unobserved"], 1)
        self.assertAlmostEqual(oc["wh_saved_per_accepted_pct"], 0.0, places=6)

    def test_saving_percentage_is_computed_before_rounding(self, *_):
        ep = _ep(SMALL, prompt=1, output=1)
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS, prompt_tokens=1, output_tokens=1,
                            task_id="A", execution={"request_id": "a", "success": True, "accepted": True,
                                                    "prompt_tokens": 1, "completion_tokens": 1,
                                                    "cached_tokens": 0})
        oc = router.settle_decisions(self.led, live_grid=False)["outcomes"]
        self.assertEqual(oc["wh_saved_per_accepted_pct"], 0.0)

    def _accepted(self, rid="r1", wh=0.5):
        return {"request_id": rid, "success": True, "accepted": True, "metered_energy_wh": wh,
                "metered_scope": "facility", "metered_attribution": "request"}

    def test_repeat_delivery_of_the_same_evidence_is_idempotent(self, *_):
        ep = _ep(SMALL)
        rec = router.log_decision(self.led, ep, baseline=ep, at_iso=TS, task_id="t")
        first = router.attach_execution(self.led, self._accepted(), decision_id=rec["decision_id"])
        again = router.attach_execution(self.led, self._accepted(), decision_id=rec["decision_id"])
        self.assertEqual(first["decision_id"], again["decision_id"])
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(rep["n_dispatched"], 1)
        self.assertAlmostEqual(rep["outcomes"]["wh_per_accepted"], 0.5)
        # A genuine retry keeps its own request_id and still counts.
        router.attach_execution(self.led, self._accepted("r2"), decision_id=rec["decision_id"])
        self.assertEqual(router.settle_decisions(self.led, live_grid=False)["n_dispatched"], 2)

    def test_conflicting_evidence_for_one_request_is_refused(self, *_):
        ep = _ep(SMALL)
        rec = router.log_decision(self.led, ep, baseline=ep, at_iso=TS)
        router.attach_execution(self.led, self._accepted(), decision_id=rec["decision_id"])
        with self.assertRaises(ValueError):
            router.attach_execution(self.led, self._accepted(wh=0.7), decision_id=rec["decision_id"])

    def test_duplicates_in_an_older_ledger_are_counted_once(self, *_):
        ep = _ep(SMALL)
        rec = router.log_decision(self.led, ep, baseline=ep, at_iso=TS, task_id="t",
                                  execution=self._accepted())
        dup = {**rec, "decision_id": "copy", "attempt_of": rec["decision_id"]}
        with self.led.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dup) + "\n")
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(rep["n_duplicate_evidence"], 1)
        self.assertAlmostEqual(rep["outcomes"]["wh_per_accepted"], 0.5)
        self.assertIn("Duplicate evidence", router.format_settlement(rep))

    def test_concurrent_append_and_attach_lose_nothing(self, *_):
        ep = _ep(SMALL)
        first = router.log_decision(self.led, ep, baseline=ep, at_iso=TS)
        errors: list[BaseException] = []

        def append(i):
            try:
                router.log_decision(self.led, ep, baseline=ep, at_iso=TS, task_id=f"n{i}")
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        def attach(i):
            try:
                router.attach_execution(self.led, {"request_id": f"r{i}", "success": True},
                                        decision_id=first["decision_id"])
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=f, args=(i,)) for i in range(15) for f in (append, attach)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        recs = [json.loads(ln) for ln in self.led.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(sum(1 for r in recs if str(r.get("task_id", "")).startswith("n")), 15)
        rids = {(r.get("execution") or {}).get("request_id") for r in recs}
        self.assertTrue({f"r{i}" for i in range(15)} <= rids)

    def test_chosen_side_meter_is_not_a_metered_saving(self, *_):
        ep = _ep(SMALL)
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS, task_id="t", execution=self._accepted())
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(rep["energy_basis"]["comparison"], "metered_chosen_vs_modelled_baseline")
        row = rep["decisions"][0]
        self.assertEqual((row["energy_basis"], row["baseline_energy_basis"]), ("metered", "modelled_forecast"))
        out = router.format_settlement(rep)
        self.assertNotIn("metered energy cut", out)
        self.assertIn("[metered chosen vs modelled baseline]", out)
        self.assertIn("vs that modelled baseline", out)

    def test_replay_uses_the_scored_serving_options(self, *_):
        # Before the fix the forecast was 2.271882 Wh with EAGLE at batch 1 and replay gave 3.454345 Wh.
        ep = _ep(LARGE, batch=1, speculative="eagle")
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS,
                            execution={"request_id": "r", "success": True, "prompt_tokens": 2000,
                                       "completion_tokens": 500, "cached_tokens": 0})
        rec = json.loads(self.led.read_text(encoding="utf-8"))
        self.assertEqual((rec["chosen"]["speculative"], rec["chosen"]["batch_requested"]), ("eagle", 1))
        rep = router.settle_decisions(self.led, live_grid=False)
        row = rep["decisions"][0]
        self.assertAlmostEqual(row["settled_chosen_wh"], row["dispatch_chosen_wh"], places=9)
        self.assertEqual(rep["energy_basis"]["n_serving_options_unrecorded"], 0)

    def test_supplied_model_size_is_replayed(self, *_):
        ep = _ep(SMALL, total_b=30.0, active_b=3.0)
        router.log_decision(self.led, ep, baseline=ep, at_iso=TS,
                            execution={"request_id": "r", "success": True, "prompt_tokens": 2000,
                                       "completion_tokens": 500, "cached_tokens": 0})
        row = router.settle_decisions(self.led, live_grid=False)["decisions"][0]
        self.assertAlmostEqual(row["settled_chosen_wh"], row["dispatch_chosen_wh"], places=9)

    def test_ledger_without_serving_options_says_so(self, *_):
        ep = _ep(LARGE, batch=1, speculative="eagle")
        rec = router.log_decision(self.led, ep, baseline=ep, at_iso=TS,
                                  execution={"request_id": "r", "success": True, "prompt_tokens": 2000,
                                             "completion_tokens": 500, "cached_tokens": 0})
        for side in ("chosen", "baseline"):
            for k in router._SERVING_KEYS:
                rec[side].pop(k, None)
        self.led.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        rep = router.settle_decisions(self.led, live_grid=False)
        self.assertEqual(rep["energy_basis"]["n_serving_options_unrecorded"], 1)
        self.assertIn("Serving options", router.format_settlement(rep))


if __name__ == "__main__":
    unittest.main()
