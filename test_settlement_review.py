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


if __name__ == "__main__":
    unittest.main()
