"""Offline checks for the optional GPU count setting and the readings behind it."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mcp_server
import token_carbon as tc
from scripts import validate_gpu_count as study

MOE, DENSE = "meta-llama/llama-4-scout", "google/gemma-3-27b-it"


def estimate(model=MOE, **kw):
    gen = {"model": model, "native_tokens_prompt": 500, "native_tokens_completion": 500}
    return tc.footprint(gen, zones=["FR"], offline=True, **{"hardware": "h100", "quantization": "bf16", **kw})


class GpuCount(unittest.TestCase):
    def test_default_and_smallest_count_agree(self):
        base, smallest = estimate(), estimate(gpus=4)
        self.assertEqual(base.energy_wh, smallest.energy_wh)
        self.assertEqual(base.provenance["gpu_count_mult"], 1.0)
        self.assertEqual(base.provenance["hw_gpus"], smallest.provenance["hw_gpus"])

    def test_doubling_costs_a_mixture_of_experts_model_energy_and_hardware(self):
        base, split = estimate(), estimate(gpus=8)
        self.assertAlmostEqual(split.energy_wh / base.energy_wh, tc.GPU_DOUBLING_MOE[1])
        self.assertAlmostEqual(split.provenance["embodied_kg"] / base.provenance["embodied_kg"], 2, places=3)
        self.assertEqual(split.provenance["hw_gpus"], 8)
        self.assertIsNone(split.provenance["implied_gpu_power_share"])
        self.assertTrue(any("split across 8 GPUs" in n for n in split.notes))

    def test_dense_model_keeps_its_midpoint_and_widens(self):
        base, split = estimate(DENSE), estimate(DENSE, gpus=8)
        self.assertAlmostEqual(split.energy_wh, base.energy_wh)
        self.assertLess(split.energy_wh_low, base.energy_wh_low)
        self.assertGreater(split.energy_wh_high, base.energy_wh_high)

    def test_doublings_compound(self):
        self.assertAlmostEqual(tc.gpu_count_band(True, 8, 1)[1], tc.GPU_DOUBLING_MOE[1] ** 3)

    def test_cases_without_evidence_are_refused(self):
        for message, kw in (
            ("must be one of", {"gpus": 3}),
            ("must be one of", {"gpus": True}),
            ("at least 4", {"gpus": 2}),
            ("requests at once", {"gpus": 8, "batch": 512}),
            ("requests at once", {"gpus": 8, "serving_regime": "large_ep"}),
            ("GPUs only", {"gpus": 8, "hardware": "tpu_v6e"}),
            ("InferenceX", {"model": "openai/gpt-oss-120b", "gpus": 8, "quantization": "fp4"}),
            ("expert layout", {"model": "example/unknown", "total_b": 100, "active_b": 10, "gpus": 8}),
            ("one GPU type", {"model": "example/unknown", "total_b": 2000, "active_b": 2000, "gpus": 8}),
        ):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, message):
                estimate(**kw)

    def test_a_server_profile_already_fixes_the_count(self):
        profile = next(iter(tc.SERVER_PROFILES))
        with self.assertRaisesRegex(ValueError, "server profile"):
            tc.estimate_it_energy("m", None, 1, 1, 1, 1, 0, 0, 8, "user", False, server_profile=profile, gpus=8)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tc.main(["--server-profile", profile, "--gpus", "8"])

    def test_unused_power_budget_rows_do_not_block_a_model(self):
        model = "meta-llama/llama-3.3-70b-instruct"
        self.assertAlmostEqual(estimate(model, gpus=8).energy_wh, estimate(model).energy_wh)

    def test_chat_refuses_before_paying(self):
        client = tc.CarbonOpenRouter("key")
        with patch.object(tc, "_http") as http, self.assertRaisesRegex(ValueError, "must be one of"):
            client.chat(MOE, [], gpus=5)
        http.assert_not_called()

    def test_mcp_tool_passes_the_count(self):
        args = {"model": MOE, "prompt_tokens": 500, "output_tokens": 500, "zones": ["FR"], "hardware": "h100", "quantization": "bf16"}
        base, split = (mcp_server.call_tool("estimate_footprint", {**args, **extra}) for extra in ({}, {"gpus": 8}))
        self.assertFalse(split.get("isError"))
        self.assertNotEqual(base["content"], split["content"])


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = study.pairs(json.loads(study.DATA.read_text(encoding="utf-8"))["rows"])

    def test_report_is_current(self):
        self.assertEqual(study.main(["--check"]), 0)

    def test_stale_report_fails_and_write_repairs_it(self):
        with tempfile.TemporaryDirectory() as d, patch.object(study, "REPORT", Path(d) / "r.md"):
            study.REPORT.write_text("old", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(study.main(["--check"]), 1)
            self.assertEqual(study.main(["--write"]), 0)
            self.assertEqual(study.main(["--check"]), 0)

    def test_pairs_differ_only_in_gpu_count(self):
        for p in self.pairs:
            for k in ("model_id", "task", "precision", "gpu_model", "max_num_seqs"):
                self.assertEqual(p["small"][k], p["large"][k])
            self.assertLess(p["small"]["num_gpus"], p["large"]["num_gpus"])

    def test_estimator_constants_come_from_the_readings(self):
        moe = [p for p in self.pairs if not p["dense"]]
        dense = [p for p in self.pairs if p["dense"]]
        lo, mid, hi = tc.GPU_DOUBLING_MOE
        self.assertAlmostEqual(lo, math.exp(min(p["change"] for p in moe)), places=2)
        self.assertAlmostEqual(mid, math.exp(study.typical(moe)), places=2)
        self.assertAlmostEqual(hi, math.exp(max(p["change"] for p in moe)), places=2)
        self.assertAlmostEqual(tc.GPU_DOUBLING_DENSE[0], math.exp(min(p["change"] for p in dense)), places=2)
        self.assertEqual(tc.GPU_DOUBLING_DENSE[2], mid)

    def test_correction_beats_none_on_every_maker_left_out(self):
        for maker, (_, _, before, after) in study.held_out([p for p in self.pairs if not p["dense"]]).items():
            self.assertLess(after, before, maker)
