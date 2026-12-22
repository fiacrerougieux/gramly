import asyncio
import json
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import build_comparison as build
from studies.comparison import replay as rp


class ComparisonTests(unittest.TestCase):
    def test_standing_replay(self):
        data = build.build(False)
        for path, text in build.artifacts(data):
            self.assertTrue(path.read_text(encoding="utf-8") == text, path.name)
        self.assertEqual(len({c["id"] for c in data["cases"]}), 50)
        for case in data["cases"]:
            results = case["results"]
            self.assertEqual(len(case["pairs"]), 3)
            self.assertEqual(results["EcoLogits"]["prompt_wh"], 0)
            self.assertEqual(results["EcoLogits"]["cache_wh"], 0)
            for p in case["pairs"]:
                x, y = results[p["a"]]["wh"], results[p["b"]]["wh"]
                self.assertAlmostEqual(p["percent"], 100 * (x - y) / y)
                self.assertAlmostEqual(
                    x - y,
                    p["prompt_wh"]
                    + p["cache_wh"]
                    + p.get("batch_wh", 0)
                    + p["residual_wh"],
                )
            if case["track"] == "controlled":
                law = case["law"]
                self.assertAlmostEqual(
                    law["context_gap_wh"] + law["residual_wh"],
                    results["Gramly"]["active_decode_it_wh"] - law["decode_it_wh"],
                )
                self.assertEqual(results["Gramly"]["batch"], 64)
            else:
                self.assertNotIn("law", case)

    def test_meter_reference(self):
        wall = build.build(False)["wall"]
        self.assertEqual(len(wall["rows"]), 18)
        for name, score in wall["scores"].items():
            errors = []
            for row in wall["rows"]:
                actual = row["ac_w"] / row["output_tps"]
                self.assertAlmostEqual(actual, row["measured_j_per_token"])
                ratio = row["predictions"][name] / actual
                self.assertAlmostEqual(
                    100 * (ratio - 1), row["error_pct"][name], places=5
                )
                errors.append(abs(math.log(ratio)))
            self.assertAlmostEqual(
                math.exp(sum(errors) / len(errors)), score["typical_factor"]
            )
        self.assertEqual(set(wall["scores"]), {"Gramly", "EcoLogits", "green-ai"})

    def test_effects(self):
        r = rp.Request("openai/gpt-4o", 32000, 500, 30000)
        e = rp.profile(rp.gramly, r, None)
        self.assertGreater(e["prompt_wh"], 0)
        self.assertLess(e["cache_wh"], 0)
        self.assertEqual(rp.explain({"a": e, "b": {"unsupported": "unknown"}}), [])
        self.assertEqual(rp.explain({"a": e, "b": {"wh": 0}}), [])

    def test_proxy_and_callback(self):
        response = dict(
            model="gpt-4o",
            choices=[{"content": "private"}],
            usage=dict(
                prompt_tokens=12,
                completion_tokens=5,
                prompt_tokens_details=dict(cached_tokens=10),
                completion_tokens_details=dict(reasoning_tokens=4),
            ),
        )
        r = rp.Request.read(response)
        self.assertEqual((r.prompt, r.cached, r.output, r.reasoning), (12, 10, 5, 4))
        self.assertEqual(rp.Request.read(r.response()), r)
        proxy = rp.compare(
            dict(
                model=r.model,
                native_tokens_prompt=12,
                native_tokens_completion=5,
                native_tokens_cached=10,
                native_tokens_reasoning=4,
            ),
            provider="OpenAI",
        )
        self.assertEqual(proxy, rp.compare(response))
        events = []
        with patch.dict(
            sys.modules,
            {
                "litellm.integrations.custom_logger": SimpleNamespace(
                    CustomLogger=object
                )
            },
        ):
            callback = rp.litellm_callback(events.append)
            callback.log_success_event({}, response, None, None)
            asyncio.run(callback.async_log_success_event({}, response, None, None))
        self.assertEqual(events, [proxy, proxy])
        self.assertNotIn("private", json.dumps(events))
        with self.assertRaises(ValueError):
            rp.compare({"model": "gpt-4o", "usage": {"prompt_tokens": 12}})
