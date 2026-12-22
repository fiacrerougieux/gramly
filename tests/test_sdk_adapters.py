"""Unit tests for OpenAI, Anthropic, Google GenAI and OpenRouter SDK response adapters."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import report
import token_carbon as tc


class NormalizeResponseTests(unittest.TestCase):
    def test_gemini_resolution(self):
        for version in ("3-pro", "3.1-pro", "3-pro-preview", "3.1-pro-preview-customtools"):
            response = {"modelVersion": "gemini-" + version, "usageMetadata": {"candidatesTokenCount": 50}}
            result = report.estimate_response(response)
            self.assertEqual(result["tier"], "gemini-3-pro")
            self.assertEqual(result["hardware_class"], "mix:tpu_v6e+tpu_v7")
        self.assertEqual(tc.resolve_hardware("Google", "google/gemini-3-pro", 200, 20, "h100")["hardware_class"], "h100")
        self.assertEqual(tc.resolve_hardware("Google", "google/gemma-3-27b-it", 27, 27)["hardware_class"], "mix:h100+h200")

    def test_openai_chat_completions_dict_and_object(self):
        payload = {
            "id": "chatcmpl-1",
            "model": "gpt-oss-120b",
            "created": 1764590400,
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 300,
                "prompt_tokens_details": {"cached_tokens": 400},
                "completion_tokens_details": {"reasoning_tokens": 80},
            },
        }
        gen, extra = tc.normalize_response(payload)
        self.assertEqual(gen["model"], "openai/gpt-oss-120b")
        self.assertEqual(gen["provider_name"], "OpenAI")
        self.assertEqual(gen["native_tokens_prompt"], 1200)
        self.assertEqual(gen["native_tokens_cached"], 400)
        self.assertEqual(gen["native_tokens_completion"], 300)
        self.assertEqual(gen["native_tokens_reasoning"], 80)
        self.assertEqual(extra, {})
        self.assertTrue(gen["created_at"].startswith("2025-12-01"))

        # Pydantic-style SDK object with model_dump()
        class FakeOpenAI:
            def model_dump(self):
                return payload

        fp = tc.footprint_from_response(FakeOpenAI(), offline=True)
        self.assertGreater(fp.usage_g_mid, 0)
        self.assertLessEqual(fp.usage_g_low, fp.usage_g_mid)
        self.assertLessEqual(fp.usage_g_mid, fp.usage_g_high)

    def test_openai_responses_api_object(self):
        resp = SimpleNamespace(
            model="gpt-5.4",
            created_at=1764590400,
            usage=SimpleNamespace(
                input_tokens=5000,
                output_tokens=600,
                input_tokens_details=SimpleNamespace(cached_tokens=3000),
                output_tokens_details=SimpleNamespace(reasoning_tokens=200),
            ),
        )
        gen, _ = tc.normalize_response(resp)
        self.assertEqual(gen["model"], "openai/gpt-5.4")
        self.assertEqual(gen["provider_name"], "OpenAI")
        self.assertEqual(gen["native_tokens_prompt"], 5000)
        self.assertEqual(gen["native_tokens_cached"], 3000)
        self.assertEqual(gen["native_tokens_completion"], 600)
        self.assertEqual(gen["native_tokens_reasoning"], 200)

        # Closed model requires explicit total_b/active_b in footprint_from_response()
        with self.assertRaises(ValueError):
            tc.footprint_from_response(resp, offline=True)

        # report.estimate_response() supplies the closed_model_sizes.json tier band
        est = report.estimate_response(resp, offline=True)
        self.assertNotIn("err", est)
        self.assertEqual(est["kind"], "estimated")
        self.assertEqual(est["model"], "openai/gpt-5.4")
        self.assertGreater(est["mid"], 0)
        self.assertLess(est["lo"], est["hi"])

    def test_anthropic_messages_adds_cache_tokens_to_prompt(self):
        resp = SimpleNamespace(
            id="msg_1",
            type="message",
            model="claude-sonnet-4-6-20260201",
            usage=SimpleNamespace(
                input_tokens=500,
                cache_read_input_tokens=8000,
                cache_creation_input_tokens=1500,
                output_tokens=450,
            ),
        )
        gen, extra = tc.normalize_response(resp)
        self.assertEqual(gen["model"], "anthropic/claude-sonnet-4.6")
        self.assertEqual(gen["provider_name"], "Anthropic")
        self.assertEqual(gen["native_tokens_prompt"], 10000)
        self.assertEqual(gen["native_tokens_cached"], 8000)
        self.assertEqual(gen["native_tokens_completion"], 450)
        self.assertEqual(extra["prompt_tokens_details"]["cache_write_tokens"], 1500)

        est = report.estimate_response(resp, offline=True)
        self.assertNotIn("err", est)
        self.assertEqual(est["provider"], "Anthropic")
        self.assertGreater(est["mid"], 0)
        self.assertIsNotNone(est["cost_usd"])

    def test_gemini_usage_metadata_snake_and_camel(self):
        resp = SimpleNamespace(
            model_version="models/gemini-2.5-pro",
            usage_metadata=SimpleNamespace(
                prompt_token_count=4000,
                tool_use_prompt_token_count=500,
                cached_content_token_count=2000,
                candidates_token_count=300,
                thoughts_token_count=700,
            ),
        )
        gen, _ = tc.normalize_response(resp)
        self.assertEqual(gen["model"], "google/gemini-2.5-pro")
        self.assertEqual(gen["provider_name"], "Google")
        self.assertEqual(gen["native_tokens_prompt"], 4500)
        self.assertEqual(gen["native_tokens_cached"], 2000)
        self.assertEqual(gen["native_tokens_completion"], 1000)
        self.assertEqual(gen["native_tokens_reasoning"], 700)

        camel = {
            "modelVersion": "gemini-2.5-flash",
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 250,
                "thoughtsTokenCount": 50,
            },
        }
        est = report.estimate_response(camel, offline=True)
        self.assertNotIn("err", est)
        self.assertEqual(est["model"], "google/gemini-2.5-flash")
        self.assertGreater(est["mid"], 0)

    def test_openrouter_compatible_non_openai_model_leaves_provider_unknown_unless_passed(self):
        resp = {
            "model": "deepseek/deepseek-r1",
            "usage": {"prompt_tokens": 1200, "completion_tokens": 400},
        }
        gen_no_prov, _ = tc.normalize_response(resp)
        self.assertIsNone(gen_no_prov["provider_name"])

        fp = tc.footprint_from_response(resp, provider="DeepInfra", offline=True)
        self.assertEqual(fp.provider, "DeepInfra")
        self.assertGreater(fp.usage_g_mid, 0)

    def test_invalid_response_raises_value_error(self):
        with self.assertRaises(ValueError):
            tc.normalize_response("not a response")
        with self.assertRaises(ValueError):
            tc.normalize_response({"model": "gpt-5.4"})


if __name__ == "__main__":
    unittest.main()
