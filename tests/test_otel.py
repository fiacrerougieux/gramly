"""Offline tests for OpenTelemetry GenAI & OpenInference span enrichment (otel.py)."""
from __future__ import annotations

import unittest
from typing import Any

import otel
import token_carbon as tc


class _FakeMutableSpan:
    def __init__(self, attributes: dict[str, Any], *, start_time: int | None = None, end_time: int | None = None):
        self._attributes: dict[str, Any] = dict(attributes)
        self.start_time = start_time
        self.end_time = end_time

    @property
    def attributes(self) -> dict[str, Any]:
        return dict(self._attributes)

    def set_attribute(self, key: str, value: Any) -> None:
        self._attributes[key] = value


class _FakeReadableSpan:
    """Immutable span (no set_attribute), matching OTel ReadableSpan passed to exporters."""

    def __init__(self, name: str, attributes: dict[str, Any], start_time: int = 1_000_000_000, end_time: int = 2_500_000_000):
        self.name = name
        self._attributes = dict(attributes)
        self.start_time = start_time
        self.end_time = end_time

    @property
    def attributes(self) -> dict[str, Any]:
        return dict(self._attributes)


class _RecordingExporter:
    def __init__(self) -> None:
        self.batches: list[list[Any]] = []
        self.flushed = False
        self.shut_down = False

    def export(self, spans: list[Any]) -> str:
        self.batches.append(list(spans))
        return "SUCCESS"

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        self.flushed = True
        return True

    def shutdown(self) -> None:
        self.shut_down = True


class ExtractGenAiUsageTests(unittest.TestCase):
    def test_otel_genai_v1_30_attributes(self):
        gen = otel.extract_gen_ai_usage(
            {
                "gen_ai.provider.name": "aws.bedrock",
                "gen_ai.response.model": "meta-llama/llama-3.3-70b-instruct",
                "gen_ai.usage.input_tokens": 12000,
                "gen_ai.usage.output_tokens": 400,
                "gen_ai.usage.cache_read.input_tokens": 9000,
                "gen_ai.usage.cache_creation.input_tokens": 500,
                "gen_ai.usage.output_tokens.reasoning": 100,
                "cloud.region": "eu-west-1",
            },
            duration_ms=2500.0,
        )
        self.assertIsNotNone(gen)
        assert gen is not None
        self.assertEqual(gen["provider_name"], "Amazon Bedrock")
        self.assertEqual(gen["model"], "meta-llama/llama-3.3-70b-instruct")
        self.assertEqual(gen["native_tokens_prompt"], 12000)
        self.assertEqual(gen["native_tokens_cached"], 9000)
        self.assertEqual(gen["native_tokens_cache_write"], 500)
        self.assertEqual(gen["native_tokens_completion"], 400)
        self.assertEqual(gen["native_tokens_reasoning"], 100)
        self.assertEqual(gen["data_region"], "eu-west-1")
        self.assertEqual(gen["generation_time"], 2500.0)

    def test_openinference_phoenix_attributes(self):
        gen = otel.extract_gen_ai_usage(
            {
                "llm.provider": "deepinfra",
                "llm.model_name": "deepseek/deepseek-r1",
                "llm.token_count.prompt": 4000,
                "llm.token_count.completion": 600,
                "llm.token_count.prompt_details.cache_read": 2000,
                "llm.token_count.completion_details.reasoning": 200,
            }
        )
        self.assertIsNotNone(gen)
        assert gen is not None
        self.assertEqual(gen["provider_name"], "DeepInfra")
        self.assertEqual(gen["native_tokens_prompt"], 4000)
        self.assertEqual(gen["native_tokens_cached"], 2000)
        self.assertEqual(gen["native_tokens_reasoning"], 200)

    def test_anthropic_split_input_and_cached_reconstructs_total_prompt(self):
        gen = otel.extract_gen_ai_usage(
            {
                "gen_ai.system": "anthropic",
                "gen_ai.request.model": "claude-sonnet-4-6",
                "gen_ai.usage.input_tokens": 500,
                "gen_ai.usage.cache_read_input_tokens": 9000,
                "gen_ai.usage.cache_creation_input_tokens": 300,
                "gen_ai.usage.output_tokens": 250,
            }
        )
        assert gen is not None
        self.assertEqual(gen["provider_name"], "Anthropic")
        self.assertEqual(gen["native_tokens_prompt"], 9800)
        self.assertEqual(gen["native_tokens_cached"], 9000)

    def test_non_llm_and_zero_token_spans_return_none(self):
        self.assertIsNone(otel.extract_gen_ai_usage({"http.method": "GET"}))
        self.assertIsNone(otel.extract_gen_ai_usage({"gen_ai.request.model": "gpt-5"}))
        self.assertIsNone(otel.extract_gen_ai_usage({"gen_ai.request.model": "gpt-5", "gen_ai.usage.input_tokens": 0}))


class SpanEnrichmentAndProcessors(unittest.TestCase):
    OPEN_ATTRS = {
        "gen_ai.provider.name": "deepinfra",
        "gen_ai.request.model": "meta-llama/llama-3.3-70b-instruct",
        "gen_ai.usage.input_tokens": 8000,
        "gen_ai.usage.output_tokens": 400,
        "gen_ai.usage.cache_read.input_tokens": 6000,
    }
    CLOSED_ATTRS = {
        "gen_ai.system": "anthropic",
        "gen_ai.request.model": "claude-sonnet-4-6",
        "gen_ai.usage.input_tokens": 2000,
        "gen_ai.usage.output_tokens": 300,
    }

    def test_closed_model_refused_by_default_and_widened_on_opt_in(self):
        self.assertIsNone(otel.footprint_from_span_attributes(self.CLOSED_ATTRS))
        with self.assertRaises(ValueError):
            otel.footprint_from_span_attributes(self.CLOSED_ATTRS, raise_on_error=True)

        fp = otel.footprint_from_span_attributes(self.CLOSED_ATTRS, allow_closed_size_assumptions=True)
        self.assertIsNotNone(fp)
        assert fp is not None
        self.assertGreater(fp.usage_g_high, fp.usage_g_mid)
        self.assertGreater(fp.usage_g_mid, fp.usage_g_low)
        self.assertTrue(any("closed_model_sizes.json" in n for n in fp.notes))

    def test_enrich_span_sets_primitive_attributes(self):
        span = _FakeMutableSpan(self.OPEN_ATTRS, start_time=1_000_000_000, end_time=3_000_000_000)
        fp = otel.enrich_span(span, prefix="gen_ai.carbon")
        self.assertIsNotNone(fp)
        attrs = span.attributes
        self.assertIn("gen_ai.carbon.co2e.operational_g_mid", attrs)
        self.assertIn(attrs["gen_ai.carbon.energy.method"], tc.ENERGY_METHODS.values())
        self.assertEqual(attrs["gen_ai.carbon.estimator.version"], tc.__version__)
        self.assertIs(attrs["gen_ai.carbon.estimator.is_modelled"], True)
        self.assertGreater(attrs["gen_ai.carbon.co2e.load.light_g_low"], attrs["gen_ai.carbon.co2e.load.busy_g_high"])
        self.assertIs(attrs["gen_ai.carbon.model.size_assumed"], False)
        for v in attrs.values():
            self.assertIsInstance(v, (str, int, float, bool))

    def test_carbon_span_processor_lifecycle_and_no_double_count(self):
        seen: list[tuple[tc.Footprint, dict[str, Any]]] = []
        proc = otel.CarbonSpanProcessor(on_footprint=lambda _s, fp, a: seen.append((fp, a)))
        s1 = _FakeMutableSpan(self.OPEN_ATTRS)
        s_http = _FakeMutableSpan({"http.route": "/health"})

        proc.on_start(s1)
        proc.on_ending(s1)
        # Calling on_end after on_ending must NOT double-count s1.
        proc.on_end(s1)
        proc.on_start(s_http)
        proc.on_end(s_http)

        self.assertEqual(len(seen), 1)
        self.assertIn("gramly.co2e.operational_g_mid", s1.attributes)
        self.assertNotIn("gramly.co2e.operational_g_mid", s_http.attributes)
        summary = proc.summary()
        self.assertEqual(summary["spans_enriched"], 1)
        self.assertGreater(summary["total_g_mid"], 0)
        self.assertTrue(summary["is_modelled"])
        self.assertTrue(proc.force_flush())
        proc.shutdown()

    def test_processor_counts_spans_it_cannot_estimate(self):
        """A closed model used to leave the totals at zero with no sign that a call was missed."""
        proc = otel.CarbonSpanProcessor()
        span = _FakeMutableSpan(self.CLOSED_ATTRS)
        proc.on_ending(span)
        proc.on_end(span)
        summary = proc.summary()
        self.assertEqual((summary["spans_enriched"], summary["spans_skipped"]), (0, 1))
        self.assertEqual(list(summary["skipped_models"].values()), [1])

    def test_carbon_span_exporter_wraps_immutable_readable_spans(self):
        downstream = _RecordingExporter()
        wrapper = otel.CarbonSpanExporter(downstream, allow_closed_size_assumptions=True)
        llm_open = _FakeReadableSpan("chat.open", self.OPEN_ATTRS)
        llm_closed = _FakeReadableSpan("chat.closed", self.CLOSED_ATTRS)
        non_llm = _FakeReadableSpan("db.query", {"db.system": "sqlite"})

        res = wrapper.export([llm_open, llm_closed, non_llm])
        self.assertEqual(res, "SUCCESS")
        self.assertEqual(len(downstream.batches), 1)
        out_open, out_closed, out_db = downstream.batches[0]

        self.assertEqual(out_open.name, "chat.open")
        self.assertIn("gramly.co2e.operational_g_mid", out_open.attributes)
        self.assertFalse(out_open.attributes["gramly.model.size_assumed"])
        self.assertIn("gramly.co2e.operational_g_mid", out_closed.attributes)
        self.assertTrue(out_closed.attributes["gramly.model.size_assumed"])
        self.assertIs(out_db, non_llm)
        self.assertTrue(wrapper.force_flush())
        self.assertTrue(downstream.flushed)
        wrapper.shutdown()
        self.assertTrue(downstream.shut_down)


if __name__ == "__main__":
    unittest.main()
