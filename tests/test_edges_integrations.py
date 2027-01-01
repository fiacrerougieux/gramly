"""Boundary cases for span, JSON-RPC and label consumers."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import label
import mcp_server as rpc
import otel

MODEL = "deepseek/deepseek-r1"
CONFIG = dict(model=MODEL, prompt_tokens=30, output_tokens=10)


class Spans(unittest.TestCase):
    def test_partial_metadata(self):
        for val in (None, True, "bad"):
            self.assertIsNone(otel._nonneg_int(val))
        self.assertIsNone(otel._map_provider(None))
        self.assertEqual(otel._map_provider(" Local "), "Local")
        self.assertIsNone(otel.extract_gen_ai_usage(None))
        self.assertIsNone(otel.footprint_from_span_attributes({}))
        self.assertIsNone(otel.enrich_span(object()))
        self.assertEqual(otel._canonicalize_model_for_gen({}), "")

    def test_pass_through_and_strict_errors(self):
        bad = SimpleNamespace(
            _attributes={
                "gen_ai.request.model": "missing/model",
                "gen_ai.usage.input_tokens": 10,
                "gen_ai.usage.output_tokens": 5,
            }
        )
        done = SimpleNamespace(_attributes={"gramly.co2e.operational_g_mid": 0.0})
        self.assertIsNone(otel.enrich_span(bad))
        with self.assertRaises(ValueError):
            otel.enrich_span(bad, raise_on_error=True)
        with self.assertRaises(ValueError):
            otel.enrich_span(
                bad, raise_on_error=True, allow_closed_size_assumptions=True, total_b=-1
            )
        processor = otel.CarbonSpanProcessor()
        for span in (done, bad):
            processor._on_ending(span)
        # Both are remembered until on_end, so neither is counted twice.
        self.assertEqual(processor._enriched_ids, {id(done), id(bad)})
        self.assertEqual(processor.summary()["skipped_models"], {"missing/model": 1})
        sink = Mock()
        otel.CarbonSpanExporter(sink).export([done, bad])
        sink.export.assert_called_once_with([done, bad])


class Protocol(unittest.TestCase):
    def test_config_validation(self):
        for field, value in dict(
            model=" ",
            prompt_tokens=True,
            output_tokens=-1,
            cached_tokens="1",
            zones=[""],
        ).items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                rpc._estimate_cfg({**CONFIG, field: value})
        for fn, args in [
            (rpc._tool_estimate_response, {"response": []}),
            (rpc._tool_estimate_response, {"response": {}, "zones": "FR"}),
            (rpc._tool_compare_configurations, {}),
            (rpc._tool_lookup, {}),
            (rpc._tool_analyze_usage_records, {"records": [None]}),
        ]:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn(args)

    def test_extra_usage_and_metadata(self):
        fp, _ = rpc._estimate_cfg(
            dict(
                CONFIG,
                cache_write_tokens=3,
                reasoning_tokens=2,
                batch=1,
                hardware="h100",
            )
        )
        fp.grid_factor = {"g_per_kwh_mid": 123.4567}
        self.assertEqual(
            otel.carbon_attributes(fp)["gramly.grid.intensity_g_per_kwh_mid"], 123.457
        )
        fp.training = {"g_mid": 1}
        self.assertEqual(
            rpc._fp_to_dict(fp, include_training=True)["training"], fp.training
        )
        self.assertIn("moe", str(rpc._tool_lookup({"model": MODEL})))
        result = rpc._tool_estimate_response(
            dict(
                response=dict(
                    model=MODEL,
                    usage=dict(
                        prompt_tokens=20,
                        completion_tokens=5,
                        prompt_tokens_details=dict(cache_write_tokens=3),
                    ),
                ),
                zones=[" FR "],
            )
        )
        self.assertEqual(result["model"], MODEL)

    def test_point_estimates(self):
        for x, y, expected in [(0, 1, 0.5), (1, 2, 1), (2, 1, 0), (1, 1, 0.5)]:
            self.assertEqual(rpc._prob_a_less_than_b(x, x, x, y, y, y), expected)
        self.assertEqual(rpc._prob_a_less_than_b(0, 1, 2, 8, 9, 10), 0.5)      # an open bound supports no comparison

    def test_comparison_names_a_winner_only_when_the_checks_pass(self):
        def winner(a, b):
            shape = {"prompt_tokens": 1500, "output_tokens": 500, "model": "meta-llama/llama-3.1-8b-instruct"}
            return rpc._tool_compare_configurations({"a": {**shape, **a}, "b": {**shape, **b}})["clear_winner"]

        clean, dirty = {"hardware": "h100", "zones": ["FR"]}, {"hardware": "h100", "zones": ["AU-NSW"]}
        self.assertEqual((winner(clean, dirty), winner(dirty, clean)), ("a", "b"))
        self.assertIsNone(winner(clean, clean))
        self.assertIsNone(winner({**clean, "hardware": "trainium3"}, {**dirty, "hardware": "trainium3"}))   # no load readings
        self.assertIsNone(winner(clean, {"provider": "InferenceNet", "model": "meta-llama/llama-3.1-405b-instruct"}))      # no grid data

    def test_bad_envelopes(self):
        for method, params in [
            (None, {}),
            ("ping", []),
            ("tools/call", {}),
            ("tools/call", dict(name="x", arguments=[])),
            ("resources/read", {}),
        ]:
            error = rpc.handle_message(
                dict(jsonrpc="2.0", id=1, method=method, params=params)
            )["error"]
            self.assertEqual(error["code"], -32600 if method is None else -32602)
        self.assertIn(
            "result",
            rpc.handle_message(dict(jsonrpc="2.0", id=1, method="ping", params=None)),
        )

    def test_stdio_limits(self):
        out = io.StringIO()
        with patch.object(rpc, "MAX_MESSAGE_BYTES", 4):
            rpc.serve_stdio(io.StringIO("\n" + "é" * 3 + "\n"), out)
        self.assertEqual(json.loads(out.getvalue())["error"]["code"], -32600)
        with patch.object(rpc, "serve_stdio", side_effect=KeyboardInterrupt):
            self.assertEqual(rpc.main([]), 130)


class Labels(unittest.TestCase):
    def test_optional_fields(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(label._load_json_optional(Path(d) / "missing"), {})
        for name in ("", "unknown-synthetic"):
            self.assertIsNone(label._provider_disclosure(name)["tier"])
        self.assertIsNone(
            label._model_price_usd("unknown", uncached_in=2, cached_in=0, out_tokens=3)
        )
        with patch.object(label, "_pareto_db", return_value={"models": []}):
            self.assertIsNone(label._pareto_solved_g(MODEL))
        self.assertEqual(
            label._model_param_label(
                "unknown",
                total_b=None,
                active_b=None,
                size_assumed=False,
                closed_tier=None,
            ),
            "undisclosed",
        )
        self.assertIn("mg", label._fmt_g(0.0001))
        for vals, mid in [([], 0), ([10, 30], 20)]:
            fp = SimpleNamespace(
                energy_wh=0, zones=[dict(carbonIntensity=v) for v in vals], provenance={}
            )
            self.assertEqual(label._effective_grid_band(fp)["mid"], mid)
        fp = SimpleNamespace(energy_wh=1000, usage_g_mid=40, zones=[dict(carbonIntensity=20)], provenance={})
        self.assertEqual(label._effective_grid_band(fp), {"min": 20, "mid": 40, "max": 40})

    def test_inputs(self):
        with self.assertRaises(ValueError):
            label.endpoint_label(MODEL, "DeepInfra", regime="bad")
        with self.assertRaises(ValueError):
            label.compare_endpoints(MODEL, [])
        with redirect_stderr(io.StringIO()):
            for args in ([], ["--pue", "0"]):
                with self.assertRaises(SystemExit):
                    label.main([MODEL, *args])
        with patch.object(label, "endpoint_label", side_effect=KeyboardInterrupt):
            self.assertEqual(label.main([MODEL, "--provider", "DeepInfra"]), 130)

    def test_output_formats(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            out = Path(d) / "label.md"
            with patch.object(
                label,
                "_pareto_solved_g",
                return_value=dict(g_per_solved_pjm=2, resolve_rate_pct=40),
            ):
                self.assertEqual(
                    label.main(
                        [MODEL, "--provider", "DeepInfra", "--markdown", "-o", str(out)]
                    ),
                    0,
                )
            self.assertIn("40.0% resolve rate", out.read_text())
        for args in [
            ["--provider", "DeepInfra"],
            *[
                ["--rfp", "DeepInfra@FR+DE", *fmt]
                for fmt in ([], ["--quiet"], ["--json"])
            ],
        ]:
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(label.main([MODEL, *args]), 0)
                self.assertTrue(buf.getvalue().strip())
                if "--json" in args:
                    self.assertEqual(len(json.loads(buf.getvalue())["rows"]), 1)
