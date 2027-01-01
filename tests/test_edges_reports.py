"""Recovery behaviour in log analysis and offline reporting."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import advisor as a
import grid
import report
import usage_import as ui
from tests.test_report import _call
from tests.test_settlement import SMALL


class Analysis(unittest.TestCase):
    def setUp(self):
        self.enterContext(grid.offline_mode(pinned=True))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.err = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_report_unit_boundaries(self):
        for value, expected in [
            (0, "0 g"),
            (9.5, "9.5 g"),
            (10, "10 g"),
            (999, "999 g"),
            (1000, "1 kg"),
            (1_000_000, "1 t"),
        ]:
            self.assertEqual(report.fmt_g(value), expected)

    def test_undated_turn_cannot_establish_cache_break(self):
        first = _call()
        undated = _call(call_id="unknown", created_at=None, tokens_cache_write=30000)
        later = _call(
            call_id="later",
            created_at="2026-11-02T09:15:00+00:00",
            tokens_cache_write=30000,
        )

        def warm(calls):
            return [
                lever
                for lever in report.find_levers(calls)
                if lever.key == "warm_cache"
            ]

        self.assertFalse(warm([first, undated]))
        self.assertTrue(warm([later, undated, first]))

    def test_optional_benchmark_absent(self):
        read = Path.read_text

        def absent(path, *args, **kwargs):
            if path.name == "pareto_results.json":
                raise FileNotFoundError
            return read(path, *args, **kwargs)

        spec = importlib.util.spec_from_file_location("_advisor_no_pareto", a.__file__)
        mod = importlib.util.module_from_spec(spec)
        with (
            patch.dict(sys.modules, {spec.name: mod}),
            patch.object(Path, "read_text", absent),
        ):
            spec.loader.exec_module(mod)
            self.assertEqual(mod._PARETO, {})
            self.assertIsNone(mod.quality_evidence("missing", "missing"))

    def test_conversions_and_formats(self):
        self.assertEqual(a._to_int("bad", 7), 7)
        self.assertIsNone(a._to_float("bad"))
        self.assertTrue(a._to_bool(1))
        self.assertEqual(a._parse_ts(1700000000000), 1700000000)
        self.assertEqual(a._parse_ts("2026-1-2"), a._parse_ts("2026-01-02"))
        for stamp in (" ", "bad"):
            self.assertIsNone(a._parse_ts(stamp))
        self.assertEqual(a.parse_logs_text(" "), [])
        self.assertEqual(a.parse_logs_text("[1,{}]"), [{}])
        self.assertEqual(a.parse_logs_text("{}", "json"), [{}])
        self.assertEqual(a.parse_logs_text("3", "json"), [])
        self.assertEqual(a.parse_logs_text("{}\n\n{}", "jsonl"), [{}, {}])
        with self.assertRaises(ValueError):
            a.parse_logs_text("{}", "xml")
        self.assertEqual(a._lognormal_mean_from_band(1, 0, 2), 0)
        self.assertEqual(a._lognormal_mean_from_band(1, 1, 1), 1)
        self.assertEqual(a._parse_quality_map("x=.8,,"), {"x": 0.8})
        for spec in ("bad", "x=2"):
            with self.assertRaises(ValueError):
                a._parse_quality_map(spec)
        with self.assertRaises(ValueError):
            a.analyze_logs([], task="bad")

    def test_unresolved_zone_does_not_hide_known_provider(self):
        with patch.object(grid, "resolve_zone", side_effect=KeyError):
            self.assertEqual(a._offline_grid_intensity("x")["source"], "unresolved")
        with patch.object(
            a.tc, "candidate_zones", return_value=(["missing"], "inferred")
        ):
            with self.assertRaises(LookupError):
                a._resolve_provider_grid("x", None)
        with patch.object(a.tc, "candidate_zones", return_value=([], None)):
            self.assertTrue(a._resolve_provider_grid(None, None)[-1])

    def test_an_unknown_site_widens_the_grid_range(self):
        with patch.object(a.tc, "candidate_zones", return_value=(["FR", "FR"], "official")):
            known = a._resolve_provider_grid("x", None)
        with patch.object(a.tc, "candidate_zones", return_value=(["FR", "nowhere"], "official")):
            low, mid, high, *_ = a._resolve_provider_grid("x", None)
        span = [row["intensity"] for row in a.tc.ANNUAL_INTENSITY.values()]
        self.assertEqual((low, mid, high), (min(span), known[1], max(span)))
        self.assertLess(known[2], high)

    def test_hypothetical_grouping_bursts_and_reasoning(self):
        rows = [
            dict(
                model=SMALL,
                provider_name="DeepInfra",
                input_tokens=900,
                output_tokens=2200,
                reasoning_tokens=2000,
                quantization="fp8",
                created_at=1700000000 + t,
                streamed=False,
            )
            for t in [*range(8), 1000]
        ]
        scores = [
            a._score_call_variant(a.normalize_record(row, i))
            for i, row in enumerate(rows)
        ]
        self.assertEqual(list(map(len, a._group_sessions(scores, infer=True))), [8, 1])
        self.assertEqual(len(a._group_sessions(scores)), 9)
        result = a.analyze_logs(
            rows, quality_scores={SMALL: 0.8}, include_embodied=True
        )
        self.assertEqual(result.n_scored, 9)

    def test_advisor_stdin_and_interruption(self):
        with patch("sys.stdin", io.StringIO("[]")):
            self.assertEqual(a.main(["-", "--json"]), 0)
            self.assertEqual(json.loads(self.out.getvalue())["n_scored"], 0)
        with patch("sys.stdin", io.StringIO("[]")):
            self.assertEqual(a.main(["-"]), 0)
            self.assertIn("No open-weight", self.out.getvalue())
        with (
            patch("sys.stdin.isatty", return_value=True),
            self.assertRaises(SystemExit),
        ):
            a.main([])
        with patch.object(a, "sample_agentic_logs", side_effect=KeyboardInterrupt):
            self.assertEqual(a.main(["--demo"]), 130)

    def test_report_exceptions_and_disclosure(self):
        with patch.dict(report.SIZES["models"], {"custom": "small"}):
            self.assertEqual(report.size_tier("custom"), "small")
        self.assertEqual(report.combine_bands(0, 1, 0, 2, 3), (1, 2))
        with patch.object(report.tc, "footprint", side_effect=ValueError("invalid")):
            self.assertEqual(
                report.estimate_call(_call())["err"], "ValueError: invalid"
            )
        with self.assertRaises(ValueError):
            report.find_levers([], output_multiplier=0)
        lever = report.Lever("test", "a", "b", "c", {"missing": {}})
        with self.assertRaises(ValueError):
            report.lever_savings(lever, {}, {}, 1, retry_rate=2)
        self.assertEqual(report.lever_savings(lever, {}, {}, 1)["calls"], 0)
        with patch.object(report, "DATA", self.root):
            self.assertEqual(report._provider_disclosure_lookup(), {})
        call = _call()
        est = report.estimate_call(call)
        est["grid_accounting"] = ["production", "consumption"]
        notes = []
        rep = report.build_report(
            [call, _call(call_id="other")],
            {call.call_id: est},
            [],
            sources=[],
            skipped={},
            names=None,
            share=False,
            notes=notes,
            method=report.method_key(),
        )
        self.assertIn("mixes production", str(rep))

    def test_estimation_chunk_boundary(self):
        calls = [_call(call_id=str(i)) for i in range(5001)]
        progress = []
        with (
            contextlib.closing(ui.UsageStore(None)) as store,
            patch.object(report, "estimate_call", return_value={"mid": 1}) as estimate,
        ):
            result = report.estimate_all(
                store, calls, method="test", progress=progress.append
            )
            self.assertEqual(progress, [2000, 4000])
            self.assertEqual(result, report.estimate_all(store, calls, method="test"))
            self.assertEqual(estimate.call_count, len(calls))

    def test_consent_and_filters(self):
        with patch("builtins.input", side_effect=["yes", EOFError()]):
            self.assertTrue(report._ask("?"))
            self.assertFalse(report._ask("?"))
        for opts in [["--retry-rate", "2"], ["--share", "--project-names"]]:
            with self.assertRaises(SystemExit):
                report.main(opts)
        args = ["--no-cache", "--no-discovery", "--out", str(self.root)]
        self.assertEqual(report.main(args + ["--yes"]), 1)
        args += ["--claude-dir", "fixtures/usage/claude"]
        with patch("sys.stdin.isatty", return_value=False):
            self.assertEqual(report.main(args), 2)
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="n"),
        ):
            self.assertEqual(report.main(args), 0)
            self.assertFalse((self.root / "report.json").exists())
        self.assertEqual(report.main(args + ["--yes", "--until", "1900-01-01"]), 1)
        self.assertEqual(report.main(args + ["--yes", "--procurement"]), 0)
        self.assertIn("Procurement export", self.out.getvalue())
        self.assertIn("procurement_review.html", self.out.getvalue())

    def test_aggregate_only(self):
        d = self.root / "session-state/a"
        d.mkdir(parents=True)
        (d / "events.jsonl").write_text(
            json.dumps(
                dict(
                    type="session.shutdown",
                    data={
                        "modelMetrics": {
                            "x": {"usage": {"inputTokens": 4, "outputTokens": 1}}
                        }
                    },
                )
            )
        )
        self.assertEqual(
            report.main(
                [
                    "--yes",
                    "--no-cache",
                    "--no-discovery",
                    "--copilot-dir",
                    str(self.root),
                    "--out",
                    str(self.root),
                ]
            ),
            0,
        )
        self.assertIn("Only excluded usage", self.out.getvalue())
