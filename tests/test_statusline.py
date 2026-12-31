"""Tests for the Claude Code statusLine command (statusline.py)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import statusline

FIX_CLAUDE = Path(__file__).resolve().parents[1] / "fixtures" / "usage" / "claude" / "projects"


def _first_claude_jsonl() -> Path:
    files = sorted(FIX_CLAUDE.rglob("*.jsonl"))
    assert files, "expected synthetic Claude Code fixture under fixtures/usage/claude"
    return files[0]


class StatuslineTests(unittest.TestCase):
    def test_transcript_from_stdin_and_cache_privacy(self):
        tp = _first_claude_jsonl()
        payload = {
            "session_id": "ses-123",
            "transcript_path": str(tp),
            "model": {"id": "claude-opus-4-6", "display_name": "Opus 4.6"},
            "cost": {"total_cost_usd": 0.42},
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"GRAMS_PER_TOKEN_CACHE": tmp}):
                first = statusline.estimate_statusline_payload(payload)
                second = statusline.estimate_statusline_payload(payload)

                self.assertFalse(first["cache_hit"])
                self.assertTrue(second["cache_hit"])
                self.assertGreater(first["calls"], 0)
                self.assertGreater(first["mid_g"], 0)
                self.assertLessEqual(first["lo_g"], first["mid_g"])
                self.assertLessEqual(first["mid_g"], first["hi_g"])
                self.assertEqual(first["mid_g"], second["mid_g"])

                # Cache file must never store raw transcript paths or session IDs.
                raw_cache = (Path(tmp) / "statusline_cache.json").read_text(encoding="utf-8")
                self.assertNotIn(tp.name, raw_cache)
                self.assertNotIn("ses-123", raw_cache)

        line = statusline.format_statusline(first, verbose=True, with_cost=True, with_model=True)
        self.assertIn("Opus 4.6", line)
        self.assertIn("$0.42", line)
        self.assertIn("CO2e", line)
        self.assertIn("tok", line)
        self.assertIn("call", line)

    def test_server_load_leads_and_the_middle_figure_is_named(self):
        data = statusline._estimate_transcript(_first_claude_jsonl(), use_cache=False)
        line = statusline.format_statusline(data)
        self.assertRegex(line, r"CO2e [^,]+ on busy servers, [^,]+ on quiet ones")
        self.assertIn("(default scenario)", statusline.format_statusline(data, show_range=False))

    def test_short_prints_only_the_full_range(self):
        data = {"calls": 2, "failed_calls": 0, "lo_g": 0.5, "mid_g": 1.11, "hi_g": 20.0}
        self.assertEqual(statusline.format_short(data), "CO2e 0.10 g-20.0 g")
        self.assertEqual(statusline.format_short({**data, "hi_g": 2.0}), "CO2e 0.10 g-15.0 g")
        self.assertEqual(statusline.format_short({**data, "mid_g": 0.0}), "CO2e 0 g")
        self.assertEqual(statusline.format_short({**data, "failed_calls": 2}), "CO2e n/a")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            statusline.main(["--short", "--no-cache", "--transcript", str(_first_claude_jsonl())])
        self.assertRegex(out.getvalue(), r"^CO2e [\d.]+ m?g-[\d.]+ m?g\n$")

    def test_failed_estimates_are_shown(self):
        tp = _first_claude_jsonl()
        real = statusline.report.estimate_call
        total = statusline._estimate_transcript(tp, use_cache=False)
        self.assertGreater(total["calls"], 1)
        self.assertEqual(total["failed_calls"], 0)
        seen = []

        def first_fails(c, **kw):
            seen.append(c)
            return {"err": "ValueError: x"} if len(seen) == 1 else real(c, **kw)

        with mock.patch.object(statusline.report, "estimate_call", side_effect=first_fails):
            some = statusline._estimate_transcript(tp, use_cache=False)
        self.assertEqual(some["failed_calls"], 1)
        self.assertEqual(some["tokens_prompt"], total["tokens_prompt"])
        self.assertIn(f"1 of {total['calls']} calls not estimated", statusline.format_statusline(some))
        with mock.patch.object(statusline.report, "estimate_call", return_value={"err": "ValueError: x"}):
            none = statusline._estimate_transcript(tp, use_cache=False)
        line = statusline.format_statusline(none, verbose=True)
        self.assertIn("CO2e not estimated", line)
        self.assertNotIn("0 g", line)

    def test_fallback_to_current_usage_when_transcript_missing(self):
        payload = {
            "transcript_path": "/nonexistent/session.jsonl",
            "model": {"id": "claude-sonnet-4-6", "display_name": "Sonnet"},
            "context_window": {
                "current_usage": {
                    "input_tokens": 1000,
                    "cache_read_input_tokens": 9000,
                    "cache_creation_input_tokens": 500,
                    "output_tokens": 400,
                }
            },
        }
        data = statusline.estimate_statusline_payload(payload, use_cache=False)
        self.assertEqual(data["calls"], 1)
        self.assertEqual(data["tokens_prompt"], 10500)
        self.assertEqual(data["tokens_cached"], 9000)
        self.assertGreater(data["mid_g"], 0)

    def test_cli_handles_empty_stdin_and_json_and_print_config(self):
        buf = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO("")), contextlib.redirect_stdout(buf):
            rc = statusline.main(["--no-cache"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "CO2e 0 g")

        buf = io.StringIO()
        tp = _first_claude_jsonl()
        with contextlib.redirect_stdout(buf):
            rc = statusline.main(["--transcript", str(tp), "--json", "--no-cache"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertGreater(parsed["mid_g"], 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = statusline.main(["--print-config"])
        self.assertEqual(rc, 0)
        cfg = json.loads(buf.getvalue())
        self.assertEqual(cfg["statusLine"]["command"], "grams-statusline")


if __name__ == "__main__":
    unittest.main()
