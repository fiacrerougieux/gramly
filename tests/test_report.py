"""Usage report: importers, normalising rules, offline estimation, totals, levers and safe rendering.

Fixtures in fixtures/usage/ are synthetic files in each tool's real log format (no real sessions).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import grid
import report
import token_carbon as tc
import usage_import as ui

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "usage"
CLAUDE = FIX / "claude" / "projects"
CODEX = FIX / "codex" / "sessions"
OR_CSV = FIX / "openrouter" / "activity.csv"
GEMINI = FIX / "gemini" / "tmp"
AGY = FIX / "antigravity" / "brain"


def _no_network(*_a, **_kw):
    raise AssertionError("network request made in offline mode")


class ModelNames(unittest.TestCase):
    def test_slugs(self):
        cases = {("claude-opus-5-5", "anthropic"): "anthropic/claude-opus-5.5",
                 ("claude-haiku-5-5-20261001", "anthropic"): "anthropic/claude-haiku-5.5",
                 ("claude-3-5-sonnet-20241022", "anthropic"): "anthropic/claude-3.5-sonnet",
                 ("claude-opus-4-6[1m]", "anthropic"): "anthropic/claude-opus-4.6",
                 ("claude-opus-5", "anthropic"): "anthropic/claude-opus-5",
                 ("gpt-5.4", "openai"): "openai/gpt-5.4",
                 ("gpt-6.2-astra", "openai"): "openai/gpt-6.2-astra",
                 ("deepseek/deepseek-v3.1", "openai"): "deepseek/deepseek-v3.1"}
        for (raw, maker), want in cases.items():
            self.assertEqual(ui.model_slug(raw, maker), want, raw)

    def test_size_tiers(self):
        rows = {"anthropic/claude-fable-5.2": ("claude-fable", "flagship"),
                "anthropic/claude-opus-5.5": ("claude-opus-5.5", "flagship"),
                "anthropic/claude-opus-5": ("claude-opus-5", "flagship"),
                "anthropic/claude-sonnet-5.5": ("claude-sonnet-5", "mid"),
                "anthropic/claude-haiku-5.5": ("claude-haiku", "small"),
                "openai/gpt-6.2-astra": ("gpt-astra", "flagship"),
                "openai/gpt-6-sol": ("gpt-6-sol", "mid"),
                "openai/gpt-5.6-sol": ("gpt-sol-5", "flagship"),
                "openai/gpt-5.6-terra": ("gpt-terra", "mid"),
                "openai/gpt-5.6-luna": ("gpt-luna", "small"),
                "openai/codex-auto-review": ("codex-auto-review", "small"),
                "google/gemini-4-neon": ("gemini-4-neon", "flagship"),
                "google/gemini-3-pro-preview": ("gemini-3-pro", "flagship"),
                "x-ai/grok-4.7": ("grok-4.7", "flagship"),
                "x-ai/grok-4.6": ("grok-4.5", "flagship"),
                "x-ai/grok-4.5": ("grok-4.5", "flagship"),
                # No usable size for earlier releases, and 4.20 is not a 4.2x of the newer line.
                "x-ai/grok-4.20": ("small", "small"),
                "someone/never-heard-of-it": ("unknown", "unknown")}
        for model, (row, cls) in rows.items():
            self.assertEqual((report.size_tier(model), report.size_class(model)), (row, cls), model)
        # a -pro variant has no family row and falls back to its price class
        self.assertEqual(report.size_tier("openai/gpt-5.5-pro"), "flagship")
        for model in ("anthropic/claude-opus-5.5", "openai/gpt-6.2-astra"):
            self.assertNotIn(model, tc.MODELS, "closed models must never be added to MODELS")

    def test_dated_ids_use_the_undated_price_unless_listed(self):
        for dated, plain in (("openai/gpt-5-2025-08-07", "openai/gpt-5"),
                             ("anthropic/claude-sonnet-4-5-20250929", "anthropic/claude-sonnet-4.5")):
            self.assertIsNotNone(report.list_price(plain))
            self.assertEqual(report.list_price(dated), report.list_price(plain))
            self.assertEqual(report.size_tier(dated), report.size_tier(plain))
        listed = "openai/gpt-4o-2024-05-13"   # has its own price
        self.assertEqual(report.listed_model(listed), listed)
        self.assertIsNone(report.list_price("acme/unlisted-2025-01-01"))
        self.assertEqual(report.listed_model("no-maker-2025-01-01"), "no-maker-2025-01-01")

    def test_family_rules_override_price(self):
        # Haiku 4.5 is priced at exactly the mid threshold; Gemini Flash is priced like a small model.
        self.assertEqual(report.list_price("anthropic/claude-haiku-4.5")["output"], 5.0)
        self.assertEqual(report.size_tier("anthropic/claude-haiku-4.5"), "claude-haiku")
        self.assertEqual(report.size_tier("google/gemini-3-flash-preview"), "gemini-3-flash")
        self.assertEqual(report.size_tier("google/gemini-2.5-flash"), "mid")
        self.assertEqual(report.size_tier("google/gemini-3.1-flash-lite"), "small")
        self.assertEqual(report.size_tier("openai/gpt-5.4-mini"), "gpt-5.4-mini")
        self.assertEqual(report.size_tier("anthropic/claude-sonnet-4.6"), "mid")

    def test_family_rows_are_ordered_and_bounded(self):
        for name, t in report.SIZES["tiers"].items():
            self.assertIn(t.get("class", name), ("flagship", "mid", "small", "unknown"), name)
            lo, mid, hi = t["low"], t["mid"], t["high"]
            self.assertTrue(lo[0] <= mid[0] <= hi[0] and lo[1] <= mid[1] <= hi[1], name)
            self.assertTrue(all(a < tot for tot, a in (lo, mid, hi)), name)
        for f in report.SIZES["families"]:
            self.assertIn(f["tier"], report.SIZES["tiers"], f["pattern"])
        # the newest-first patterns must win over the generic ones
        self.assertEqual(report.size_tier("anthropic/claude-opus-4.6"), "claude-opus-5")
        self.assertEqual(report.tier_pairs("claude-opus-5", "anthropic/claude-opus-4.6")["low"][0], 800)   # floor 433 is below

    def test_subagent_lever_moves_to_same_makers_mid_row(self):
        self.assertEqual(report.subagent_row("anthropic/claude-opus-5.5"), "claude-sonnet-5")
        self.assertEqual(report.subagent_row("openai/gpt-6.2-astra"), "gpt-6-sol")
        self.assertEqual(report.subagent_row("x-ai/grok-5"), "mid")

    def test_dated_name_rule_follows_call_date(self):
        m = "openai/codex-auto-review"
        self.assertEqual(report.size_tier(m, "2026-08-04T23:59:00+00:00"), "gpt-terra")    # GPT-5.4 period
        self.assertEqual(report.size_tier(m, "2026-08-05T00:00:00+00:00"), "codex-auto-review")
        self.assertEqual(report.size_tier(m), "codex-auto-review")                         # no date: current row
        early = report.estimate_call(_call(model=m, created_at="2026-07-01T12:00:00+00:00"))
        late = report.estimate_call(_call(model=m, created_at="2026-09-01T12:00:00+00:00"))
        self.assertEqual((early["tier"], late["tier"]), ("gpt-terra", "codex-auto-review"))
        self.assertGreater(early["mid"], late["mid"])

    def test_published_floor_raises_total_only(self):
        plain = report.tier_pairs("small")
        lite = report.tier_pairs("small", "google/gemini-3.1-flash-lite")
        self.assertEqual(lite["low"], (124, plain["low"][1]))
        self.assertEqual(lite["mid"], (124, plain["mid"][1]))
        self.assertEqual(lite["high"], plain["high"])
        self.assertEqual(report.tier_pairs("mid", "anthropic/claude-sonnet-4.6")["low"][0], 405)
        self.assertEqual(report.tier_pairs("flagship", "anthropic/claude-opus-4.6"), report.tier_pairs("flagship"))
        self.assertEqual(report.tier_pairs("mid", "someone/unknown"), report.tier_pairs("mid"))


class ClaudeCodeImport(unittest.TestCase):
    def setUp(self):
        self.calls, self.st = ui.parse_claude_code(CLAUDE / "-home-dev-alpha" / "s-alpha-1.jsonl")
        self.by = {c.call_id.split(":")[1]: c for c in self.calls}

    def test_one_record_per_response(self):
        self.assertEqual(sorted(self.by), ["msg_A", "msg_B", "msg_E"])
        self.assertEqual(self.st.duplicates, 2)          # msg_A was written as three lines

    def test_cached_tokens_added_back(self):
        a = self.by["msg_A"]
        self.assertEqual(a.tokens_prompt, 12 + 4000 + 30000)
        self.assertEqual(a.tokens_cached, 30000)
        self.assertEqual(a.tokens_cache_write, 4000)
        self.assertEqual(a.tokens_out, 350)
        self.assertEqual(a.tokens_reasoning, 120)

    def test_names_provider_and_time(self):
        a = self.by["msg_A"]
        self.assertEqual(a.model, "anthropic/claude-opus-5.5")
        self.assertEqual(a.provider, "Anthropic")
        self.assertIn(a.provider, tc.PROVIDER_ZONES)
        self.assertEqual(a.created_at, "2026-11-02T09:00:04+00:00")   # the first line's own timestamp

    def test_skips_are_counted_not_fatal(self):
        self.assertEqual(self.st.skipped, 3)
        self.assertEqual(self.st.skipped_reasons, {"synthetic or API error message": 2, "bad JSON": 1})

    def test_numbers_only(self):
        blob = json.dumps([ui.as_dict(c) for c in self.calls])
        for text in ("refactor", "script", "/home/dev"):
            self.assertNotIn(text, blob)

    def test_subagent_file(self):
        calls, _ = ui.parse_claude_code(CLAUDE / "-home-dev-alpha" / "sess-1" / "subagents" / "agent-1.jsonl")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].subagent)
        self.assertEqual(calls[0].model, "anthropic/claude-haiku-5.5")
        self.assertEqual(calls[0].tokens_prompt, 900)

    def test_provider_override(self):
        calls, _ = ui.parse_claude_code(CLAUDE / "-home-dev-alpha" / "s-alpha-1.jsonl", provider="Amazon Bedrock")
        self.assertEqual({c.provider for c in calls}, {"Amazon Bedrock"})


class CodexImport(unittest.TestCase):
    def test_usage_records_preferred_and_match_codex_totals(self):
        path = CODEX / "2026" / "11" / "02" / "rollout-new.jsonl"
        calls, st = ui.parse_codex(path)
        self.assertEqual(len(calls), 2)
        self.assertEqual({c.call_id for c in calls}, {"codex:resp_1", "codex:resp_2"})
        own = ui.codex_logged_totals(path)
        self.assertEqual(sum(c.tokens_prompt for c in calls), own["input_tokens"])
        self.assertEqual(sum(c.tokens_out for c in calls), own["output_tokens"])
        self.assertEqual(sum(c.tokens_cached for c in calls), own["cached_input_tokens"])
        second = next(c for c in calls if c.call_id == "codex:resp_2")
        self.assertEqual((second.tokens_prompt, second.tokens_cached), (18800, 16000))   # input already includes cache
        self.assertEqual(second.model, "openai/gpt-6.2-astra")
        self.assertEqual(second.provider, "OpenAI")

    def test_token_count_fallback_skips_repeated_totals(self):
        path = CODEX / "2026" / "11" / "02" / "rollout-old.jsonl"
        calls, st = ui.parse_codex(path)
        self.assertEqual(len(calls), 2)
        self.assertEqual(st.duplicates, 1)
        own = ui.codex_logged_totals(path)
        self.assertEqual(sum(c.tokens_prompt for c in calls), own["input_tokens"])
        self.assertEqual({c.model for c in calls}, {"openai/gpt-5.4"})

    def test_self_check_against_logged_totals(self):
        for name in ("rollout-new.jsonl", "rollout-old.jsonl"):
            _calls, st = ui.parse_codex(CODEX / "2026" / "11" / "02" / name)
            self.assertEqual((st.totals_checked, st.totals_off), (1, 0), name)
        src = (CODEX / "2026" / "11" / "02" / "rollout-old.jsonl").read_text(encoding="utf-8")
        lines = [json.loads(x) for x in src.splitlines() if x.strip()]
        totals = [o["payload"]["info"]["total_token_usage"] for o in lines
                  if isinstance(o.get("payload"), dict) and isinstance(o["payload"].get("info"), dict)
                  and isinstance(o["payload"]["info"].get("total_token_usage"), dict)]

        def parse(objs):
            d = Path(tempfile.mkdtemp()) / "rollout.jsonl"
            d.write_text("\n".join(json.dumps(o) for o in objs) + "\n", encoding="utf-8")
            return ui.parse_codex(d)

        # A forked session's total starts from the parent's count: that baseline is not this file's usage.
        for t in totals:
            t["input_tokens"] += 5_000_000
        calls, st = parse(lines)
        self.assertEqual((len(calls), st.totals_checked, st.totals_off), (2, 1, 0))
        # A total that grows by more than the calls did is flagged, not fatal.
        totals[-1]["input_tokens"] += 50_000
        calls, st = parse(lines)
        self.assertEqual((len(calls), st.totals_checked, st.totals_off), (2, 1, 1))


class GoogleAgentsImport(unittest.TestCase):
    def test_gemini_cli_adds_thoughts_and_tool_tokens(self):
        files = ui.session_files([GEMINI], "gemini-cli")
        self.assertEqual(len(files), 1)
        calls, st = ui.parse_gemini_cli(files[0])
        first = next(c for c in calls if c.call_id.endswith(":g1"))
        # Gemini's total is input + output + thoughts + tool: thinking is outside the output count.
        self.assertEqual((first.tokens_prompt, first.tokens_cached, first.tokens_out, first.tokens_reasoning),
                         (12000 + 500, 8000, 400 + 600, 600))
        self.assertEqual((first.model, first.provider, first.agent), ("google/gemini-3-flash-preview", "Google", "gemini-cli"))
        self.assertEqual(len(calls), 2)

    def test_antigravity_adds_cache_reads_and_reads_one_transcript(self):
        files = ui.session_files([AGY], "antigravity")
        self.assertEqual([f.name for f in files], ["transcript_full.jsonl"])   # transcript.jsonl repeats it
        calls, _st = ui.parse_antigravity(files[0])
        neon = next(c for c in calls if c.model == "google/gemini-4-neon")     # effort suffix dropped
        self.assertEqual((neon.tokens_prompt, neon.tokens_cached, neon.tokens_out), (153000, 150000, 900))
        opus = next(c for c in calls if c.model_raw == "claude-opus-5-5-high")
        self.assertEqual((opus.model, opus.provider), ("anthropic/claude-opus-5.5", "Google"))
        self.assertEqual(report.size_tier("google/gemini-4-neon"), "gemini-4-neon")


class RangeCombination(unittest.TestCase):
    def test_independent_bands_combine_in_quadrature(self):
        # size x2 either way, serving x2 either way: each factor alone spans 4x, both together 2^sqrt2 each side
        lo, hi = report.combine_bands(50, 50, 100, 200, 200)
        self.assertAlmostEqual(lo, 100 / 2 ** math.sqrt(2), places=6)
        self.assertAlmostEqual(hi, 100 * 2 ** math.sqrt(2), places=6)
        # no size uncertainty (a published model): the serving band is unchanged
        lo, hi = report.combine_bands(100, 40, 100, 300, 100)
        self.assertAlmostEqual(lo, 40.0)
        self.assertAlmostEqual(hi, 300.0)

    def test_combined_range_sits_inside_the_old_envelope(self):
        e = report.estimate_call(_call())
        self.assertLess(e["env_lo"], e["lo"])
        self.assertLess(e["lo"], e["mid"])
        self.assertLess(e["mid"], e["hi"])
        self.assertLess(e["hi"], e["env_hi"])


class Timing(unittest.TestCase):
    def _write(self, rows) -> Path:
        d = Path(tempfile.mkdtemp()) / "s.jsonl"
        d.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return d

    def test_claude_streaming_usage_and_missing_ids(self):
        def block(count, **ids):
            return {"type": "assistant", "message": {"model": "claude-sonnet-4-5", **ids,
                                                    "usage": {"input_tokens": 2, "output_tokens": count}}}
        calls, _ = ui.parse_claude_code(self._write([block(1, id="x"), block(9, id="x"), block(3), block(4)]))
        self.assertEqual([c.tokens_out for c in calls], [9, 3, 4])

    def test_claude_code_request_to_last_block(self):
        usage = {"input_tokens": 5, "cache_read_input_tokens": 1000, "output_tokens": 500}
        msg = lambda kind: {"id": "msg_T", "model": "claude-opus-5-5", "usage": usage, "content": [{"type": kind}]}   # noqa: E731
        rows = [{"type": "api-request", "timestamp": "2026-12-01T10:00:00.000Z"},
                {"type": "assistant", "timestamp": "2026-12-01T10:00:02.000Z", "requestId": "r1", "message": msg("thinking")},
                {"type": "assistant", "timestamp": "2026-12-01T10:00:05.000Z", "requestId": "r1", "message": msg("text")},
                {"type": "assistant", "timestamp": "2026-12-01T10:00:09.000Z", "requestId": "r2",
                 "message": {**msg("text"), "id": "msg_U"}}]            # no request line of its own: untimed
        calls, _ = ui.parse_claude_code(self._write(rows))
        by = {c.call_id.split(":")[1]: c for c in calls}
        self.assertEqual(by["msg_T"].generation_time_ms, 5000.0)
        self.assertIsNone(by["msg_U"].generation_time_ms)

    def test_untimed_calls_take_their_models_median(self):
        timed = [_call(call_id=f"t:{i}", tokens_out=1000, generation_time_ms=10_000.0) for i in range(5)]
        untimed = _call(call_id="t:u", tokens_out=300)
        table = report.speed_table(timed + [untimed])
        self.assertEqual(table[untimed.model]["tps"], 100)
        filled, how = report.fill_speeds(timed + [untimed], table)
        self.assertEqual(next(c for c in filled if c.call_id == "t:u").generation_time_ms, 3000.0)
        self.assertEqual(how, {"timed": 5, "model speed": 1})
        # A model with no timed calls falls back to the public table.
        want = report.SPEEDS["models"]["anthropic/claude-opus-5.5"]
        pub = report.speed_table([_call(call_id="g", model="anthropic/claude-opus-5.5", tokens_out=500)])
        self.assertEqual(pub["anthropic/claude-opus-5.5"]["tps"], want["tps"])
        # A model the benchmark does not cover gets no speed, so the estimator widens its range.
        self.assertEqual(report.speed_table([_call(call_id="n", model="google/gemini-4-neon", tokens_out=500)]), {})


class OpenRouterImport(unittest.TestCase):
    def test_activity_csv(self):
        calls, st = ui.parse_openrouter(OR_CSV)
        self.assertEqual(len(calls), 2)
        self.assertEqual(st.duplicates, 1)
        ds = next(c for c in calls if c.model.startswith("deepseek"))
        self.assertEqual(ds.provider, "DeepInfra")           # the upstream provider, never "OpenRouter"
        self.assertEqual(ds.generation_time_ms, 9000)
        self.assertAlmostEqual(ds.logged_cost_usd, 0.0021)
        self.assertEqual(report.call_cost(ds), (0.0021, "billed"))


class Discovery(unittest.TestCase):
    def test_home_folders(self):
        with tempfile.TemporaryDirectory() as home:
            h = Path(home)
            (h / ".claude" / "projects").mkdir(parents=True)
            (h / ".codex" / "sessions").mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME")}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ui, "_home", return_value=h):
                self.assertEqual(ui.claude_dirs(), [(h / ".claude" / "projects").resolve()])
                self.assertEqual(ui.codex_dirs(), [(h / ".codex" / "sessions").resolve()])
            with mock.patch.dict(os.environ, {**env, "CLAUDE_CONFIG_DIR": str(FIX / "claude")}, clear=True), \
                    mock.patch.object(ui, "_home", return_value=h):
                self.assertEqual(ui.claude_dirs()[0], CLAUDE.resolve())

    def test_cache_rereads_only_changed_files(self):
        with tempfile.TemporaryDirectory() as d:
            store = ui.UsageStore(Path(d) / "c.sqlite")
            files = {"claude-code": ui.session_files([CLAUDE]), "codex": ui.session_files([CODEX])}
            first = ui.import_files(store, files)
            second = ui.import_files(store, files)
            self.assertEqual(first.files_read, 4)
            self.assertEqual((second.files_read, second.files_cached), (0, 4))
            self.assertEqual(sorted(c.call_id for c in first.calls), sorted(c.call_id for c in second.calls))
            self.assertEqual(second.stats["claude-code"].duplicates, first.stats["claude-code"].duplicates)
            store.close()


class Offline(unittest.TestCase):
    GEN = {"model": "deepseek/deepseek-v3.1", "provider_name": "DeepInfra", "created_at": "2026-11-04T12:00:00+00:00",
           "native_tokens_prompt": 24000, "native_tokens_cached": 20000, "native_tokens_completion": 600}

    def test_offline_makes_no_request_and_matches_annual_fallback(self):
        with mock.patch.object(urllib.request, "urlopen", side_effect=_no_network):
            off = tc.footprint(dict(self.GEN), offline=True)
        with mock.patch.object(tc.grid, "intensity", return_value=None):
            ref = tc.footprint(dict(self.GEN))
        self.assertEqual((off.usage_g_low, off.usage_g_mid, off.usage_g_high),
                         (ref.usage_g_low, ref.usage_g_mid, ref.usage_g_high))
        self.assertTrue(all(z["source"].startswith("fallback") for z in off.zones if z["carbonIntensity"]))

    def test_fresh_install_resolves_provider_regions_offline(self):
        import re as _re
        regions = set(_re.findall(r'"((?:aws|gcp|azure):[a-z0-9-]+)"', (Path(tc.DATA) / "provider_zones.json").read_text()))
        with mock.patch.object(grid, "data_centers", return_value={}):
            for r in regions:
                self.assertNotIn(":", grid.resolve_zone(r, offline=True), r)
            with mock.patch.object(urllib.request, "urlopen", side_effect=_no_network):
                f = tc.footprint({**self.GEN, "model": "anthropic/claude-sonnet-5.5", "provider_name": "Amazon Bedrock"},
                                 total_b=700, active_b=35, offline=True)
        self.assertGreater(f.usage_g_mid, 0)

    def test_fallback_agrees_with_cached_map(self):
        dc = grid.data_centers(offline=True)
        for k, zone in grid.REGION_FALLBACK.items():
            if k in dc:
                self.assertEqual(dc[k]["zoneKey"], zone, k)

    def test_env_switch_and_override(self):
        with mock.patch.dict(os.environ, {"GPT_OFFLINE": "1"}):
            self.assertTrue(grid.is_offline())
            with mock.patch.object(urllib.request, "urlopen", side_effect=_no_network):
                self.assertIsNone(grid.intensity("GB", "2026-11-04T12:00:00Z"))
            with grid.offline_mode(False):
                self.assertFalse(grid.is_offline())
        with mock.patch.dict(os.environ, {"GPT_OFFLINE": ""}):
            self.assertFalse(grid.is_offline())


def _call(**kw) -> ui.Call:
    base = dict(call_id="t:1", agent="claude-code", model_raw="x", model="anthropic/claude-opus-5.5",
                provider="Anthropic", created_at="2026-11-02T09:00:00+00:00", tokens_prompt=40000,
                tokens_cached=30000, tokens_cache_write=4000, tokens_out=300, session_hash="s", project_hash="p")
    base.update(kw)
    return ui.Call(**base)


class Estimation(unittest.TestCase):
    def test_open_weight_call_matches_footprint(self):
        c = _call(model="deepseek/deepseek-v3.1", provider="DeepInfra", tokens_cache_write=0, agent="openrouter")
        e = report.estimate_call(c)
        gen, usage = report._gen(c, {})
        f = tc.footprint(gen, usage=usage, offline=True)
        # combine_bands recomputes the band in log space, so allow last-digit rounding.
        for got, want in zip((e["lo"], e["mid"], e["hi"]), (f.usage_g_low, f.usage_g_mid, f.usage_g_high)):
            self.assertAlmostEqual(got, want, delta=1e-12 * want)
        self.assertEqual(e["kind"], "published")
        self.assertTrue(e["located"])

    def test_closed_model_range_spans_both_size_runs(self):
        c = _call()
        e = report.estimate_call(c)
        gen, usage = report._gen(c, {})
        pairs = report.tier_pairs(report.size_tier(c.model), c.model)
        lo = tc.footprint(gen, *pairs["low"], usage=usage, offline=True, size_scenario=True)
        mid = tc.footprint(gen, *pairs["mid"], usage=usage, offline=True, size_scenario=True)
        hi = tc.footprint(gen, *pairs["high"], usage=usage, offline=True, size_scenario=True)
        point = tc.footprint(gen, *pairs["mid"], usage=usage, offline=True)
        self.assertEqual(point.energy_wh, mid.energy_wh)
        self.assertLess(point.energy_wh_low, mid.energy_wh_low)
        self.assertGreater(point.energy_wh_high, mid.energy_wh_high)
        self.assertIn("EcoLogits", e["energy_method"])
        self.assertIsNone(mid.provenance["range_coverage"])
        self.assertIn("Scenario range without validated coverage", mid.summary())
        self.assertEqual((e["env_lo"], e["mid"], e["env_hi"]), (lo.usage_g_low, mid.usage_g_mid, hi.usage_g_high))
        self.assertEqual((e["lo"], e["hi"]), report.combine_bands(lo.usage_g_mid, mid.usage_g_low, mid.usage_g_mid,
                                                                  mid.usage_g_high, hi.usage_g_mid))
        self.assertLess(e["lo"], e["mid"])
        self.assertLess(e["mid"], e["hi"])
        self.assertEqual((e["kind"], e["tier"]), ("estimated", report.size_tier(c.model)))
        self.assertIn("[estimated size]", mid.summary())

    def test_mixed_accounting(self):
        gen, _ = report._gen(_call(), {})
        def intensity(zone, at):
            return dict(zone=zone, source="fixture", carbonIntensity=100, basis="lifecycle",
                        accounting="consumption" if zone == "GB" else "production")
        with mock.patch.object(tc, "grid_intensity", intensity):
            fp = tc.footprint(gen, 1600, 100, zones=["GB", "DE"], offline=True)
        self.assertEqual(fp.provenance["grid_accounting"], ["consumption", "production"])
        self.assertTrue(any("mix production and consumption" in note for note in fp.notes))

    def test_totals_add_low_mid_high_separately(self):
        calls = [_call(call_id=f"t:{i}", tokens_prompt=20000 + 5000 * i) for i in range(3)]
        est = {c.call_id: report.estimate_call(c) for c in calls}
        rep = report.build_report(calls, est, [], sources=[], skipped={}, names=None, share=False, notes=[], method="m")
        for k in ("lo", "mid", "hi", "emb", "emb_lo", "emb_hi"):
            self.assertAlmostEqual(rep["total"][k], sum(e[k] for e in est.values()), delta=1e-5 * rep["total"][k])

    def test_guessed_sizes_are_kept_apart_from_published_ones(self):
        calls = [_call(call_id="a"), _call(call_id="b", model="deepseek/deepseek-v3.1", provider="DeepInfra")]
        est = {c.call_id: report.estimate_call(c) for c in calls}
        rep = report.build_report(calls, est, [], sources=[], skipped={}, names=None, share=False, notes=[], method="m")
        sizes = rep["by_size_basis"]
        self.assertEqual((sizes["published"]["calls"], sizes["estimated"]["calls"]), (1, 1))
        for k in ("lo", "mid", "hi"):
            self.assertAlmostEqual(sizes["published"][k], est["b"][k], delta=1e-5 * est["b"][k])
            self.assertAlmostEqual(sizes["estimated"][k], est["a"][k], delta=1e-5 * est["a"][k])
        self.assertAlmostEqual(rep["estimated_share"], est["a"]["mid"] / rep["total"]["mid"], places=3)
        self.assertFalse(any("power limit" in n for n in rep["notes"]))
        exported = report.build_procurement_export(rep)["totals"]["by_size_basis"]
        self.assertEqual(exported["estimated"]["calls"], 1)

    def test_impossible_gpu_power_is_reported(self):
        c = _call(model="mistralai/mixtral-8x7b-instruct", provider="DeepInfra", tokens_cache_write=0)
        e = report.estimate_call(c)
        self.assertGreater(e["power_share"], 1)
        rep = report.build_report([c], {c.call_id: e}, [], sources=[], skipped={}, names=None, share=False, notes=[], method="m")
        self.assertTrue(any("mixtral-8x7b" in n and "power limit" in n for n in rep["notes"]))
        gen, usage = report._gen(c, {})
        self.assertTrue(any("cannot sustain" in n for n in tc.footprint(gen, usage=usage, offline=True).notes))

    def test_closed_model_embodied_range_includes_its_size_range(self):
        e = report.estimate_call(_call(model="anthropic/claude-opus-4.6"))
        self.assertEqual(e["kind"], "estimated")
        fixed = tc.footprint(report._gen(_call(model="anthropic/claude-opus-4.6"), {})[0], offline=True,
                             total_b=e["size_pairs"]["mid"][0], active_b=e["size_pairs"]["mid"][1], size_scenario=True)
        self.assertAlmostEqual(e["emb"], fixed.embodied_g)
        self.assertLess(e["emb_lo"], fixed.embodied_g_low)
        self.assertGreater(e["emb_hi"], fixed.embodied_g_high)

    def test_token_type_split_adds_up(self):
        calls = [_call(call_id=f"s:{i}", tokens_prompt=40000, tokens_cached=30000 - 10000 * i,
                       tokens_cache_write=5000 * i, tokens_out=800, tokens_reasoning=200 * i) for i in range(3)]
        est = {c.call_id: report.estimate_call(c) for c in calls}
        rep = report.build_report(calls, est, [], sources=[], skipped={}, names=None, share=False, notes=[], method="m")
        t = rep["total"]
        self.assertEqual(rep["split_types"], ["fresh", "cache_write", "cache_read", "output"])
        self.assertAlmostEqual(sum(t["g_split"]), t["mid"], delta=1e-4 * t["mid"])
        self.assertAlmostEqual(sum(t["usd_split"]), t["usd"], delta=1e-6)
        self.assertGreater(t["g_split"][1], 0)                      # cache writes get their share of prefill
        self.assertLessEqual(t["wh_lo"], t["wh_mid"])
        self.assertLessEqual(t["wh_mid"], t["wh_hi"])
        self.assertTrue(any("Location-based" in b for b in rep["basis"]))

    def test_list_price_cost(self):
        c = _call(tokens_prompt=1_000_000, tokens_cached=600_000, tokens_cache_write=100_000, tokens_out=10_000)
        p = report.list_price(c.model)
        want = (300_000 * p["input"] + 600_000 * p["cache_read"] + 100_000 * p["cache_write"] + 10_000 * p["output"]) / 1e6
        usd, basis = report.call_cost(c)
        self.assertAlmostEqual(usd, want)
        self.assertEqual(basis, "list")


class Levers(unittest.TestCase):
    def test_sensitivity(self):
        c = _call(subagent=True, tokens_out=100, generation_time_ms=500)
        lever = report.find_levers([c], output_multiplier=2)[0]
        gen, _ = report._gen(c, lever.variants[c.call_id])
        self.assertEqual(gen["native_tokens_completion"], 200)
        self.assertNotIn("generation_time", gen)
        base = {c.call_id: dict(lo=8, mid=10, hi=12)}
        alt = {c.call_id: dict(lo=4, mid=5, hi=6)}
        result = report.lever_savings(lever, base, alt, 10, retry_rate=0.5)
        self.assertEqual(result["saved_g"], [2, 2.5, 3])
        self.assertIn("100.0%", result["caveat"])
        lever.key = "warm_cache"
        self.assertEqual(report.lever_savings(lever, base, alt, 10, cache_overhead=1)["saved_g"][1], 0)

    def test_cache_rebuild_after_pause(self):
        calls, _ = ui.parse_claude_code(CLAUDE / "-home-dev-alpha" / "s-alpha-1.jsonl")
        levers = {lv.key: lv for lv in report.find_levers(calls)}
        self.assertIn("warm_cache", levers)
        (cid, v), = levers["warm_cache"].variants.items()
        self.assertTrue(cid.startswith("claude-code:msg_E"))
        self.assertEqual(v, {"cached": 36005 - 5, "cache_write": 0})

    def test_subagent_and_compaction_levers(self):
        sub = _call(call_id="t:sub", subagent=True)
        small_sub = _call(call_id="t:haiku", subagent=True, model="anthropic/claude-haiku-5.5")
        big = _call(call_id="t:big", tokens_prompt=200_000, tokens_cached=180_000, tokens_cache_write=10_000)
        levers = {lv.key: lv for lv in report.find_levers([sub, small_sub, big])}
        self.assertEqual(set(levers["subagent_mid_tier"].variants), {"t:sub"})
        self.assertEqual(levers["compact_context"].variants["t:big"],
                         {"prompt": 100_000, "cached": 90_000, "cache_write": 5_000})
        base = {c.call_id: report.estimate_call(c) for c in (sub, big)}
        for lv in levers.values():
            alt = {cid: report.estimate_call(next(c for c in (sub, small_sub, big) if c.call_id == cid), v)
                   for cid, v in lv.variants.items()}
            s = report.lever_savings(lv, base, alt, sum(e["mid"] for e in base.values()))
            self.assertGreater(s["saved_g"][1], 0)
            self.assertLessEqual(s["saved_g"][0], s["saved_g"][2])


class EndToEnd(unittest.TestCase):
    def _run(self, *extra) -> tuple[str, dict]:
        d = tempfile.mkdtemp()
        args = ["--yes", "--no-cache", "--claude-dir", str(CLAUDE), "--codex-dir", str(CODEX),
                "--gemini-dir", str(GEMINI), "--antigravity-dir", str(AGY),
                "--no-pi", "--no-opencode",
                "--openrouter-csv", str(OR_CSV), "--out", d, *extra]
        with mock.patch.object(urllib.request, "urlopen", side_effect=_no_network), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(report.main(args), 0)
        return (Path(d) / "report.html").read_text(encoding="utf-8"), json.loads((Path(d) / "report.json").read_text(encoding="utf-8"))

    def test_report_numbers(self):
        _html, rep = self._run()
        self.assertEqual(rep["total"]["calls"], 3 + 1 + 2 + 2 + 2 + 2 + 2)
        self.assertEqual({s["agent"]: s["calls"] for s in rep["sources"]},
                         {"Claude Code": 4, "Codex CLI": 4, "Gemini CLI": 2, "Antigravity CLI": 2, "OpenRouter": 2})
        self.assertLessEqual(rep["total"]["lo"], rep["total"]["mid"])
        self.assertLessEqual(rep["total"]["mid"], rep["total"]["hi"])
        models = {m["model"]: m for m in rep["models"]}
        self.assertEqual(models["deepseek/deepseek-v3.1"]["kind"], "published")
        self.assertEqual(models["deepseek/deepseek-v3.1"]["located_calls"], 1)
        self.assertEqual(models["anthropic/claude-opus-5.5"]["kind"], "estimated")
        self.assertIn("warm_cache", {a["key"] for a in rep["advice"] + rep["advice_other"]})
        self.assertEqual(rep["coverage"], list(tc.RANGE_COVERAGE))
        self.assertEqual(rep["coverage_outside"], tc.OUTSIDE_RANGE_COVERAGE)

    def test_html_is_inert_and_self_contained(self):
        html, rep = self._run()
        csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html).group(1)
        self.assertIn("default-src 'none'", csp)
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(scripts), 1)
        sha = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
        self.assertIn(f"'sha256-{sha}'", csp)
        self.assertNotRegex(html, r'(?:src|href|action)\s*=\s*"(?:https?:)?//')   # nothing loaded from elsewhere
        data = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', html, re.S).group(1)
        self.assertNotIn("<", data)
        self.assertEqual(json.loads(data)["total"], rep["total"])
        # Log text never reaches the report, and a value carrying markup stays escaped data.
        for text in ("alert", "onerror", "refactor"):
            self.assertNotIn(text, html)
        self.assertNotIn("<b>app</b>", html)

    def test_project_names_and_share_export(self):
        _h, rep = self._run()
        self.assertTrue(all(re.fullmatch(r"project [0-9a-f]{6}", p["project"]) for p in rep["projects"]))
        _h, named = self._run("--project-names")
        self.assertIn("alpha", {p["project"] for p in named["projects"]})
        html, shared = self._run("--share")
        self.assertEqual({p["project"] for p in shared["projects"]}, {"Project A", "Project B", "Project C", "Project D", "Project E"})
        self.assertEqual(set(shared["series"]), {"week"})
        self.assertTrue(all(s["when"].startswith("week of ") for s in shared["sessions"]))
        self.assertNotIn("T", shared["generated"])
        self.assertNotIn("alpha", html)


if __name__ == "__main__":
    unittest.main()
