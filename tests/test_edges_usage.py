"""Damaged exports, counter resets, cache migrations and provider attribution."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import advisor
import usage_import as ui
import usage_sources as sources


class UsageEdges(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "export.json"

    def lines(self, *rows):
        self.path.write_text("\n".join(json.dumps(row) for row in rows) + "\n{")
        return self.path

    def test_discovery_overrides(self):
        with (
            patch.object(Path, "home", return_value=self.root),
            patch.dict(
                os.environ,
                dict.fromkeys(
                    [
                        "XDG_CONFIG_HOME",
                        "OPENCODE_DATA_DIR",
                        "XDG_DATA_HOME",
                        "PI_AGENT_DIR",
                        "APPDATA",
                        "LOCALAPPDATA",
                        "GEMINI_CLI_HOME",
                    ],
                    str(self.root),
                ),
                clear=True,
            ),
        ):
            for folder, fn in [
                ("claude/projects", ui.claude_dirs),
                (".gemini/tmp", ui.gemini_dirs),
                (".gemini/antigravity-cli/brain", ui.antigravity_dirs),
                ("sessions", ui.pi_dirs),
                ("opencode", ui.opencode_dirs),
            ]:
                directory = self.root / folder
                directory.mkdir(parents=True)
                self.assertIn(directory, fn())
            self.assertEqual(sources.roots({"env": "PI_AGENT_DIR"}), [self.root])
            self.assertTrue(ui.default_cache_path().is_relative_to(self.root))
            parser = argparse.ArgumentParser()
            sources.arguments(parser)
            self.assertEqual(
                list(sources.discover(parser.parse_args(["--no-copilot"]))), []
            )
        with patch.object(Path, "is_dir", side_effect=OSError):
            self.assertEqual(ui._unique_existing([self.root]), [])
        self.assertIsNone(ui.summarise("pi", [], [self.path]).first)
        msg = self.root / "storage/message/a.json"
        msg.parent.mkdir(parents=True)
        msg.touch()
        self.assertIn(msg, ui.session_files([self.root], "opencode"))

    def test_normalization(self):
        self.assertEqual(ui.model_slug(" ", "openai"), "")
        self.assertIsNone(ui._iso("bad"))
        self.assertEqual(ui._int("n/a"), 0)
        self.assertEqual(ui._infer_maker("grok", "xai"), "x-ai")
        self.assertEqual(ui._infer_maker("llama"), "meta-llama")
        self.assertEqual(ui._infer_maker("devstral"), "mistralai")
        self.assertEqual(ui._norm_provider("custom "), ("custom", False))
        self.assertEqual(ui._google_tool_slug("gpt-5")[1], "openai")
        for bad in [-1, True, 2**53]:
            with self.assertRaises(ValueError):
                sources.number(bad)
        with self.assertRaisesRegex(ValueError, "Empty"):
            sources.counters("openclaw", dict(input=0, output=0))

    def test_broken_and_repeated_messages(self):
        assistant = dict(type="assistant")
        _, stats = ui.parse_claude_code(
            self.lines([], assistant, dict(assistant, message={}))
        )
        self.assertEqual(stats.skipped, 3)
        self.path.write_text("[]")
        self.assertEqual(ui.parse_gemini_cli(self.path)[1].skipped, 1)
        reply = dict(type="gemini", model="gemini-2", tokens={"input": 4}, id="1")
        self.path.write_text(
            json.dumps(dict(messages=[{"type": "gemini"}, reply, reply]))
        )
        calls, stats = ui.parse_gemini_cli(self.path)
        self.assertEqual((len(calls), stats.duplicates, stats.skipped), (1, 1, 1))
        item = dict(type="PLANNER_RESPONSE", model="gemini", output_tokens=3)
        calls, stats = ui.parse_antigravity(
            self.lines({"type": "PLANNER_RESPONSE"}, item, item)
        )
        self.assertEqual((len(calls), stats.skipped), (2, 2))
        # A resumed reader replaying the same physical line must count it once.
        with patch.object(ui, "_lines", return_value=[(1, json.dumps(item))] * 2):
            self.assertEqual(ui.parse_antigravity(self.path)[1].duplicates, 1)

    def test_codex_restart(self):
        usage = dict(input_tokens=2, output_tokens=3)
        row = dict(
            type="token_usage_record",
            payload=dict(
                model="gpt-5", response_id="r", usage=usage, thread_token_usage=usage
            ),
        )
        first = dict(
            row,
            payload=dict(
                row["payload"],
                response_id="first",
                thread_token_usage=dict(input_tokens=20, output_tokens=30),
            ),
        )
        path = self.lines(
            [],
            {"type": "response_item", "payload": {"type": "message", "role": "user"}},
            {"type": "token_usage_record"},
            {"type": "event_msg", "payload": {"type": "token_count", "info": {}}},
            dict(row, payload={"usage": usage}),
            first,
            row,
            row,
        )
        calls, stats = ui.parse_codex(path)
        self.assertEqual((len(calls), stats.duplicates, stats.skipped), (2, 1, 5))
        self.assertEqual(ui.codex_logged_totals(path), usage)
        path = self.lines(
            {"type": "session_meta", "payload": {"model_provider": "ollama"}}, row
        )
        self.assertFalse(ui.parse_codex(path)[0])

    def test_pi_and_opencode_provider_defaults(self):
        messages = [
            dict(
                role="assistant",
                id=m,
                model=m,
                tokens=dict(input=1, output=3, reasoning=1, total=4),
                usage={"input": 1},
            )
            for m in ["claude", "gpt-5", "gemini"]
        ]
        batch = [
            {},
            dict(role="assistant"),
            dict(role="assistant", model="x", tokens={}, usage={}),
            *messages,
            messages[0],
        ]
        names = {}
        calls, st = ui.parse_pi(
            self.lines(
                [],
                {},
                dict(type="message"),
                *[dict(type="message", message=m) for m in batch],
            ),
            names=names,
        )
        self.assertTrue(names)
        self.assertEqual(st.duplicates, 1)
        self.assertEqual([c.provider for c in calls], ["Anthropic", "OpenAI", "Google"])
        self.path.write_text(json.dumps({"messages": [None, *batch]}))
        calls, st = ui.parse_opencode(self.path)
        self.assertEqual([c.provider for c in calls], ["Anthropic", "OpenAI", "Google"])
        self.assertEqual(st.duplicates, 1)
        self.assertEqual(sum(c.tokens_out for c in calls), 9)
        for text in ("{", "[]"):
            self.path.write_text(text)
            self.assertEqual(ui.parse_opencode(self.path)[1].skipped, 1)
        self.path.write_text(json.dumps(messages[0]))
        self.assertEqual(len(ui.parse_opencode(self.path)[0]), 1)

    def test_database_recovery(self):
        path = self.root / "test.db"
        path.write_bytes(b"broken sqlite database")
        self.assertEqual(ui.parse_opencode(path)[1].skipped, 1)
        path.unlink()
        with closing(sqlite3.connect(path)) as con:
            con.executescript(
                "CREATE TABLE session(title);CREATE TABLE session_message(id);CREATE TABLE message(id,session_id,data);"
            )
            data = json.dumps(
                dict(
                    role="assistant",
                    model="gpt-5",
                    tokens={"input": 1},
                    path={"cwd": "sample"},
                )
            )
            con.executemany(
                "INSERT INTO message VALUES ('x','s',?)",
                [(v,) for v in ("{", "[]", data, data)],
            )
            con.commit()
        calls, st = ui.parse_opencode(path)
        self.assertEqual((len(calls), st.duplicates, st.skipped), (1, 1, 1))
        with patch.object(sources, "database", return_value=[{"data": "{}"}]):
            self.assertFalse(list(sources.parse("kilo", path, ui.ParseStats())))

    def test_legacy_store_and_progress(self):
        with closing(ui.UsageStore(None)) as store:
            cols = [k for k in ui._CALL_COLS if k != "request_hash"]
            store.db.executescript(
                "DROP TABLE calls;CREATE TABLE calls (call_id TEXT PRIMARY KEY,"
                + ",".join(k for k in cols if k != "call_id")
                + ");"
            )
            store._init()
            store.set_meta("test", "value")
            self.assertEqual(store.get_meta("test"), "value")
            missing = self.root / "missing"
            self.assertIsNone(store.unchanged("missing", missing))
            path = self.lines(
                dict(type="message", message=dict(model="gpt-5", usage={"input": 1}))
            )
            progress = []
            result = ui.import_files(
                store, {"pi": [missing, path]}, progress=progress.append
            )
            self.assertEqual(progress, [1])
            self.assertEqual(len(result.calls), 1)
            self.assertEqual(len(store.calls_for([ui.file_key("pi", path)] * 501)), 1)

    def test_openrouter_fallback_id(self):
        records = [{}, {}, {"model": "gpt-5", "input_tokens": 4}]
        normal = advisor.normalize_record
        with (
            patch.object(advisor, "load_records", return_value=records),
            patch.object(
                advisor,
                "normalize_record",
                side_effect=[ValueError(), normal({}), normal(records[-1])],
            ),
        ):
            calls, stats = ui.parse_openrouter(self.path)
        self.assertEqual((len(calls), stats.skipped), (1, 2))

    def test_telemetry_and_source_rejections(self):
        self.assertIsNone(sources.telemetry({}))
        stats = {}
        self.assertFalse(sources.read({"otel": [self.path]}, stats))
        self.assertEqual(stats["otel"].skipped, 1)
        examples = {
            "otel": [{"attributes": {"gen_ai.usage.input_tokens": 2}}],
            "openclaw": [
                {"type": "session"},
                {},
                {
                    "message": {
                        "role": "assistant",
                        "model": "gpt-5",
                        "provider": "local",
                        "usage": {"input": 1, "output": 1},
                    }
                },
            ],
            "qwen": [{}],
            "kimi": [{}, {"message": {"type": "StatusUpdate", "payload": {}}}],
            "cline": [{}],
            "unknown": [{}],
            "cursor": [
                {
                    "Input (w/o Cache Write)": 1,
                    "Input (w/ Cache Write)": 7,
                    "Model": "gpt",
                    "Date": "x",
                    "Total Tokens": 3,
                    "Cache Read": 0,
                    "Output Tokens": 1,
                }
            ],
        }
        for agent, rows in examples.items():
            st = ui.ParseStats()
            with patch.object(sources, "objects", return_value=rows):
                self.assertFalse(list(sources.parse(agent, self.path, st)), agent)
            if agent in {"unknown", "cursor", "otel", "openclaw"}:
                self.assertEqual(st.skipped, 1, agent)

    def test_copilot_counter_reset(self):
        def checkpoint(n):
            return dict(
                type="session.usage_checkpoint",
                data={
                    "modelMetrics": {
                        "gpt-5": {"usage": {"inputTokens": n, "outputTokens": 1}}
                    }
                },
            )

        self.lines(
            {"type": "session.start", "data": {"sessionId": "s"}},
            {},
            {"type": "session.shutdown", "data": {"usageAccountingWatermarks": [1]}},
            checkpoint(5),
            checkpoint(2),
        )
        stats = ui.ParseStats()
        self.assertEqual(len(list(sources.parse("copilot", self.path, stats))), 1)
        self.assertIn("counter reset", stats.skipped_reasons)

    def test_copilot_counters_restart_with_each_session(self):
        def usage(n):
            return {"inputTokens": n, "outputTokens": 1}

        def checkpoint(n):
            return {"type": "session.usage_checkpoint", "data": {"modelMetrics": {"gpt-5": {"usage": usage(n)}}}}

        def start(sid):
            return {"type": "session.start", "data": {"sessionId": sid}}

        self.lines(start("a"), checkpoint(50), checkpoint(80), start("b"), checkpoint(20))
        stats = ui.ParseStats()
        rows = list(sources.parse("copilot", self.path, stats))
        self.assertEqual([r["excluded"] for r in rows], [51, 30, 21])
        self.assertNotIn("counter reset", stats.skipped_reasons, stats.skipped_reasons)
