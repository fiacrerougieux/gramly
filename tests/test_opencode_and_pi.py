"""Tests for OpenCode (SQLite + JSON) and pi usage importers in usage_import.py and report.py."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import report
import usage_import as ui


def _make_opencode_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            directory TEXT,
            parent_id TEXT,
            title TEXT,
            time_created INTEGER
        );
        CREATE TABLE message (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            time_created INTEGER,
            data TEXT
        );
    """)
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?)",
        ("ses_main", "/Users/dev/webapp", None, "Refactor auth", 1765411200000),
    )
    conn.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?)",
        ("ses_sub", "/Users/dev/webapp", "ses_main", "Subagent check", 1765411260000),
    )
    msg_main = {
        "role": "assistant",
        "providerID": "anthropic",
        "modelID": "claude-sonnet-4-6",
        "cost": 0.015,
        "tokens": {
            "total": 3700,
            "input": 600,
            "output": 300,
            "reasoning": 100,
            "cache": {"read": 2500, "write": 200},
        },
        "time": {"created": 1765411200000, "completed": 1765411205000},
    }
    msg_sub = {
        "role": "assistant",
        "providerID": "openrouter",
        "modelID": "deepseek/deepseek-v3.1",
        "tokens": {
            "input": 1000,
            "output": 400,
            "reasoning": 0,
            "cache": {"read": 500, "write": 0},
        },
        "time": {"created": 1765411260000, "completed": 1765411264000},
    }
    msg_local = {
        "role": "assistant",
        "providerID": "ollama",
        "modelID": "qwen3:32b",
        "tokens": {"input": 500, "output": 100},
    }
    conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("msg_1", "ses_main", 1765411200000, json.dumps(msg_main)))
    conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("msg_2", "ses_sub", 1765411260000, json.dumps(msg_sub)))
    conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("msg_3", "ses_main", 1765411270000, json.dumps(msg_local)))
    conn.commit()
    conn.close()


class OpenCodeAndPiImportTests(unittest.TestCase):
    def test_opencode_sqlite_and_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "opencode.db"
            _make_opencode_db(db_path)

            export_path = root / "exported-thread.json"
            export_path.write_text(json.dumps({
                "info": {"id": "ses_exp", "directory": "/Users/dev/cli"},
                "messages": [
                    {"info": {"id": "m_u", "role": "user"}},
                    {
                        "info": {
                            "id": "m_a",
                            "role": "assistant",
                            "providerID": "openai",
                            "modelID": "gpt-5.4",
                            "tokens": {
                                "total": 2000,
                                "input": 1200,
                                "output": 300,
                                "reasoning": 100,
                                "cache": {"read": 400, "write": 0},
                            },
                            "time": {"created": 1765412000000, "completed": 1765412003000},
                        },
                    },
                ],
            }), encoding="utf-8")

            files = ui.session_files([root], "opencode")
            self.assertEqual(set(files), {db_path, export_path})

            names: dict[str, str] = {}
            calls, st = ui.parse_opencode(db_path, names=names)
            self.assertEqual(len(calls), 2)
            self.assertEqual(st.skipped_reasons.get("local model call"), 1)
            by_id = {c.call_id: c for c in calls}
            c1 = by_id["opencode:ses_main:msg_1"]
            self.assertEqual(c1.model, "anthropic/claude-sonnet-4.6")
            self.assertEqual(c1.provider, "Anthropic")
            self.assertEqual(c1.tokens_prompt, 3300)  # 600 + 2500 + 200
            self.assertEqual(c1.tokens_cached, 2500)
            self.assertEqual(c1.tokens_cache_write, 200)
            self.assertEqual(c1.tokens_out, 400)      # 300 + 100 reasoning
            self.assertEqual(c1.tokens_reasoning, 100)
            self.assertEqual(c1.generation_time_ms, 5000.0)
            self.assertFalse(c1.subagent)
            self.assertEqual(c1.logged_cost_usd, 0.015)

            c2 = by_id["opencode:ses_sub:msg_2"]
            self.assertEqual(c2.model, "deepseek/deepseek-v3.1")
            self.assertIsNone(c2.provider)
            self.assertTrue(c2.subagent)

            exp_calls, _ = ui.parse_opencode(export_path)
            self.assertEqual(len(exp_calls), 1)
            self.assertEqual(exp_calls[0].model, "openai/gpt-5.4")
            self.assertEqual(exp_calls[0].tokens_prompt, 1600)
            self.assertEqual(exp_calls[0].tokens_out, 400)

            # End-to-end offline report generation with --opencode-dir
            out_dir = root / "out"
            rc = report.main([
                "--no-claude", "--no-codex", "--no-gemini", "--no-antigravity", "--no-pi",
                "--opencode-dir", str(root), "--no-cache", "--yes", "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["total"]["calls"], 3)
            self.assertGreater(rep["total"]["mid"], 0)

    def test_pi_parser_and_report_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pfile = root / "demo" / "pi-1.jsonl"
            pfile.parent.mkdir(parents=True)
            pfile.write_text("\n".join([
                json.dumps({"type": "session", "id": "p1", "timestamp": "2026-12-10T12:00:00Z", "cwd": "/Users/dev/demo"}),
                json.dumps({
                    "type": "message",
                    "id": "m2",
                    "timestamp": "2026-12-10T12:00:04Z",
                    "message": {
                        "role": "assistant",
                        "model": "deepseek/deepseek-v3.1",
                        "provider": "DeepSeek",
                        "usage": {"input": 2000, "cacheRead": 500, "cacheWrite": 100, "output": 400},
                    },
                }),
                json.dumps({
                    "type": "message",
                    "id": "m3",
                    "timestamp": "2026-12-10T12:00:10Z",
                    "message": {
                        "role": "assistant",
                        "model": "llama3",
                        "provider": "ollama",
                        "usage": {"input": 100, "output": 50},
                    },
                }),
            ]) + "\n", encoding="utf-8")

            calls, st = ui.parse_pi(pfile)
            self.assertEqual(len(calls), 1)
            self.assertEqual(st.skipped_reasons.get("local model call"), 1)
            self.assertEqual(calls[0].model, "deepseek/deepseek-v3.1")
            self.assertEqual(calls[0].provider, "DeepSeek")
            self.assertEqual(calls[0].tokens_prompt, 2600)
            self.assertEqual(calls[0].tokens_cached, 500)
            self.assertEqual(calls[0].tokens_cache_write, 100)
            self.assertEqual(calls[0].tokens_out, 400)


if __name__ == "__main__":
    unittest.main()
