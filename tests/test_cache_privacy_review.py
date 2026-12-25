"""Regression tests for the repository review's cache finding: no raw call identity reaches SQLite.

Raw call keys hold session, conversation and response ids, and a Gemini file without a session id is keyed
by its path. The cache must keep only hashes of them, and a cache written by an older schema must be
rewritten so the old rows are not left in the file's free pages.
"""

import json
import os
import re
import sqlite3
import stat
import tempfile
import time
import unittest
from pathlib import Path

import report
import usage_import as ui

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "usage"
SOURCES = {"claude-code": FIX / "claude" / "projects", "codex": FIX / "codex" / "sessions",
           "gemini-cli": FIX / "gemini" / "tmp", "antigravity": FIX / "antigravity" / "brain"}
STORED_ID = re.compile(r"^[a-z-]+:[0-9a-f]{24}$")


def _file_bytes(db: Path) -> bytes:
    """The database and any write-ahead log beside it, as stored on disk."""
    out = b""
    for p in (db, db.with_name(db.name + "-wal")):
        if p.exists():
            out += p.read_bytes()
    return out


def _raw_pieces(call_ids) -> set[str]:
    """The identifying parts of raw call keys: everything after the agent prefix, long enough to be unique."""
    pieces = set()
    for cid in call_ids:
        _agent, _sep, rest = cid.partition(":")
        pieces.add(rest)
        pieces.update(p for p in rest.split(":") if len(p) >= 8)
    return pieces


class StoredCallIdentity(unittest.TestCase):
    def _import(self, d: Path, files: dict) -> Path:
        db = d / "c.sqlite"
        store = ui.UsageStore(db)
        res = ui.import_files(store, files)
        hashes = {c.call_id: ui.call_hash(c) for c in res.calls}
        store.put_estimates("m", "", {cid: (h, {"g": 1.0}) for cid, h in hashes.items()})
        store.close()
        return db

    def test_fixture_sources_keep_only_hashed_ids(self):
        files = {a: ui.session_files([p], a) for a, p in SOURCES.items()}
        raw = []
        for agent, paths in files.items():
            for path in paths:
                calls, _st = ui.PARSERS[agent](path)
                raw += [c.call_id for c in calls]
        self.assertGreater(len(raw), 5)
        with tempfile.TemporaryDirectory() as d:
            db = self._import(Path(d), files)
            con = sqlite3.connect(str(db))
            for table in ("calls", "call_files", "estimates"):
                ids = [r[0] for r in con.execute(f"SELECT call_id FROM {table}")]
                self.assertTrue(ids, table)
                bad = [i for i in ids if not STORED_ID.match(i)]
                self.assertEqual(bad, [], f"unhashed call ids in {table}")
            con.close()
            data = _file_bytes(db)
            leaked = sorted(p for p in _raw_pieces(raw) if p.encode() in data)
            self.assertEqual(leaked, [], "raw call identity found in the cache file")

    def test_gemini_file_without_session_id_does_not_store_its_path(self):
        with tempfile.TemporaryDirectory() as d:
            proj = Path(d) / "tmp" / "acme-secret-client-project" / "chats"
            proj.mkdir(parents=True)
            chat = proj / "session-2026-11-30T10-00-a1b2c3d4.json"
            chat.write_text(json.dumps({"messages": [
                {"id": "m1", "type": "gemini", "timestamp": "2026-11-30T10:00:05Z", "model": "gemini-3-flash-preview",
                 "tokens": {"input": 1200, "output": 300, "cached": 0, "thoughts": 0, "tool": 0}}]}))
            calls, _st = ui.parse_gemini_cli(chat)
            self.assertEqual(len(calls), 1)
            self.assertIn(str(chat), calls[0].call_id)        # the raw key really does hold the path
            db = self._import(Path(d), {"gemini-cli": [chat]})
            data = _file_bytes(db)
            for piece in ("acme-secret-client-project", chat.name, "a1b2c3d4"):
                self.assertNotIn(piece.encode(), data, piece)

    def test_a_call_in_two_files_is_still_stored_once(self):
        src = ui.session_files([SOURCES["claude-code"]], "claude-code")[0]
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "copy" / src.name
            copy.parent.mkdir()
            copy.write_bytes(src.read_bytes())
            store = ui.UsageStore(Path(d) / "c.sqlite")
            one = ui.import_files(store, {"claude-code": [src]})
            both = ui.import_files(store, {"claude-code": [src, copy]})
            self.assertEqual(sorted(c.call_id for c in one.calls), sorted(c.call_id for c in both.calls))
            self.assertEqual(both.cross_file_duplicates, len(one.calls))
            store.close()

    def test_report_estimates_reuse_the_stored_ids(self):
        files = {"codex": ui.session_files([SOURCES["codex"]], "codex")}
        with tempfile.TemporaryDirectory() as d:
            store = ui.UsageStore(Path(d) / "c.sqlite")
            calls = ui.import_files(store, files).calls
            first = report.estimate_all(store, calls, offline=True, method=report.method_key())
            self.assertEqual(set(first), {c.call_id for c in calls})
            self.assertTrue(all(STORED_ID.match(c) for c in first))
            store.close()


class OnlyThisUserCanReadIt(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "Windows uses folder permissions, not file modes")
    def test_new_and_existing_caches_are_private(self):
        with tempfile.TemporaryDirectory() as d:
            for name, exists in (("new.sqlite", False), ("old.sqlite", True)):
                db = Path(d) / name
                if exists:
                    sqlite3.connect(str(db)).close()
                    db.touch()
                    db.chmod(0o644)
                store = ui.UsageStore(db)
                store.set_meta("k", "v")
                modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in Path(d).glob(name + "*")}
                store.close()
                self.assertEqual(set(modes.values()), {0o600}, modes)


class LongModelNames(unittest.TestCase):
    def test_many_open_brackets_take_no_time(self):
        """A crafted name used to take seconds, growing with the square of its length."""
        start = time.perf_counter()
        ui.model_slug("[" * 200_000, "anthropic")
        self.assertLess(time.perf_counter() - start, 1)
        self.assertEqual(ui.model_slug("claude-opus-4-6[1m]", "anthropic"), "anthropic/claude-opus-4.6")


class OldCacheMigration(unittest.TestCase):
    def test_older_cache_is_rewritten_without_its_raw_ids(self):
        secret = "gemini-cli:6f0c1d2e-SECRET-SESSION-ID:m1"
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "c.sqlite"
            con = sqlite3.connect(str(db))
            con.executescript("""
                CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
                INSERT INTO meta VALUES ('schema', '6');
                CREATE TABLE calls (call_id TEXT PRIMARY KEY, agent TEXT);
                CREATE TABLE call_files (call_id TEXT, file_key TEXT, PRIMARY KEY (call_id, file_key));
                CREATE TABLE estimates (call_id TEXT, method TEXT, variant TEXT, call_hash TEXT, payload TEXT,
                                        PRIMARY KEY (call_id, method, variant));
            """)
            con.executemany("INSERT INTO calls VALUES (?, ?)", [(f"{secret}{i}", "gemini-cli") for i in range(200)])
            con.execute("INSERT INTO call_files VALUES (?, 'gemini-cli:abc')", (secret,))
            con.execute("INSERT INTO estimates VALUES (?, 'm', '', 'h', '{}')", (secret,))
            con.commit()
            con.close()
            self.assertIn(b"SECRET-SESSION-ID", db.read_bytes())
            store = ui.UsageStore(db)
            self.assertEqual(store.get_meta("schema"), str(ui.SCHEMA_VERSION))
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 0)
            store.close()
            self.assertNotIn(b"SECRET-SESSION-ID", _file_bytes(db))


class StoredIdHelper(unittest.TestCase):
    def test_hash_is_stable_keeps_the_agent_and_is_idempotent(self):
        a = ui.stored_call_id("codex:resp_123")
        self.assertRegex(a, STORED_ID)
        self.assertTrue(a.startswith("codex:"))
        self.assertEqual(a, ui.stored_call_id("codex:resp_123"))
        self.assertEqual(ui.stored_call_id(a), a)
        self.assertNotEqual(a, ui.stored_call_id("codex:resp_124"))


if __name__ == "__main__":
    unittest.main()
