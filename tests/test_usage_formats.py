"""Log formats that agents changed: each case follows the tool's own source."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import otel
import statusline
import usage_import as ui
import usage_sources


def write(path: Path, rows: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def reply(mid: str, tokens: dict | None = None, **more) -> dict:
    row = {"id": mid, "timestamp": "2026-12-01T10:00:00Z", "type": "gemini", "content": "", "model": "gemini-3-pro", **more}
    return {**row, "tokens": tokens} if tokens else row


def total(i: int, o: int, last_i: int, last_o: int, at: str = "2026-12-01T10:00:00Z") -> dict:
    return {"timestamp": at, "type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": {"input_tokens": i, "output_tokens": o, "total_tokens": i + o},
        "last_token_usage": {"input_tokens": last_i, "output_tokens": last_o, "total_tokens": last_i + last_o}}}}


def meta(session: str, **more) -> dict:
    return {"type": "session_meta", "payload": {"id": session, "cwd": "/w/" + session, "model_provider": "openai", **more}}


MODEL = {"type": "turn_context", "payload": {"model": "gpt-5"}}


class UsageFormats(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def read(self, agent: str, files: list[Path]) -> list[ui.Call]:
        store = ui.UsageStore(None)
        self.addCleanup(store.close)
        return ui.import_files(store, {agent: files}).calls

    def test_otel_input_without_cached_tokens(self):
        """As in otel.py: cached tokens above the input mean this exporter left them out of it."""
        usage = {"input": 1000, "output": 50, "read": 20000, "write": 2000}
        self.assertEqual(usage_sources.counters("otel", usage)[:4], (23000, 50, 20000, 2000))
        self.assertEqual(usage_sources.counters("otel", {**usage, "input": 30000})[0], 30000)

    def test_kilo_forks_and_qwen_branches_count_once(self):
        db = self.root / "kilo.db"
        reply = {"role": "assistant", "modelID": "claude-opus-5-5", "providerID": "anthropic",
                 "tokens": {"input": 10, "output": 5, "reasoning": 0, "cache": {"read": 20, "write": 2}}}
        timed = [{**reply, "time": {"created": t, "completed": t + 9}} for t in (1797328800000, 1797328900000)]
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, data TEXT)")
            conn.executemany("INSERT INTO message VALUES (?, ?, ?)", [
                (f"{s}{i}", s, json.dumps(m)) for s in ("first", "fork") for i, m in enumerate(timed)])
        conn.close()
        row = {"uuid": "u1", "type": "assistant", "timestamp": "2026-12-01T10:00:00Z", "model": "qwen3-coder",
               "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5, "totalTokenCount": 105}}
        chats = [write(self.root / f"{s}.jsonl", [{**row, "sessionId": s}, {**row, "uuid": "u" + s, "sessionId": s}]) for s in ("a", "b")]
        stats: dict = {}
        found = usage_sources.read({"kilo": [db], "qwen": chats}, stats)
        self.assertEqual([sum(x["agent"] == agent for x in found) for agent in ("kilo", "qwen")], [2, 3])

    def test_gemini_line_format(self):
        used = {"input": 100, "output": 5, "thoughts": 3, "cached": 40}
        chats = self.root / "proj/chats"
        write(chats / "session-a.jsonl", [
            {"sessionId": "s1", "projectHash": "p"},
            {"id": "u1", "type": "user", "content": "hi"},
            reply("m1"), reply("m1", used),
            {"$set": {"lastUpdated": "x"}}, {"$rewindTo": "u1"},
            reply("m2", used), {"$set": {"messages": [reply("m2"), reply("m3", used)]}}, [1]])
        with open(chats / "session-a.jsonl", "a", encoding="utf-8") as f:
            f.write("\n\n{broken")
        write(chats / "s1/sub.jsonl", [{"sessionId": "s2"}, reply("m1", used)])
        whole = {"sessionId": "s3", "messages": [reply("m1", used)]}
        for name in ("old", "resumed"):
            (chats / f"{name}.json").write_text(json.dumps(whole), encoding="utf-8")
        write(chats / "resumed.jsonl", [{"sessionId": "s3"}, reply("m1", used), reply("m2", used)])
        files = ui.session_files([self.root], "gemini-cli")
        self.assertEqual(sorted(f.name for f in files), ["old.json", "resumed.jsonl", "session-a.jsonl", "sub.jsonl"])
        calls = self.read("gemini-cli", files)
        self.assertEqual(len(calls), 3 + 1 + 2)
        self.assertEqual({(c.tokens_prompt, c.tokens_out, c.tokens_cached) for c in calls}, {(100, 8, 40)})
        self.assertEqual(sum(c.subagent for c in calls), 1)
        _, st = ui.parse_gemini_cli(chats / "session-a.jsonl")
        self.assertEqual(st.skipped, 2)

    def test_codex_fork_keeps_its_own_name_and_counts_copies_once(self):
        first, second = total(100, 5, 100, 5), total(250, 9, 150, 4)
        parent = write(self.root / "a.jsonl", [meta("parent"), MODEL, first, second])
        later = "2026-12-20T10:00:00Z"
        fork = write(self.root / "b.jsonl", [
            meta("child", forked_from_id="parent"), meta("parent"), MODEL,
            {**first, "timestamp": later}, {**second, "timestamp": later}, total(400, 12, 150, 3, later)])
        for order in ([parent, fork], [fork, parent]):
            calls = self.read("codex", order)
            self.assertEqual(sum(c.tokens_prompt for c in calls), 400)
            self.assertEqual(sorted(c.created_at[:10] for c in calls), ["2026-12-01", "2026-12-01", "2026-12-20"])
        own, _ = ui.parse_codex(fork)
        self.assertEqual({c.session_hash for c in own}, {ui.short_hash("child")})
        self.assertEqual({c.project_hash for c in own}, {ui.short_hash("/w/child")})

    def test_codex_subagent_does_not_count_its_parent_again(self):
        # Codex copies the parent's running totals into a subagent's file, but not its usage records.
        def record(rid, i, o, at):
            return {"type": "token_usage_record", "timestamp": at, "payload": {
                "response_id": rid, "model": "gpt-5", "usage": {"input_tokens": i, "output_tokens": o}}}
        early, start, later = "2026-12-01T10:00:00Z", "2026-12-01T10:30:00Z", "2026-12-01T10:31:00Z"
        parent = write(self.root / "a.jsonl", [
            {**meta("parent"), "timestamp": early}, MODEL, record("p1", 100, 5, early), total(100, 5, 100, 5, early),
            record("p2", 150, 4, early), total(250, 9, 150, 4, early)])
        copied = [{**meta("child", forked_from_id="parent"), "timestamp": start}, MODEL,
                  total(100, 5, 100, 5, start), total(250, 9, 150, 4, start)]
        child = write(self.root / "b.jsonl", [*copied, record("c1", 200, 3, later), total(450, 12, 200, 3, later)])
        stopped = write(self.root / "c.jsonl", copied)
        for files in ([parent, child, stopped], [stopped, child, parent]):
            self.assertEqual(sorted(c.tokens_prompt for c in self.read("codex", files)), [100, 150, 200])

    def test_copies_keep_the_finished_reply_and_then_the_earlier_one(self):
        def line(out, at, mid="a"):
            return {"type": "assistant", "requestId": "r" + mid, "timestamp": at, "message": {
                "id": mid, "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": out}}}
        done = write(self.root / "a.jsonl", [line(4000, "2026-12-01T10:00:00Z")])
        cut = write(self.root / "b.jsonl", [line(2, "2026-12-01T10:00:00Z")])
        for files in ([done, cut], [cut, done]):
            self.assertEqual([c.tokens_out for c in self.read("claude-code", files)], [4000])
        first = next(iter(ui.parse_claude_code(done)[0]))
        again = ui.replace(first, created_at="2026-12-02T10:00:00+00:00", generation_time_ms=None)
        timed = ui.replace(first, generation_time_ms=900.0)
        self.assertEqual((ui.better_copy(again, timed), ui.better_copy(timed, again)), (timed, timed))

    def test_opencode_fork_counts_copied_messages_once(self):
        def message(session, mid, minute):
            at = 1797328800000 + minute * 60000
            return {"id": mid, "sessionID": session, "role": "assistant", "modelID": "claude-opus-5-5", "providerID": "anthropic",
                    "time": {"created": at, "completed": at + 9000}, "tokens": {"input": 10, "output": 5, "cache": {"read": 20, "write": 2}}}
        files = []
        for session, minutes in (("a", (0, 1)), ("b", (0, 1, 2))):
            files.append(write(self.root / f"{session}.json", []))
            files[-1].write_text(json.dumps({"info": {"id": session}, "messages": [
                {"info": message(session, f"{session}{m}", m)} for m in minutes]}))
        self.assertEqual(len(self.read("opencode", files)), 3)

    def test_codex_session_resumed_by_a_newer_version(self):
        def record(rid, i, o):
            return {"type": "token_usage_record", "timestamp": "2026-12-02T10:00:00Z", "payload": {
                "response_id": rid, "model": "gpt-5", "usage": {"input_tokens": i, "output_tokens": o}}}
        old = [meta("s"), MODEL, total(100, 5, 100, 5)]
        for rows in (old + [record("r1", 70, 2), total(170, 7, 70, 2)], old + [total(170, 7, 70, 2), record("r1", 70, 2)]):
            calls, _ = ui.parse_codex(write(self.root / "c.jsonl", rows))
            self.assertEqual(sorted(c.tokens_prompt for c in calls), [70, 100])

    def test_pi_fork_counts_copied_entries_once(self):
        entry = {"type": "message", "id": "e1", "timestamp": "2026-12-01T10:00:00Z", "message": {
            "role": "assistant", "model": "claude-opus-5-5", "provider": "anthropic", "usage": {"input": 10, "output": 5}}}
        files = [write(self.root / f"{s}.jsonl", [{"type": "session", "id": s}, entry]) for s in ("a", "b")]
        self.assertEqual(len(self.read("pi", files)), 1)
        other = write(self.root / "c.jsonl", [{"type": "session", "id": "c"}, {**entry, "timestamp": "2026-12-01T11:00:00Z"}])
        self.assertEqual(len(self.read("pi", [*files, other])), 2)

    def test_roo_tokens_in_includes_the_cache(self):
        for tokens_in, prompt in ((100, 100), (10, 80)):       # newer logs, then ones from before the change
            path = self.root / "ui_messages.json"
            path.write_text(json.dumps([{"ts": 1767268800000, "say": "api_req_started", "text": json.dumps(
                {"modelId": "gpt-5", "tokensIn": tokens_in, "tokensOut": 20, "cacheReads": 60, "cacheWrites": 10})}]))
            call = next(iter(usage_sources.parse("roo", path, ui.ParseStats())))["call"]
            self.assertEqual((call.tokens_prompt, call.tokens_cached), (prompt, 60))

    def test_model_makers(self):
        for raw, provider, maker in (("glm-5", None, "z-ai"), ("kimi-k2.5", None, "moonshotai"), ("grok-4", None, "x-ai"),
                                     ("MiniMax-M2.5", None, "minimax"), ("house-model", "xai", "x-ai"),
                                     ("house-model", "Groq", ""), ("o3-pro", "azure", "openai")):
            self.assertEqual(ui._infer_maker(raw, provider), maker, raw)

    def test_otel_adds_cache_tokens_left_out_of_the_input(self):
        span = {"gen_ai.request.model": "claude-opus-5-5", "gen_ai.usage.input_tokens": 500, "gen_ai.usage.output_tokens": 1,
                "gen_ai.usage.cache_read.input_tokens": 400, "gen_ai.usage.cache_creation.input_tokens": 3000}
        self.assertEqual(otel.extract_gen_ai_usage(span)["native_tokens_prompt"], 3900)
        self.assertEqual(otel.extract_gen_ai_usage({**span, "gen_ai.usage.input_tokens": 3900})["native_tokens_prompt"], 3900)

    def test_otel_ignores_spans_that_add_up_others(self):
        span = {"gen_ai.request.model": "gpt-5", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 1}
        self.assertIsNotNone(otel.extract_gen_ai_usage({**span, "gen_ai.operation.name": "chat"}))
        self.assertIsNone(otel.extract_gen_ai_usage({**span, "gen_ai.operation.name": "invoke_agent"}))

    def test_status_line_adds_subagents(self):
        def line(mid):
            return {"type": "assistant", "requestId": "r" + mid, "timestamp": "2026-12-01T10:00:00Z", "message": {
                "id": mid, "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": 10}}}
        main = write(self.root / "s.jsonl", [line("a")])
        one = statusline._estimate_transcript(main, use_cache=False)
        write(self.root / "s/subagents/agent-1.jsonl", [line("a"), line("b")])
        two = statusline._estimate_transcript(main, use_cache=False)
        self.assertEqual((one["calls"], two["calls"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
