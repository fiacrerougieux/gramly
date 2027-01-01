import { Database } from "bun:sqlite";
import { test, expect } from "bun:test";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AppDatabase } from "../src/db.ts";
import { EmissionsClient } from "../src/emissions.ts";
import { importLocalSessions } from "../src/importers/index.ts";
import { parseOpenCodeFile } from "../src/importers/opencode.ts";
import { normalizeModelSlug, withoutEffort } from "../src/js_fallback.ts";
import { parseUsage } from "../src/importers/usage.ts";
import { summarize } from "../src/summary.ts";
import { ingestOtlpJson } from "../src/tracing/otlp.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");
const at = "2026-12-01T10:00:00Z", later = "2026-12-20T10:00:00Z";
const none = { claudeRoots: [], codexRoots: [], piRoots: [], opencodeRoots: [], geminiRoots: [], antigravityRoots: [] };

/** Write the logs, then return what the dashboard and the terminal summary each count. */
async function count(option: keyof typeof none, summaryKey: string, files: Record<string, unknown[]>) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-formats-"));
  const db = new AppDatabase(":memory:");
  const emissions = new EmissionsClient({ mode: "js" });
  try {
    await emissions.start();
    for (const [name, rows] of Object.entries(files)) {
      fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
      fs.writeFileSync(path.join(root, name), rows.map((r) => JSON.stringify(r)).join("\n"));
    }
    await importLocalSessions(db, emissions, { ...none, [option]: [root] });
    const rows = (db as any).db.query("SELECT started,input_tokens,output_tokens FROM accounted_usage").all() as
      { started: string; input_tokens: number; output_tokens: number }[];
    const roots = Object.fromEntries(["Claude Code", "Codex CLI", "pi", "Gemini CLI", "Antigravity CLI"].map((n) => [n, n === summaryKey ? [root] : []]));
    return {
      calls: rows.length, input: rows.reduce((n, r) => n + r.input_tokens, 0),
      tokens: rows.reduce((n, r) => n + r.input_tokens + r.output_tokens, 0),
      days: rows.map((r) => r.started.slice(0, 10)).sort(), sessions: db.listSessions().map((s) => s.id).sort(),
      summary: summarize(null, Date.now(), roots),
    };
  } finally {
    db.close();
    await emissions.stop();
    fs.rmSync(root, { recursive: true, force: true });
  }
}

test("Gemini CLI's line format, subagents and resumed old chats", async () => {
  const tokens = { input: 100, output: 5, thoughts: 3, cached: 40 };
  const reply = (id: string, used?: object) => ({ id, timestamp: at, type: "gemini", content: "", model: "gemini-3-pro", ...(used ? { tokens: used } : {}) });
  const got = await count("geminiRoots", "Gemini CLI", {
    "proj/chats/session-a.jsonl": [{ sessionId: "s1", projectHash: "p" }, { id: "u1", type: "user", content: [{ text: "hi" }] },
      reply("m1"), reply("m1", tokens), { $rewindTo: "u1" }, reply("m2", tokens),
      { $set: { messages: [reply("m2"), reply("m3", tokens)] } }],
    "proj/chats/s1/sub.jsonl": [{ sessionId: "s1" }, reply("n1", tokens)],
    "proj/chats/old.json": [{ sessionId: "s2", messages: [reply("m1", tokens)] }],
    "proj/chats/resumed.json": [{ sessionId: "s3", messages: [reply("m1", tokens)] }],
    "proj/chats/resumed.jsonl": [{ sessionId: "s3" }, reply("m1", tokens), reply("m2", tokens)],
  });
  expect([got.calls, got.tokens]).toEqual([7, 7 * 108]);
  expect([got.summary.calls, got.summary.tokens]).toEqual([7, 7 * 108]);
  expect(got.sessions).toEqual(["gemini-cli:s1", "gemini-cli:s1:subagent:sub", "gemini-cli:s2", "gemini-cli:s3"]);
});

test("Codex forks keep their own name and copied calls count once, on the first day", async () => {
  const meta = (id: string, more = {}) => ({ type: "session_meta", payload: { id, cwd: "/w/" + id, ...more } });
  const model = { type: "turn_context", payload: { model: "gpt-5" } };
  const total = (i: number, o: number, li: number, lo: number, timestamp = at) => ({ timestamp, type: "event_msg", payload: {
    type: "token_count", info: { total_token_usage: { input_tokens: i, output_tokens: o, total_tokens: i + o },
      last_token_usage: { input_tokens: li, output_tokens: lo, total_tokens: li + lo } } } });
  const record = { type: "token_usage_record", timestamp: at, payload: { response_id: "r1", model: "gpt-5", usage: { input_tokens: 70, output_tokens: 2 } } };
  const got = await count("codexRoots", "Codex CLI", {
    "z-parent.jsonl": [meta("parent"), model, total(100, 5, 100, 5), total(250, 9, 150, 4)],
    "a-fork.jsonl": [meta("child", { forked_from_id: "parent" }), meta("parent"), model,
      total(100, 5, 100, 5, later), total(250, 9, 150, 4, later), total(400, 12, 150, 3, later)],
    "resumed.jsonl": [meta("resumed"), model, total(30, 1, 30, 1), record, total(100, 3, 70, 2)],
  });
  expect(got.input).toBe(400 + 100);
  expect(got.days.filter((d) => d === "2026-12-20")).toHaveLength(1);
  expect(got.summary.calls).toBe(5);
  expect(got.sessions).toEqual(["codex:child", "codex:parent", "codex:resumed"]);
});

test("Codex subagents, OpenCode forks, unfinished copies and shared session ids count each call once", async () => {
  const early = "2026-12-01T10:00:00Z", start = "2026-12-01T10:30:00Z", after = "2026-12-01T10:31:00Z";
  const meta = (id: string, timestamp: string, more = {}) => ({ timestamp, type: "session_meta", payload: { id, cwd: "/w/" + id, ...more } });
  const model = { type: "turn_context", payload: { model: "gpt-5" } };
  const use = (i: number, o: number) => ({ input_tokens: i, output_tokens: o, total_tokens: i + o });
  const total = (i: number, o: number, li: number, lo: number, timestamp: string) => ({ timestamp, type: "event_msg",
    payload: { type: "token_count", info: { total_token_usage: use(i, o), last_token_usage: use(li, lo) } } });
  const record = (id: string, i: number, o: number, timestamp: string) => ({ timestamp, type: "token_usage_record", payload: { response_id: id, model: "gpt-5", usage: use(i, o) } });
  const copied = [meta("child", start, { forked_from_id: "parent" }), model, total(100, 5, 100, 5, start)];
  const codex = await count("codexRoots", "Codex CLI", {
    "a.jsonl": [meta("parent", early), model, record("p1", 100, 5, early), total(100, 5, 100, 5, early)],
    "b.jsonl": [...copied, record("c1", 200, 3, after), total(300, 8, 200, 3, after)],
    "c.jsonl": [meta("stopped", start, { forked_from_id: "parent" }), ...copied.slice(1)],
  });
  expect([codex.calls, codex.input, codex.summary.calls]).toEqual([2, 300, 2]);

  // Editing an earlier prompt starts a second file with the same session id and nothing copied into it.
  const edited = await count("codexRoots", "Codex CLI", {
    "a.jsonl": [meta("one", early), model, record("r1", 100, 5, early), record("r2", 200, 5, early)],
    "b.jsonl": [meta("one", start), model, record("r3", 300, 5, start)],
  });
  expect([edited.calls, edited.input, edited.summary.calls]).toEqual([3, 600, 3]);

  const line = (id: string, out: number, more = {}) => ({ type: "assistant", sessionId: "s", requestId: "r" + id, timestamp: at,
    message: { id, role: "assistant", model: "claude-opus-5-5", usage: { input_tokens: 10, output_tokens: out } }, ...more });
  const claude = await count("claudeRoots", "Claude Code", {
    "p/s.jsonl": [line("a", 2), line("b", 5), line("e", 5, { isApiErrorMessage: true })],
    "q/s.jsonl": [line("a", 400), line("c", 5)],
  });
  expect([claude.calls, claude.tokens, claude.summary.calls, claude.summary.tokens]).toEqual([3, 440, 3, 440]);
  expect(claude.sessions).toHaveLength(2);

  const message = (session: string, minute: number) => ({ info: { id: session + minute, sessionID: session, role: "assistant", modelID: "claude-opus-5-5",
    providerID: "anthropic", time: { created: 1797328800000 + minute * 60000, completed: 1797328809000 + minute * 60000 }, tokens: { input: 10, output: 5, cache: { read: 20, write: 2 } } } });
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-opencode-"));
  for (const [id, minutes] of [["a", [0, 1]], ["b", [0, 1, 2]]] as [string, number[]][])
    fs.writeFileSync(path.join(root, id + ".json"), JSON.stringify({ info: { id }, messages: minutes.map((m) => message(id, m)) }));
  const keys = ["a", "b"].flatMap((id) => parseOpenCodeFile({ agent: "opencode", filePath: path.join(root, id + ".json"), project: "p", mtimeMs: 0, size: 1 })
    .flatMap((s) => s.calls.map((c) => c.request)));
  fs.rmSync(root, { recursive: true, force: true });
  expect([keys.length, new Set(keys).size]).toEqual([5, 3]);
});

test("A log keeps its own calls when a log with the same session id is deleted or resumed", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-shared-"));
  const db = new AppDatabase(":memory:"), emissions = new EmissionsClient({ mode: "js" });
  const write = (name: string, rows: unknown[]) => {
    fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
    fs.writeFileSync(path.join(root, name), rows.map((r) => JSON.stringify(r)).join("\n"));
  };
  const line = (id: string) => ({ type: "assistant", sessionId: "s", requestId: "r" + id, timestamp: at,
    message: { id, role: "assistant", model: "claude-opus-5-5", usage: { input_tokens: 10, output_tokens: 5 } } });
  const reply = (id: string) => ({ id, timestamp: at, type: "gemini", content: "", model: "gemini-3-pro", tokens: { input: 100, output: 5 } });
  const calls = () => ((db as any).db.query("SELECT COUNT(*) n FROM accounted_usage").get() as { n: number }).n;
  try {
    await emissions.start();
    const scan = () => importLocalSessions(db, emissions, { ...none, claudeRoots: [path.join(root, "claude")], geminiRoots: [path.join(root, "gemini")] });
    write("claude/p/s.jsonl", [line("a"), line("b")]);
    write("claude/q/s.jsonl", [line("c")]);
    await scan();
    expect(calls()).toBe(3);
    const held = db.getSession("claude-code:s").session!.file_path!, rest = held.includes("/p/") ? "q" : "p";
    fs.unlinkSync(held);
    write(`claude/${rest}/s.jsonl`, [...(rest === "q" ? [line("c")] : [line("a"), line("b")]), line("d")]);
    await scan();
    expect(calls()).toBe(4);

    // A new log with the same id, seen after the others are gone, doesn't replace their saved calls.
    for (const dir of ["p", "q"]) fs.rmSync(path.join(root, "claude", dir, "s.jsonl"), { force: true });
    write("claude/new/s.jsonl", [line("z")]);
    await scan();
    expect(calls()).toBe(5);

    // An old Gemini chat saved by a version that kept no request ids, then resumed.
    write("gemini/x/chats/c.json", []);
    fs.writeFileSync(path.join(root, "gemini/x/chats/c.json"), JSON.stringify({ sessionId: "g", messages: [reply("m1")] }));
    await scan();
    (db as any).db.query("UPDATE usage_calls SET request_id = NULL WHERE session_id = 'gemini-cli:g'").run();
    write("gemini/x/chats/c.jsonl", [{ sessionId: "g" }, reply("m1"), reply("m2")]);
    await scan();
    expect(calls()).toBe(7);
  } finally {
    db.close();
    await emissions.stop();
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("pi forks and old Claude Code subagent files count each call once", async () => {
  const entry = { type: "message", id: "e1", timestamp: at, message: { role: "assistant", model: "claude-opus-5-5", provider: "anthropic", usage: { input: 10, output: 5 } } };
  const pi = await count("piRoots", "pi", { "a.jsonl": [{ type: "session", id: "a" }, entry], "b.jsonl": [{ type: "session", id: "b" }, entry] });
  expect([pi.calls, pi.summary.calls]).toEqual([1, 1]);
  const line = (id: string, more = {}) => ({ type: "assistant", sessionId: "s", timestamp: at, message: { id, role: "assistant", model: "claude-opus-5-5", usage: { input_tokens: 10, output_tokens: 5 } }, ...more });
  const claude = await count("claudeRoots", "Claude Code", { "p/s.jsonl": [line("a")], "p/agent-1.jsonl": [line("b", { isSidechain: true })], "p/copy.jsonl": [line("a", { sessionId: "t" })] });
  expect([claude.calls, claude.summary.calls]).toEqual([2, 2]);
  expect(claude.sessions).toHaveLength(3);
});

test("Python and the dashboard give a model the same name", () => {
  const names: [string, string | null][] = [["glm-5", null], ["kimi-k2.5", null], ["grok-4", "xai"], ["MiniMax-M2.5", null], ["house-model", "xai"],
    ["house-model", "Groq"], ["claude-opus-5-5-20260901", "anthropic"], ["gpt-5.4", "azure"], ["devstral-2", null], ["gemma-4-27b", null], ["llama-3.3-70b", "groq"]];
  const python = JSON.parse(execFileSync("python3", ["-c",
    "import json,sys;sys.path.insert(0,'app/sidecar');import emissions_server as e;print(json.dumps([e._normalize_model(m,p) for m,p in json.loads(sys.argv[1])]))",
    JSON.stringify(names)], { cwd: ROOT, encoding: "utf8" }));
  expect(names.map(([m, p]) => normalizeModelSlug(m, p))).toEqual(python);
  expect(withoutEffort("Gemini-4-neon-high")).toBe("gemini-4-neon");
});

test("Kilo forks and Qwen branches keep one name for each reply", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-branches-"));
  const diag = { scanned: 0, imported: 0, skippedUnchanged: 0, skippedEmpty: 0, errors: 0, skipped: 0, duplicates: 0 };
  const keys = (agent: "kilo" | "qwen", filePath: string) => parseUsage({ agent, filePath, project: "", mtimeMs: 0, size: 1 }, diag)
    .flatMap((s) => s.calls.map((c) => c.key));
  try {
    const file = path.join(root, "kilo.db"), db = new Database(file);
    db.run("CREATE TABLE message (id TEXT, session_id TEXT, data TEXT)");
    for (const session of ["first", "fork"]) for (const t of [1797328800000, 1797328900000])
      db.run("INSERT INTO message VALUES (?, ?, ?)", [session + t, session, JSON.stringify({ role: "assistant", modelID: "claude-opus-5-5", providerID: "anthropic",
        time: { created: t, completed: t + 9 }, tokens: { input: 10, output: 5, reasoning: 0, cache: { read: 20, write: 2 } } })]);
    db.close();
    expect(keys("kilo", file)).toHaveLength(2);
    const names = ["a", "b"].flatMap((session) => {
      const chat = path.join(root, session + ".jsonl");
      fs.writeFileSync(chat, ["u1", "u" + session].map((uuid) => JSON.stringify({ uuid, sessionId: session, type: "assistant", timestamp: at, model: "qwen3-coder",
        usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 } })).join("\n"));
      return keys("qwen", chat);
    });
    expect([names.length, new Set(names).size]).toEqual([4, 3]);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("Live traces add cached tokens an exporter left out of the input, and skip create_agent", async () => {
  const db = new AppDatabase(":memory:"), emissions = new EmissionsClient({ mode: "js" });
  try {
    await emissions.start();
    const span = (spanId: string, operation: string) => ({ traceId: "t", spanId, name: "call", startTimeUnixNano: "1797328800000000000", endTimeUnixNano: "1797328809000000000",
      attributes: Object.entries({ "gen_ai.operation.name": operation, "gen_ai.request.model": "claude-opus-5-5", "gen_ai.provider.name": "anthropic",
        "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 500, "gen_ai.usage.cache_read.input_tokens": 20000, "gen_ai.usage.cache_creation.input_tokens": 4000 })
        .map(([key, v]) => ({ key, value: typeof v === "number" ? { intValue: v } : { stringValue: v } })) });
    await ingestOtlpJson({ resourceSpans: [{ scopeSpans: [{ spans: [span("a", "chat"), span("b", "create_agent")] }] }] }, db, emissions);
    const rows = (db as any).db.query("SELECT kind, input_tokens, co2e_g_mid > 0 AS priced FROM spans ORDER BY span_id").all();
    expect(rows).toEqual([{ kind: "llm", input_tokens: 24300, priced: 1 }, { kind: "agent", input_tokens: 24300, priced: 0 }]);
  } finally {
    db.close();
    await emissions.stop();
  }
});
