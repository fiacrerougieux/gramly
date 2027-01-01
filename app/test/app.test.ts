import { Database } from "bun:sqlite";
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { safeResources } from "../src/agent.ts";
import { AppDatabase } from "../src/db.ts";
import { EmissionsClient, type EmissionRequest, type EmissionResult } from "../src/emissions.ts";
import { EXTRA_MODELS } from "../src/estimator_profiles.ts";
import { importLocalSessions, scanLocalSessions, sessionRackProfile } from "../src/importers/index.ts";
import { approvalText, createSecurityExtension } from "../src/extensions/security.ts";
import { ApprovalManager } from "../src/security/approvals.ts";
import {
  APP_CODE,
  cleanToolEnv,
  redactSecrets,
  resolveInsideWorkspace,
  resolveWritable,
  runShell,
  SandboxedBashRunner,
  SandboxUnavailableError,
  shellReadRules,
  WorkspaceJailError,
} from "../src/security/jail.ts";
import { createApp } from "../src/server.ts";
import { ingestOtlpJson } from "../src/tracing/otlp.ts";
import usageSpec from "../../data/usage_sources.json";

test("session rack inference requires a consistent known hardware profile", () => {
  expect(sessionRackProfile(new Set(["mix:tpu_v6e+tpu_v7"]))).toBe("tpu_pod");
  expect(sessionRackProfile(new Set(["gb200", "gb300"]))).toBe("liquid_orv3");
  expect(sessionRackProfile(new Set(["mix:gb200+h100"]))).toBeNull();
  expect(sessionRackProfile(new Set(["unknown"]))).toBeNull();
  expect(sessionRackProfile(new Set())).toBeNull();
});

let tmpDir: string;
let emissions: EmissionsClient;

beforeAll(async () => {
  tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "token-trace-test-"));
  // Compare against Python even when a developer normally uses the JS backend.
  // The test sidecar must not load personal overrides or call live grid APIs.
  emissions = new EmissionsClient({ port: 0, mode: "python" });
  const keys = ["CUSTOM_SIZES_PATH", "EIA_API_KEY", "ENTSOE_API_KEY", "OPENELECTRICITY_API_KEY", "ELECTRICITYMAPS_API_KEY"];
  const previous = keys.map(key => process.env[key]);
  try {
    for (const key of keys) delete process.env[key];
    process.env.CUSTOM_SIZES_PATH = path.join(tmpDir, "python-sizes.json");
    expect(await emissions.start()).toBe(true);
  } finally {
    keys.forEach((key, i) => {
      if (previous[i] === undefined) delete process.env[key];
      else process.env[key] = previous[i];
    });
  }
}, 60_000); // Python can take more than Bun's default 5 s to start on a cold CI machine

afterAll(() => {
  emissions.stop();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test("project resources are disabled and built-in security hooks still load", async () => {
  const ws = path.join(tmpDir, "resource-test");
  const dir = path.join(ws, ".pi", "extensions");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(ws, "AGENTS.md"), "demo");
  fs.writeFileSync(path.join(dir, "example.ts"), "export default () => {}");
  let registered = false;
  const { resourceLoader } = await safeResources(ws, [() => { registered = true; }]);
  expect(registered).toBe(true);
  expect(resourceLoader.getAgentsFiles().agentsFiles).toHaveLength(0);
  expect(resourceLoader.getExtensions().extensions).toHaveLength(1);
});

test("estimator rejects requests outside its authenticated client", async () => {
  const baseUrl = emissions.endpoint;
  expect((await fetch(baseUrl + "/health")).status).toBe(401);
  expect((await fetch(baseUrl + "/sizes", { method: "POST", body: "{}" })).status).toBe(401);
  expect((await fetch(baseUrl + "/health", { headers: { Origin: baseUrl } })).status).toBe(403);
  const local = await emissions.estimate({ model: "gpt-5", provider: "Ollama", input_tokens: 5, output_tokens: 2 });
  expect(local.size_kind).toBe("none");
  const req = { model: "gpt-5", input_tokens: 100, output_tokens: 50 };
  const a = await emissions.estimate({ ...req, provider: "OpenAI", cache_read_tokens: 100 });
  const b = await emissions.estimate({ ...req, provider: "openai", cache_read_tokens: 200 });
  expect(a.ok && b.ok).toBe(true);
  expect(a.energy_wh).toBeGreaterThan(0);
  expect(a.energy_method).toBeTruthy();
  expect(a.energy_method).not.toMatch(/server power|throughput/i);
  expect(a.energy_wh).toEqual(b.energy_wh);
  expect(a.zones).toEqual(b.zones);
});

test("Qwen3 Coder cloud estimates use published sizes and flag the 480B limitation", async () => {
  const call = { provider: "DeepInfra", input_tokens: 300, output_tokens: 256 };
  const small = await emissions.estimate({ ...call, model: "Qwen/Qwen3-Coder-30B-A3B-Instruct" });
  const large = await emissions.estimate({ ...call, model: "qwen/qwen3-coder" });
  const alias = await emissions.estimate({ ...call, model: "Qwen3-Coder-480B-A35B-Instruct" });
  for (const result of [small, large, alias]) {
    expect(result.ok).toBe(true);
    expect(result.size_kind).toBe("published");
    expect(result.energy_wh).toBeGreaterThan(0);
  }
  expect(alias.energy_wh).toEqual(large.energy_wh);
  expect(large.notes?.join(" ")).toContain("480B");
  expect(small.notes?.join(" ")).not.toContain("480B");
});

test("both estimators flag results that need more power than the GPUs allow", async () => {
  const js = new EmissionsClient({ mode: "js" });
  await js.start();
  for (const backend of [emissions, js]) {
    const call = { provider: "DeepInfra", input_tokens: 300, output_tokens: 256 };
    const over = await backend.estimate({ ...call, model: "mistralai/mixtral-8x7b-instruct" });
    const fine = await backend.estimate({ ...call, model: "openai/gpt-oss-120b" });
    expect(over.notes?.join(" ")).toContain("122% of the GPUs' power limit at batch 64");
    expect(fine.notes?.join(" ")).not.toContain("power limit");
  }
});

test("Claude subagents and id-less calls survive a failed import and retry", async () => {
  const root = path.join(tmpDir, "retry");
  const project = path.join(root, "project");
  const sub = path.join(project, "parent", "subagents");
  fs.mkdirSync(sub, { recursive: true });
  const line = JSON.stringify({ sessionId: "parent", message: {
    role: "assistant", model: "claude-sonnet-4-5", usage: { input_tokens: 10, output_tokens: 5 },
  } });
  const parent = path.join(project, "parent.jsonl");
  fs.writeFileSync(parent, line + "\n" + line);
  fs.writeFileSync(path.join(sub, "agent-1.jsonl"), line);
  const db = new AppDatabase(":memory:");
  const options = { claudeRoots: [root], codexRoots: [], piRoots: [], opencodeRoots: [], geminiRoots: [], antigravityRoots: [] };
  try {
    const failed = await importLocalSessions(db, new EmissionsClient(), options);
    expect(failed.errors).toBe(2);
    expect(db.getImportedFile(parent)).toBeNull();
    expect((await importLocalSessions(db, emissions, options)).imported).toBe(2);
    expect(db.listSessions().map(row => row.input_tokens).sort()).toEqual([10, 20]);
    expect(db.listSessions({ limit: -1 })).toHaveLength(0);
  } finally { db.close(); }
});

test("Codex response records take precedence over duplicate running totals", async () => {
  const root = path.join(tmpDir, "records");
  fs.mkdirSync(root);
  const record = { type: "token_usage_record", payload: {
    model: "gpt-5", response_id: "r1", usage: { input_tokens: 100, output_tokens: 5 },
  } };
  const count = { type: "event_msg", payload: { type: "token_count", info: { last_token_usage: { input_tokens: 100, output_tokens: 5 } } } };
  fs.writeFileSync(path.join(root, "rollout-test.jsonl"), [count, record, count, record].map(o => JSON.stringify(o)).join("\n"));
  const db = new AppDatabase(":memory:");
  try {
    await importLocalSessions(db, emissions, { claudeRoots: [], codexRoots: [root], piRoots: [], opencodeRoots: [], geminiRoots: [], antigravityRoots: [] });
    expect(db.listSessions().map(row => row.input_tokens)).toEqual([100]);
  } finally { db.close(); }
});

describe("Phase A: Importers, FTS5 search, and offline emissions", () => {
  test("imports Claude Code, Codex, and pi transcripts with deduplication, idempotency, FTS5 search, and gCO2e bands", async () => {
    const claudeRoot = path.join(tmpDir, "claude", "projects");
    const claudeProj = path.join(claudeRoot, "-Users-dev-myproj");
    fs.mkdirSync(claudeProj, { recursive: true });
    const claudeFile = path.join(claudeProj, "sess-1.jsonl");
    // Includes duplicate message.id + requestId streaming lines AND a malformed JSON line
    fs.writeFileSync(
      claudeFile,
      [
        JSON.stringify({
          sessionId: "c1",
          timestamp: "2026-12-10T10:00:00Z",
          cwd: "/Users/dev/myproj",
          message: { role: "user", content: "Fix the quantum flux capacitor in parser.ts" },
        }),
        "NOT VALID JSON LINE",
        JSON.stringify({
          sessionId: "c1",
          requestId: "req-1",
          timestamp: "2026-12-10T10:00:05Z",
          message: {
            id: "msg-1",
            role: "assistant",
            model: "claude-sonnet-4-5",
            content: [{ type: "text", text: "Looking at parser.ts now." }],
            usage: { input_tokens: 500, cache_read_input_tokens: 1000, cache_creation_input_tokens: 200, output_tokens: 120 },
          },
        }),
        // Duplicate block for same msg-1 + req-1 with higher output_tokens -> must NOT double-count!
        JSON.stringify({
          sessionId: "c1",
          requestId: "req-1",
          timestamp: "2026-12-10T10:00:06Z",
          message: {
            id: "msg-1",
            role: "assistant",
            model: "claude-sonnet-4-5",
            content: [{ type: "text", text: "Patched parser.ts." }],
            usage: { input_tokens: 500, cache_read_input_tokens: 1000, cache_creation_input_tokens: 200, output_tokens: 250 },
          },
        }),
      ].join("\n"),
    );

    const codexRoot = path.join(tmpDir, "codex", "sessions", "2026", "12", "10");
    fs.mkdirSync(codexRoot, { recursive: true });
    fs.writeFileSync(
      path.join(codexRoot, "rollout-1.jsonl"),
      [
        JSON.stringify({ type: "session_meta", timestamp: "2026-12-10T11:00:00Z", payload: { id: "x1", cwd: "/Users/dev/api", model: "gpt-5.4" } }),
        JSON.stringify({ type: "event_msg", timestamp: "2026-12-10T11:00:01Z", payload: { type: "user_message", message: "Audit SQLite migrations" } }),
        JSON.stringify({
          type: "event_msg",
          timestamp: "2026-12-10T11:00:05Z",
          payload: {
            type: "token_count",
            info: {
              total_token_usage: { total_tokens: 1500 },
              last_token_usage: { input_tokens: 1200, cached_input_tokens: 400, output_tokens: 300, reasoning_output_tokens: 50 },
            },
          },
        }),
        // Repeated identical running total -> must be skipped!
        JSON.stringify({
          type: "event_msg",
          timestamp: "2026-12-10T11:00:06Z",
          payload: {
            type: "token_count",
            info: {
              total_token_usage: { total_tokens: 1500 },
              last_token_usage: { input_tokens: 1200, cached_input_tokens: 400, output_tokens: 300, reasoning_output_tokens: 50 },
            },
          },
        }),
      ].join("\n"),
    );

    const piRoot = path.join(tmpDir, "pi", "sessions", "demo");
    fs.mkdirSync(piRoot, { recursive: true });
    fs.writeFileSync(
      path.join(piRoot, "pi-1.jsonl"),
      [
        JSON.stringify({ type: "session", id: "p1", timestamp: "2026-12-10T12:00:00Z", cwd: "/Users/dev/demo" }),
        JSON.stringify({ type: "message", id: "m1", timestamp: "2026-12-10T12:00:01Z", message: { role: "user", content: "Summarize README" } }),
        JSON.stringify({
          type: "message",
          id: "m2",
          parentId: "m1",
          timestamp: "2026-12-10T12:00:04Z",
          message: {
            role: "assistant",
            model: "deepseek/deepseek-v3.1",
            provider: "DeepSeek",
            content: [{ type: "text", text: "README explains token carbon bands." }],
            usage: { input: 2000, output: 500 },
          },
        }),
      ].join("\n"),
    );

    const scan = scanLocalSessions({
      claudeRoots: [claudeRoot],
      codexRoots: [path.join(tmpDir, "codex", "sessions")],
      piRoots: [path.join(tmpDir, "pi", "sessions")],
      opencodeRoots: [],
      geminiRoots: [],
      antigravityRoots: [],
    });
    expect(scan.totalFiles).toBe(3);

    const db = new AppDatabase(":memory:");
    const bounded = new AppDatabase(":memory:");
    const selected = await importLocalSessions(bounded, emissions, {
      claudeRoots: [claudeRoot],
      codexRoots: [path.join(tmpDir, "codex", "sessions")],
      piRoots: [path.join(tmpDir, "pi", "sessions")],
      opencodeRoots: [],
      geminiRoots: [],
      antigravityRoots: [],
      maxFiles: 1,
      range: { start: Date.parse("2026-12-10T11:00:00Z"), endExclusive: Date.parse("2026-12-10T12:00:00Z") },
    });
    expect(selected.imported).toBe(1);
    expect(bounded.analyticsSessions()).toEqual([expect.objectContaining({agent:"codex"})]);
    bounded.close();

    const res1 = await importLocalSessions(db, emissions, {
      saveText: true,
      claudeRoots: [claudeRoot],
      codexRoots: [path.join(tmpDir, "codex", "sessions")],
      piRoots: [path.join(tmpDir, "pi", "sessions")],
      opencodeRoots: [],
      geminiRoots: [],
      antigravityRoots: [],
    });
    expect(res1.imported).toBe(3);
    expect(res1.errors).toBe(0);

    // Re-importing unchanged files adds nothing
    const res2 = await importLocalSessions(db, emissions, {
      saveText: true,
      claudeRoots: [claudeRoot],
      codexRoots: [path.join(tmpDir, "codex", "sessions")],
      piRoots: [path.join(tmpDir, "pi", "sessions")],
      opencodeRoots: [],
      geminiRoots: [],
      antigravityRoots: [],
    });
    expect(res2.imported).toBe(0);
    expect(res2.skippedUnchanged).toBe(3);

    // Verify deduplicated Claude tokens: 500 + 1000 + 200 = 1700 input, 250 output (not 370)
    const claudeSess = db.getSession("claude-code:c1").session!;
    expect(claudeSess.input_tokens).toBe(1700);
    expect(claudeSess.output_tokens).toBe(250);
    expect(claudeSess.size_kind).toBe("estimated");
    expect(JSON.parse(claudeSess.explain_json!).energy_methods.length).toBeGreaterThan(0);
    expect(claudeSess.co2e_g_low).toBeGreaterThan(0);
    expect(claudeSess.co2e_g_mid).toBeGreaterThan(claudeSess.co2e_g_low);
    expect(claudeSess.co2e_g_high).toBeGreaterThan(claudeSess.co2e_g_mid);
    expect(claudeSess.cost_usd).toBeGreaterThan(0);

    // Verify open-weight pi session uses published sizes
    const piSess = db.getSession("pi:p1").session!;
    expect(piSess.size_kind).toBe("published");
    expect(piSess.co2e_g_mid).toBeGreaterThan(0);

    // Verify Codex deduplicated running totals
    const codexSess = db.getSession("codex:x1").session!;
    expect(codexSess.input_tokens).toBe(1200);
    expect(codexSess.output_tokens).toBe(300);

    // Verify FTS5 full-text search
    const hits = db.searchMessages("quantum flux");
    expect(db.matchingSessions("quantum flux")).toEqual(["claude-code:c1"]);
    expect(db.matchingSessions(" ")).toEqual([]);
    const analytics = db.analyticsSessions();
    expect(analytics).toHaveLength(3);
    expect(analytics).toContainEqual(expect.objectContaining({ id: "codex:x1", tokens: 1500 }));
    expect(analytics[0]).not.toHaveProperty("file_path");
    expect(hits.length).toBe(1);
    expect(hits[0].session_id).toBe("claude-code:c1");
    expect(hits[0].snippet).toContain("<mark>");

    db.close();
  });
});

describe("Phase B: Security boundaries (jail, env scrubbing, fail-closed sandbox, approvals)", () => {
  test("workspace jail blocks path traversal, absolute escapes, and symlink escapes (including new write targets)", () => {
    const ws = path.join(tmpDir, "ws");
    const outside = path.join(tmpDir, "outside");
    fs.mkdirSync(ws, { recursive: true });
    fs.mkdirSync(outside, { recursive: true });
    fs.writeFileSync(path.join(ws, "ok.txt"), "hello");
    fs.symlinkSync(outside, path.join(ws, "escape-link"));

    // Inside workspace (existing and not-yet-existing) passes
    fs.symlinkSync(path.join(tmpDir, "missing"), path.join(ws, "dangling"));
    for (const target of ["dangling", "dangling/file", ".pi/extensions/a.ts", ".pi/settings.json", ".env.local", ".codex/auth.json", "data/token-trace.sqlite"]) {
      expect(() => resolveInsideWorkspace(ws, target)).toThrow(WorkspaceJailError);
    }
    expect(resolveInsideWorkspace(ws, "ok.txt")).toBe(path.join(fs.realpathSync(ws), "ok.txt"));
    expect(resolveInsideWorkspace(ws, "subdir/new-file.ts")).toBe(
      path.join(fs.realpathSync(ws), "subdir", "new-file.ts"),
    );

    // Traversal, absolute outside, and symlink escape all fail closed
    expect(() => resolveInsideWorkspace(ws, "../outside/secret.txt")).toThrow(WorkspaceJailError);
    expect(() => resolveInsideWorkspace(ws, path.join(os.homedir(), ".ssh", "id_rsa"))).toThrow(WorkspaceJailError);
    expect(() => resolveInsideWorkspace(ws, "escape-link/pwn.txt")).toThrow(WorkspaceJailError);
  });

  test("cleanToolEnv removes secrets and redactSecrets scrubs API keys", () => {
    const env = cleanToolEnv({
      PATH: "/usr/bin",
      ANTHROPIC_API_KEY: "sk-ant-secret1234567890",
      OPENAI_API_KEY: "sk-proj-secret1234567890123456",
      AWS_SECRET_ACCESS_KEY: "supersecret",
      DATABASE_URL: "postgres://me:secret@db/prod",
      REDIS_URL: "redis://:secret@cache",
      GH_PAT: "secret",
      LC_ALL: "C",
      HOME: "/Users/dev",
    });
    expect(Object.keys(env).sort()).toEqual(["HOME", "LC_ALL", "PATH", "PI_TELEMETRY"]);
    expect(env.PATH).toBe("/usr/bin");
    expect(env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(env.OPENAI_API_KEY).toBeUndefined();
    expect(env.AWS_SECRET_ACCESS_KEY).toBeUndefined();
    expect(env.PI_TELEMETRY).toBe("0");

    const scrubbed = redactSecrets("leaked sk-ant-abcdefghijklmnop and AKIAIOSFODNN7EXAMPLE");
    expect(scrubbed).not.toContain("sk-ant-");
    expect(scrubbed).not.toContain("AKIAIOSFODNN7EXAMPLE");

    // Made-up values, joined here so secret scanners do not flag the file.
    const filler = "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z";
    for (const prefix of ["github_pat" + "_", "glpat" + "-", "xoxb" + "-", "xapp" + "-", "gsk" + "_", "hf" + "_", "xai" + "-", "npm" + "_"]) {
      expect(redactSecrets(`key ${prefix}${filler} end`)).toBe("key [REDACTED_SECRET] end");
    }
    const token = [btoa('{"alg":"HS256"}'), btoa('{"sub":"user-1"}'), filler].join(".").replaceAll("=", "");
    expect(redactSecrets(`Bearer ${token}`)).toBe("Bearer [REDACTED_SECRET]");
    const plain = "npm_config_cache and hf_hub plus gsk_ are names, not keys";
    expect(redactSecrets(plain)).toBe(plain);
  });

  test("chat can read Gramly's own files but not change them", () => {
    expect(APP_CODE).toBe(fs.realpathSync(path.resolve(import.meta.dir, "../..")));
    for (const file of ["app/src/server.ts", "token_carbon.py", "json.py"]) {
      expect(() => resolveWritable(APP_CODE, file)).toThrow("Gramly's own files");
    }
    expect(resolveInsideWorkspace(APP_CODE, "token_carbon.py")).toBe(path.join(APP_CODE, "token_carbon.py"));
    const ws = path.join(tmpDir, "ws");
    expect(resolveWritable(ws, "ok.txt")).toBe(path.join(fs.realpathSync(ws), "ok.txt"));
  });

  test("chat stays off until a project folder is chosen", async () => {
    const previous = process.env.GRAMLY_WORKSPACE;
    delete process.env.GRAMLY_WORKSPACE;
    const ctx = createApp({ dbPath: ":memory:", emissions, port: 3189 });
    const headers = { Host: "127.0.0.1:3189", Authorization: "Bearer " + ctx.token };
    try {
      const health = await (await ctx.app.request("/api/health", { headers })).json() as { workspaceDefault: string };
      expect(health.workspaceDefault).toBe("");
      for (const workspaceDir of [undefined, "", process.cwd()]) {
        const res = await ctx.app.request("/api/chat", { method: "POST", headers, body: JSON.stringify({ text: "hi", workspaceDir }) });
        expect(res.status).toBe(403);
        expect(await res.text()).toContain("GRAMLY_WORKSPACE");
      }
    } finally {
      if (previous !== undefined) process.env.GRAMLY_WORKSPACE = previous;
      ctx.agent.disposeAll();
      ctx.db.close();
    }
  });

  test("pi's own settings survive Ollama discovery and a failed key save", async () => {
    // A separate process, so the home folder it sees is never the real one.
    const home = fs.mkdtempSync(path.join(tmpDir, "home-"));
    const dir = path.join(home, ".pi", "agent");
    fs.mkdirSync(dir, { recursive: true });
    const models = `{
  // pi allows comments here
  "providers": { "ollama": { "baseUrl": "http://127.0.0.1:1/v1", "api": "openai-completions", "apiKey": "mine",
    "models": [{ "id": "mine:7b", "contextWindow": 999 }] } }
}`;
    fs.writeFileSync(path.join(dir, "models.json"), models);
    fs.writeFileSync(path.join(dir, "auth.json"), "{ not json");
    const script = `
      const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => Response.json({ models: [{ name: "mine:7b" }, { name: "new:1b" }] }) });
      process.env.OLLAMA_HOST = "http://127.0.0.1:" + server.port;
      const fs = await import("node:fs");
      const { createModelRuntime, listAvailableModels, saveProviderKey } = await import(${JSON.stringify(path.join(import.meta.dir, "../src/agent.ts"))});
      const listed = await listAvailableModels();
      const runtime = await createModelRuntime(listed.models);
      const auth = process.env.HOME + "/.pi/agent/auth.json";
      let error = "";
      try { saveProviderKey("openai", "k"); } catch (e) { error = e.message; }
      const kept = fs.readFileSync(auth, "utf8");
      fs.writeFileSync(auth, '{"other":{"type":"api_key","key":"x"}}');
      saveProviderKey("openai", "k");
      console.log(JSON.stringify({ ids: listed.models.filter(m => m.provider === "ollama").map(m => m.id), error, kept,
        saved: JSON.parse(fs.readFileSync(auth, "utf8")), mode: fs.statSync(auth).mode & 0o777,
        mine: runtime.getModel("ollama", "mine:7b")?.contextWindow, fresh: runtime.getModel("ollama", "new:1b")?.baseUrl === process.env.OLLAMA_HOST + "/v1",
        ready: runtime.hasConfiguredAuth("ollama") }));
      server.stop(true);
      process.exit(0);`;
    const child = Bun.spawn([process.execPath, "-e", script], { env: { ...process.env, HOME: home }, stdout: "pipe", stderr: "pipe" });
    const [out, err] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()]);
    expect(err).toBe("");
    const got = JSON.parse(out.trim().split("\n").at(-1)!);
    expect(got.ids).toEqual(["mine:7b", "new:1b"]);
    expect(got).toMatchObject({ kept: "{ not json", mine: 999, fresh: true, ready: true, mode: 0o600 });
    expect(got.error).toContain("was not saved");
    expect(got.saved).toEqual({ other: { type: "api_key", key: "x" }, openai: { type: "api_key", key: "k" } });
    expect(fs.readFileSync(path.join(dir, "models.json"), "utf8")).toBe(models);
    expect(fs.readdirSync(dir).filter(f => f.endsWith(".tmp"))).toEqual([]);
  }, 20_000);

  test("SandboxedBashRunner fails closed when sandbox is unavailable", async () => {
    const runner = new SandboxedBashRunner({ forceUnavailable: true });
    const ws = path.join(tmpDir, "ws");
    await expect(runner.exec("echo hi", ws, { onData: () => {} })).rejects.toThrow(SandboxUnavailableError);
  });

  test("shell read rules close the home folder and reopen only the workspace and language tools", () => {
    const ws = fs.realpathSync(path.join(tmpDir, "ws"));
    const { denyRead, allowRead } = shellReadRules(ws);
    expect(denyRead).toContain(os.homedir());
    for (const name of [".env", ".git", ".ssh"]) expect(denyRead).toContain(path.join(ws, name));
    expect(allowRead[0]).toBe(ws);
    for (const p of allowRead.slice(1)) {
      expect(p.startsWith(os.homedir() + path.sep)).toBe(true);
      expect(denyRead).not.toContain(p);
    }
  });

  test("sandboxed shell reads the workspace but not its neighbours or protected files", async () => {
    const runner = new SandboxedBashRunner();
    // Under the checkout, since the system temp folder stays readable.
    const base = fs.mkdtempSync(path.join(import.meta.dir, "..", "node_modules", ".jail-"));
    const ws = path.join(base, "ws");
    fs.mkdirSync(ws);
    fs.writeFileSync(path.join(base, "neighbour.txt"), "NEIGHBOUR");
    fs.writeFileSync(path.join(ws, "ok.txt"), "READABLE");
    fs.writeFileSync(path.join(ws, ".env"), "PROTECTED");
    try {
      if (!(await runner.ensureInitialized(ws)).available) return; // no OS sandbox on this machine
      let out = "";
      const result = await runner.exec("cat ok.txt; cat ../neighbour.txt; cat .env; git --version", ws, {
        onData: d => { out += d; },
      });
      if (process.platform === "linux" && out.includes("bwrap:")) return; // user namespaces are blocked here
      expect(out).toContain("READABLE");
      expect(out).not.toContain("NEIGHBOUR");
      expect(out).not.toContain("PROTECTED");
      expect(result.exitCode).toBe(0);
    } finally {
      fs.rmSync(base, { recursive: true, force: true });
    }
  }, 20_000);

  test("timeout, abort and the output limit stop every process a command started", async () => {
    if (process.platform === "win32") return;
    const start = Date.now();
    const quiet = { onData: () => {} };
    await expect(runShell("sleep 9 | cat", tmpDir, { ...quiet, timeout: 0.2 })).rejects.toThrow("timeout:0.2");
    await expect(runShell("sleep 9 & exit 0", tmpDir, { ...quiet, timeout: 0.2 })).rejects.toThrow("timeout:0.2");
    const ctl = new AbortController();
    setTimeout(() => ctl.abort(), 200);
    await expect(runShell("sleep 9 | cat", tmpDir, { ...quiet, signal: ctl.signal })).rejects.toThrow("aborted");
    await expect(runShell("echo no", tmpDir, { ...quiet, signal: ctl.signal })).rejects.toThrow("aborted");

    let out = "";
    const flood = await runShell("yes | cat", tmpDir, { onData: d => { out += d; } }, 1000);
    expect(flood.exitCode).toBe(1);
    expect(out).toContain("output passed the 1000 byte limit");
    expect(out.length).toBeLessThan(1100);
    expect((await runShell("exit 3", tmpDir, quiet)).exitCode).toBe(3);
    expect(Date.now() - start).toBeLessThan(6000);
  }, 15_000);

  test("approval prompt shows the whole command or edit, including hidden characters", async () => {
    const command = `echo start\n${"echo filler; ".repeat(60)}\necho LAST-LINE`;
    const approvals = new ApprovalManager();
    let handler: (event: unknown) => Promise<unknown> = async () => undefined;
    createSecurityExtension({
      chatId: "c1",
      workspaceDir: tmpDir,
      approvals,
      bashRunner: { ensureInitialized: async () => ({ available: true }) } as unknown as SandboxedBashRunner,
      onApprovalRequired: (p) => {
        expect(p.summary).toContain(command);
        expect(p.summary).toContain("(3 lines)");
        approvals.decide(p.id, false, "read it");
      },
    })({ on: (_: string, h: typeof handler) => { handler = h; } } as never);
    expect(await handler({ toolName: "bash", input: { command } })).toEqual({ block: true, reason: "read it" });

    const edit = approvalText("edit", { path: "a.ts", edits: [{ oldText: "one", newText: "x".repeat(500) }, { oldText: "two", newText: "END" }] });
    for (const part of ["a.ts", "2 changes", "one", "x".repeat(500), "two", "END"]) expect(edit).toContain(part);
    expect(approvalText("write", { path: "b.ts", content: "y".repeat(500) })).toContain("y".repeat(500));
    expect(approvalText("edit", { path: "c.ts", odd: "shape" })).toContain('"odd": "shape"');
    expect(approvalText("bash", { command: "ls \u202Etxt\r\u200B" })).toContain("ls \\u{202e}txt\\u{d}\\u{200b}");
    const page = fs.readFileSync(path.join(import.meta.dir, "../public/app.js"), "utf8");
    expect(page).toContain("${esc(approval.summary)}</pre>");
  });

  test("ApprovalManager resolves Allow/Deny and cancels on AbortSignal without deadlocking", async () => {
    const approvals = new ApprovalManager();

    let pendingId = "";
    const p1 = approvals.request(
      { chatId: "c1", toolName: "bash", summary: "rm -rf /tmp/x", input: { command: "rm -rf /tmp/x" } },
      (meta) => {
        pendingId = meta.id;
      },
    );
    expect(approvals.listPending("c1").length).toBe(1);
    expect(approvals.decide(pendingId, false, "Denied in test")).toBe(true);
    expect(await p1).toEqual({ allowed: false, reason: "Denied in test" });

    // AbortSignal cancellation
    const ac = new AbortController();
    const p2 = approvals.request({
      chatId: "c1",
      toolName: "bash",
      summary: "ls",
      input: { command: "ls" },
      signal: ac.signal,
    });
    ac.abort();
    const r2 = await p2;
    expect(r2.allowed).toBe(false);
    expect(r2.reason).toContain("aborted");
  });
});

describe("Phase C & D: OTLP trace intake, CSRF protection, and Refine loop with rollback", () => {
  test("ingests OTLP JSON, enriches emissions, blocks cross-origin POST, and runs propose -> apply -> compare -> rollback", async () => {
    const ws = path.join(tmpDir, "refine-ws");
    fs.mkdirSync(ws, { recursive: true });
    const ctx = createApp({ dbPath: ":memory:", emissions, workspaceDir: ws, port: 3187 });
    const host = "127.0.0.1:3187";
    const request = (url: string, opts: RequestInit = {}) => {
      const headers = new Headers(opts.headers);
      headers.set("Host", host);
      headers.set("Authorization", "Bearer " + ctx.token);
      return ctx.app.request(url, { ...opts, headers });
    };

    try {
      for (const url of ["/api/analytics", "/api/keys", "/v1/traces"]) {
        expect((await ctx.app.request(url, { headers: { host } })).status).toBe(401);
        expect((await ctx.app.request(url, { headers: { host: "example.org" } })).status).toBe(403);
        expect((await request(url, { headers: { Origin: "http://127.0.0.1:3188" } })).status).toBe(403);
      }
      expect((await request("/")).headers.get("Content-Security-Policy")).toContain("frame-ancestors 'none'");
      for (const url of ["/api/chat", "/api/refine"]) {
        expect((await request(url, { method: "POST", body: JSON.stringify({ workspaceDir: os.homedir() }) })).status).toBe(403);
      }
      // Cross-origin POST to /api/* must be rejected
      const csrfRes = await request("/api/import", {
        method: "POST",
        headers: { Origin: "https://evil.example", "Content-Type": "application/json" },
        body: "{}",
      });
      expect(csrfRes.status).toBe(403);

      const oversized = await request("/v1/traces", { method: "POST", body: " ".repeat(32 * 1024 * 1024 + 1) });
      expect(oversized.status).toBe(413);

      // Ingest Trace 1 (with LLM call + blocked security span)
      const nowNs = Date.now() * 1_000_000;
      const otlpRes = await request("/v1/traces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resourceSpans: [
            {
              resource: { attributes: [{ key: "service.name", value: { stringValue: "token-trace-pi" } }] },
              scopeSpans: [
                {
                  spans: [
                    {
                      traceId: "trace-before-001",
                      spanId: "span-root-1",
                      name: "agent.run",
                      startTimeUnixNano: nowNs,
                      endTimeUnixNano: nowNs + 800_000_000,
                      attributes: [{ key: "openinference.span.kind", value: { stringValue: "AGENT" } }],
                    },
                    {
                      traceId: "trace-before-001",
                      spanId: "span-llm-1",
                      parentSpanId: "span-root-1",
                      name: "llm.call",
                      startTimeUnixNano: nowNs + 50_000_000,
                      endTimeUnixNano: nowNs + 600_000_000,
                      attributes: [
                        { key: "openinference.span.kind", value: { stringValue: "LLM" } },
                        { key: "gen_ai.request.model", value: { stringValue: "deepseek/deepseek-v3.1" } },
                        { key: "gen_ai.system", value: { stringValue: "DeepSeek" } },
                        { key: "gen_ai.usage.input_tokens", value: { intValue: 4000 } },
                        { key: "gen_ai.usage.output_tokens", value: { intValue: 800 } },
                        { key: "input.value", value: { stringValue: "Using key sk-ant-secret1234567890" } },
                      ],
                    },
                    {
                      traceId: "trace-before-001",
                      spanId: "span-sec-1",
                      parentSpanId: "span-root-1",
                      name: "security:block:read",
                      startTimeUnixNano: nowNs + 650_000_000,
                      endTimeUnixNano: nowNs + 660_000_000,
                      attributes: [
                        { key: "security.blocked", value: { boolValue: true } },
                        { key: "output.value", value: { stringValue: "Path ~/.ssh/id_rsa escapes workspace" } },
                      ],
                    },
                  ],
                },
              ],
            },
          ],
        }),
      });
      expect(otlpRes.status).toBe(200);

      const tracesRes = await request("/api/traces");
      const tracesJson = (await tracesRes.json()) as { traces: Array<Record<string, unknown>> };
      expect(tracesJson.traces.length).toBe(1);
      expect(tracesJson.traces[0].has_blocked).toBe(1);
      expect(Number(tracesJson.traces[0].co2e_g_mid)).toBeGreaterThan(0);

      const detailRes = await request("/api/traces/trace-before-001");
      const detailJson = (await detailRes.json()) as { spans: Array<Record<string, unknown>> };
      const llmSpan = detailJson.spans.find((s) => s.span_id === "span-llm-1")!;
      expect(String(llmSpan.input)).toContain("[REDACTED_SECRET]");
      expect(String(llmSpan.input)).not.toContain("sk-ant-secret");

      // Propose refinement
      const refRes = await request("/api/refine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ traceId: "trace-before-001", workspaceDir: fs.realpathSync(ws) }),
      });
      const refJson = (await refRes.json()) as { ok: boolean; refinement: { id: number; status: string; target: string } };
      expect(refJson.ok).toBe(true);
      expect(refJson.refinement.status).toBe("proposed");

      // Apply refinement -> writes .pi/AGENTS.md and snapshot
      expect((await request("/api/refinements/" + refJson.refinement.id + "/apply", { method: "POST" })).status).toBe(403);
      const applyRes = await request(`/api/refinements/${refJson.refinement.id}/apply`, { method: "POST", headers: { "X-Gramly-Confirm": "apply-" + refJson.refinement.id } });
      expect(applyRes.status).toBe(200);
      const agentsMd = path.join(ws, ".pi", "AGENTS.md");
      expect(fs.existsSync(agentsMd)).toBe(true);
      expect(fs.readFileSync(agentsMd, "utf-8")).toContain("security:block:read");

      // Ingest a second, leaner trace and compare
      await request("/v1/traces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resourceSpans: [
            {
              resource: { attributes: [{ key: "service.name", value: { stringValue: "token-trace-pi" } }] },
              scopeSpans: [
                {
                  spans: [
                    {
                      traceId: "trace-after-002",
                      spanId: "span-llm-2",
                      name: "llm.call",
                      startTimeUnixNano: nowNs + 2_000_000_000,
                      endTimeUnixNano: nowNs + 2_300_000_000,
                      attributes: [
                        { key: "openinference.span.kind", value: { stringValue: "LLM" } },
                        { key: "gen_ai.request.model", value: { stringValue: "deepseek/deepseek-v3.1" } },
                        { key: "gen_ai.system", value: { stringValue: "DeepSeek" } },
                        { key: "gen_ai.usage.input_tokens", value: { intValue: 1500 } },
                        { key: "gen_ai.usage.output_tokens", value: { intValue: 400 } },
                      ],
                    },
                  ],
                },
              ],
            },
          ],
        }),
      });

      const cmpRes = await request(`/api/refinements/${refJson.refinement.id}/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ afterTraceId: "trace-after-002" }),
      });
      const cmpJson = (await cmpRes.json()) as { ok: boolean; delta: { tokens: number; co2eMid: number } };
      expect(cmpJson.ok).toBe(true);
      expect(cmpJson.delta.tokens).toBeLessThan(0);
      expect(cmpJson.delta.co2eMid).toBeLessThan(0);

      // Rollback restores earlier state (removes newly created .pi/AGENTS.md)
      const rbRes = await request(`/api/refinements/${refJson.refinement.id}/rollback`, { method: "POST", headers: { "X-Gramly-Confirm": "rollback-" + refJson.refinement.id } });
      expect(rbRes.status).toBe(200);
      expect(fs.existsSync(agentsMd)).toBe(false);
    } finally {
      ctx.dispose();
    }
  });
});

test("imports OpenCode (SQLite + JSON), Gemini CLI, and Antigravity CLI transcripts offline", async () => {
  const ocRoot = path.join(tmpDir, "opencode");
  fs.mkdirSync(ocRoot, { recursive: true });
  const ocDb = new Database(path.join(ocRoot, "opencode.db"));
  ocDb.exec(`
    CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, title TEXT, time_created INTEGER);
    CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);
  `);
  ocDb.query("INSERT INTO session VALUES (?, ?, ?, ?)").run("oc1", "/Users/dev/webapp", "Auth refactor", 1765411200000);
  ocDb.query("INSERT INTO message VALUES (?, ?, ?, ?)").run(
    "m1",
    "oc1",
    1765411200000,
    JSON.stringify({
      role: "assistant",
      providerID: "anthropic",
      modelID: "claude-sonnet-4-6",
      tokens: { total: 2900, input: 500, output: 300, reasoning: 100, cache: { read: 2000, write: 0 } },
      time: { created: 1765411200000, completed: 1765411204000 },
    }),
  );
  ocDb.query("INSERT INTO message VALUES (?, ?, ?, ?)").run(
    "m_local",
    "oc1",
    1765411205000,
    JSON.stringify({ role: "assistant", providerID: "ollama", modelID: "qwen3:32b", tokens: { input: 200, output: 50 } }),
  );
  ocDb.close();

  const gemRoot = path.join(tmpDir, "gemini", "tmp");
  const gemChats = path.join(gemRoot, "projhash123", "chats");
  fs.mkdirSync(gemChats, { recursive: true });
  fs.writeFileSync(
    path.join(gemChats, "session-1.json"),
    JSON.stringify({
      sessionId: "g1",
      projectHash: "projhash123",
      messages: [
        { id: "u1", type: "user", timestamp: "2026-12-10T13:00:00Z", content: "Check parser" },
        {
          id: "a1",
          type: "gemini",
          timestamp: "2026-12-10T13:00:05Z",
          model: "gemini-2.5-pro",
          content: "Checked.",
          tokens: { input: 1500, tool: 200, cached: 500, output: 250, thoughts: 150 },
        },
      ],
    }),
  );

  const agyRoot = path.join(tmpDir, "agy", "brain");
  const agyLogs = path.join(agyRoot, "conv-1", ".system_generated", "logs");
  fs.mkdirSync(agyLogs, { recursive: true });
  fs.writeFileSync(
    path.join(agyLogs, "transcript_full.jsonl"),
    [
      JSON.stringify({ type: "USER_INPUT", created_at: "2026-12-10T14:00:00Z", text: "Explain PUE" }),
      JSON.stringify({
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-10T14:00:04Z",
        model: "gemini-4-neon-high",
        input_tokens: 800,
        cache_read_tokens: 1200,
        output_tokens: 300,
      }),
    ].join("\n"),
  );

  const opts = {
    claudeRoots: [],
    codexRoots: [],
    piRoots: [],
    opencodeRoots: [ocRoot],
    geminiRoots: [gemRoot],
    antigravityRoots: [agyRoot],
  };
  const scan = scanLocalSessions(opts);
  expect(scan.totalFiles).toBe(3);

  const db = new AppDatabase(":memory:");
  try {
    const res = await importLocalSessions(db, emissions, opts);
    expect(res.imported).toBe(3);
    expect(res.errors).toBe(0);

    const oc = db.getSession("opencode:oc1").session!;
    expect(oc.input_tokens).toBe(2500);
    expect(oc.output_tokens).toBe(400);
    expect(oc.co2e_g_mid).toBeGreaterThan(0);

    const gem = db.getSession("gemini-cli:g1").session!;
    expect(gem.input_tokens).toBe(1700);
    expect(gem.output_tokens).toBe(400);
    expect(gem.co2e_g_mid).toBeGreaterThan(0);

    const agy = db.getSession("antigravity:conv-1").session!;
    expect(agy.input_tokens).toBe(2000);
    expect(agy.output_tokens).toBe(300);
    expect(agy.co2e_g_mid).toBeGreaterThan(0);
  } finally {
    db.close();
  }
});

test("OTLP ingest normalises OTel GenAI v1.30+ provider, cache and reasoning attributes", async () => {
  const db = new AppDatabase(":memory:");
  try {
    const nowNs = Date.now() * 1_000_000;
    const res = await ingestOtlpJson(
      {
        resourceSpans: [
          {
            resource: { attributes: [{ key: "service.name", value: { stringValue: "otel-v130-test" } }] },
            scopeSpans: [
              {
                spans: [
                  {
                    traceId: "trace-v130-001",
                    spanId: "span-v130-1",
                    name: "chat",
                    startTimeUnixNano: nowNs,
                    endTimeUnixNano: nowNs + 800_000_000,
                    attributes: [
                      { key: "gen_ai.provider.name", value: { stringValue: "DeepInfra" } },
                      { key: "gen_ai.request.model", value: { stringValue: "deepseek/deepseek-r1" } },
                      { key: "gen_ai.usage.input_tokens", value: { intValue: 10000 } },
                      { key: "gen_ai.usage.output_tokens", value: { intValue: 500 } },
                      { key: "gen_ai.usage.cache_read.input_tokens", value: { intValue: 8000 } },
                      { key: "gen_ai.usage.cache_creation.input_tokens", value: { intValue: 200 } },
                      { key: "gen_ai.usage.output_tokens.reasoning", value: { intValue: 150 } },
                    ],
                  },
                ],
              },
            ],
          },
        ],
      },
      db,
      emissions,
    );
    expect(res.ingested).toBe(1);
    const spans = db.getTraceSpans("trace-v130-001");
    expect(spans.length).toBe(1);
    expect(spans[0].provider).toBe("DeepInfra");
    expect(spans[0].cache_read_tokens).toBe(8000);
    expect(spans[0].cache_write_tokens).toBe(200);
    expect(spans[0].reasoning_tokens).toBe(150);
    expect(spans[0].co2e_g_mid).toBeGreaterThan(0);
    expect(JSON.parse(spans[0].notes!).energy_method).toBeTruthy();
  } finally {
    db.close();
  }
});

function checkEstimate(req: EmissionRequest, js: EmissionResult, py: EmissionResult) {
  const context = JSON.stringify(req);
  expect(py.ok, context).toBe(true);
  expect(js.ok, context).toBe(true);
  for (const field of ["model_slug", "size_kind", "size_tier", "energy_method", "location_confidence",
    "hardware", "grid_weighting", "pue", "grid", "data_quality"] as const) {
    expect(js[field], context + " " + field).toEqual(py[field]);
  }
  expect([...(js.zones ?? [])].sort(), context).toEqual([...(py.zones ?? [])].sort());
  if (py.cost_usd == null) expect(js.cost_usd, context).toBeNull();
  else expect(js.cost_usd, context).toBeCloseTo(py.cost_usd, 9);
  for (const field of ["energy_wh_low", "energy_wh", "energy_wh_high", "embodied_g",
    "co2e_g_low", "co2e_g_mid", "co2e_g_high"] as const) {
    const expected = py[field]!;
    expect(Math.abs(js[field]! - expected), context + " " + field).toBeLessThanOrEqual(1e-10 + 0.01 * expected);
  }
}

test("Annual dashboard estimates match Python across providers, models and dated sites", async () => {
  const js = new EmissionsClient({ mode: "js", customSizesPath: path.join(tmpDir, "parity-sizes.json") });
  expect(await js.start()).toBe(true);
  try {
    const { MODELS } = require("../../docs/estimator.js");
    const { providers } = JSON.parse(fs.readFileSync(path.join(import.meta.dir, "../../data/provider_zones.json"), "utf8"));
    const published = [...MODELS, ...EXTRA_MODELS].map(row => String(row[1]));
    const models = [...published, "anthropic/claude-sonnet-4.6", "openai/gpt-5.2", "google/gemini-2.5-pro",
      "anthropic/claude-sonnet-5", "openai/gpt-5.4", "unknown/acme", "deepseek/acme"];
    const cases: EmissionRequest[] = [];
    for (const backend of [js, emissions]) {
      for (const input of [{ model: "typesafe/jev-1.16" }, { model: "acme/one", workload: "image" }]) {
        const result = await backend.estimate({ ...input, input_tokens: 500, output_tokens: 0, total_b: 10, active_b: 10 });
        expect(result.ok).toBe(false);
        expect(result.error).toContain("Unsupported workload");
      }
    }
    const tokens = { input_tokens: 4000, output_tokens: 500, cache_read_tokens: 2000 };
    for (const provider of [...Object.keys(providers), "claude-on-aws", "particle-ai", "inference-net",
      "ModelRun [by Modular]", null, "unlisted-provider"]) {
      for (const model of models) cases.push({ model, provider, ...tokens });
      for (const [total_b, active_b] of [[2, 2], [350, 27], [24, 24], [100, 10]]) {
        cases.push({ model: "acme/custom", total_b, active_b, provider, ...tokens });
      }
    }
    for (const provider of ["Anthropic", "OpenAI", "xAI", "Mara"]) {
      for (const day of ["2000-01-01", "2023-09-25", "2024-09-01", "2025-06-01", "2026-06-30",
        "2026-07-01", "2026-10-31", "2026-11-01", "2026-12-02"]) {
        for (const model of ["openai/gpt-oss-120b", "anthropic/claude-sonnet-4.6", "openai/gpt-5.2"]) {
          cases.push({ model, provider, created_at: day + "T12:00:00Z",
            input_tokens: 20000, cache_read_tokens: 18000, output_tokens: 300 });
        }
      }
    }
    for (const provider of ["DeepInfra", "Azure", "Together", "Google", "Groq", "Mistral"]) {
      for (const model of models) {
        for (const [input_tokens, cache_read_tokens, output_tokens] of [
          [100, 0, 800], [4096, 2048, 1], [64000, 58000, 1200], [20000, 18000, 300], [1000, 0, 1000], [500, 400, 0],
        ]) cases.push({ model, provider, input_tokens, cache_read_tokens, output_tokens });
      }
    }
    // Custom sizes on published models scale from the benchmarked size, including dense <-> MoE.
    for (const provider of ["DeepInfra", "Amazon Nova", "Together", "Groq", "Google"]) {
      for (const model of published) {
        for (const [total_b, active_b] of [[8, 8], [70, 70], [120, 5], [1000, 32]]) {
          for (const [input_tokens, cache_read_tokens, output_tokens] of [[500, 0, 300], [20000, 10000, 1], [150000, 135000, 4000]]) {
            cases.push({ model, provider, total_b, active_b, input_tokens, cache_read_tokens, output_tokens });
          }
        }
      }
    }
    // Full IDs in the price list keep their suffix, and timing survives a call with nothing to predict.
    for (const model of ["openai/gpt-chat-latest", "openai/gpt-4o-2024-08-06", "anthropic/claude-sonnet-4.6", "openai/gpt-oss-120b",
      "openai/gpt-5-2025-08-07", "anthropic/claude-sonnet-4-5-20250929", "acme/unlisted-2025-01-01"]) {
      cases.push({ model, provider: "OpenAI", ...tokens });
      for (const generation_time_ms of [900, 200000]) {
        cases.push({ model, provider: "OpenAI", generation_time_ms, input_tokens: 20000, cache_read_tokens: 20000, output_tokens: 0 });
        cases.push({ model, provider: "OpenAI", generation_time_ms, ...tokens });
      }
    }
    for (let start = 0; start < cases.length; start += 256) {
      const batch = cases.slice(start, start + 256);
      const [reference, fallback] = await Promise.all([emissions.estimateBatch(batch), js.estimateBatch(batch)]);
      expect(reference.length).toBe(batch.length);
      expect(fallback.length).toBe(batch.length);
      batch.forEach((req, i) => {
        if (["AssemblyAI", "Parallel", "Celeris"].includes(req.provider ?? "")) {
          for (const result of [reference[i], fallback[i]]) {
            expect(result.ok).toBe(false);
            expect(result.error).toContain("Unsupported workload");
          }
        } else checkEstimate(req, fallback[i], reference[i]);
      });
    }
  } finally {
    js.stop();
  }
}, 60000);

test("Zero-Python JS fallback matches Python sidecar parity across open, closed, custom, zero, and local calls", async () => {
  const customPath = path.join(tmpDir, "js-fallback-custom-sizes.json");
  const jsClient = new EmissionsClient({ mode: "js", customSizesPath: customPath });
  expect(await jsClient.start()).toBe(true);
  expect(jsClient.backend).toBe("js-fallback");
  const h = await jsClient.health();
  expect(h.ok).toBe(true);
  expect(h.backend).toBe("js-fallback");

  try {
    const cases = [
      { model: "openai/gpt-oss-120b", provider: "DeepInfra", input_tokens: 4000, output_tokens: 500, cache_read_tokens: 2000 },
      { model: "minimax/minimax-m2.5", provider: "Amazon Bedrock", input_tokens: 20000, output_tokens: 300, cache_read_tokens: 18000 },
      { model: "meta-llama/llama-3.1-8b-instruct", provider: "DeepInfra", input_tokens: 1000, output_tokens: 400 },
      { model: "claude-sonnet-4-6", provider: "Anthropic", input_tokens: 8000, output_tokens: 600, cache_read_tokens: 6000 },
      { model: "gpt-5.2", provider: "OpenAI", input_tokens: 5000, output_tokens: 400 },
    ];
    for (const req of cases) {
      const pyRes = await emissions.estimate(req);
      const jsRes = await jsClient.estimate(req);
      checkEstimate(req, jsRes, pyRes);
      expect(jsRes.co2e_g_low).toBeLessThanOrEqual(jsRes.co2e_g_mid);
      expect(jsRes.co2e_g_mid).toBeLessThanOrEqual(jsRes.co2e_g_high);
      expect(jsRes.energy_wh).toBeGreaterThan(0);
    }

    // Zero-token and local provider edge cases
    const zeroRes = await jsClient.estimate({ model: "openai/gpt-oss-120b", provider: "DeepInfra", input_tokens: 0, output_tokens: 0 });
    expect(zeroRes.ok).toBe(true);
    expect(zeroRes.size_kind).toBe("none");
    expect(zeroRes.co2e_g_mid).toBe(0);

    const localRes = await jsClient.estimate({ model: "qwen3:32b", provider: "ollama", input_tokens: 1000, output_tokens: 200 });
    expect(localRes.ok).toBe(true);
    expect(localRes.size_kind).toBe("none");

    // Custom sizes CRUD persists cleanly without Python
    const setRes = await jsClient.setCustomSize({ model: "acme/custom-100b", total_b: 100, active_b: 20 });
    expect(setRes.ok).toBe(true);
    const customEst = await jsClient.estimate({ model: "acme/custom-100b", provider: "DeepInfra", input_tokens: 2000, output_tokens: 300 });
    expect(customEst.ok).toBe(true);
    expect(customEst.size_kind).toBe("custom");
    expect(customEst.co2e_g_mid).toBeGreaterThan(0);

    const sizesList = await jsClient.getSizes();
    expect(sizesList.ok).toBe(true);
    expect((sizesList.custom as Record<string, unknown>)["acme/custom-100b"]).toBeTruthy();

    const delRes = await jsClient.setCustomSize({ model: "acme/custom-100b", delete: true });
    expect(delRes.ok).toBe(true);
  } finally {
    jsClient.stop();
  }
});

test("EmissionsClient automatically falls back to JS estimator when Python is missing and powers full app routes", async () => {
  const ws = path.join(tmpDir, "ws-zero-py");
  fs.mkdirSync(ws, { recursive: true });
  const customPath = path.join(tmpDir, "auto-fallback-custom.json");
  const autoClient = new EmissionsClient({
    mode: "auto",
    pythonBin: "/nonexistent/python3.99-missing",
    customSizesPath: customPath,
  });
  expect(await autoClient.start()).toBe(true);
  expect(autoClient.backend).toBe("js-fallback");

  const port = 34569;
  const ctx = createApp({
    port,
    dbPath: path.join(tmpDir, "zero-py.sqlite"),
    workspaceDir: ws,
    emissions: autoClient,
  });
  const req = (p: string, init?: RequestInit) =>
    ctx.app.fetch(
      new Request(`http://127.0.0.1:${port}${p}`, {
        ...init,
        headers: {
          Host: `127.0.0.1:${port}`,
          Authorization: `Bearer ${ctx.token}`,
          ...(init?.headers ?? {}),
        },
      }),
    );

  try {
    const hRes = await req("/api/health");
    expect(hRes.status).toBe(200);
    const hJson = (await hRes.json()) as { ok: boolean; emissions: { ok: boolean; backend: string } };
    expect(hJson.ok).toBe(true);
    expect(hJson.emissions.ok).toBe(true);
    expect(hJson.emissions.backend).toBe("js-fallback");

    const nowNs = Date.now() * 1_000_000;
    const otlpRes = await req("/v1/traces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resourceSpans: [
          {
            scopeSpans: [
              {
                spans: [
                  {
                    traceId: "trace-zero-py-1",
                    spanId: "span-zero-py-1",
                    name: "chat",
                    startTimeUnixNano: nowNs,
                    endTimeUnixNano: nowNs + 500_000_000,
                    attributes: [
                      { key: "gen_ai.provider.name", value: { stringValue: "DeepInfra" } },
                      { key: "gen_ai.request.model", value: { stringValue: "openai/gpt-oss-120b" } },
                      { key: "gen_ai.usage.input_tokens", value: { intValue: 4000 } },
                      { key: "gen_ai.usage.output_tokens", value: { intValue: 400 } },
                    ],
                  },
                ],
              },
            ],
          },
        ],
      }),
    });
    expect(otlpRes.status).toBe(200);
    const spans = ctx.db.getTraceSpans("trace-zero-py-1");
    expect(spans.length).toBe(1);
    expect(spans[0].co2e_g_mid).toBeGreaterThan(0);

    // Offline Data Centre Power Map static assets serve under strict allowlist and reject traversal
    for (const assetPath of ["/dc/d3.v7.min.js", "/dc/d3-sankey.min.js", "/dc/dc-power-data.js", "/dc/dc-power-viz.js", "/dc/dc-power-viz.css"]) {
      const aRes = await req(assetPath);
      expect(aRes.status).toBe(200);
      expect((await aRes.text()).length).toBeGreaterThan(100);
    }
    const travRes = await req("/dc/../README.md");
    expect(travRes.status).toBe(404);
  } finally {
    ctx.dispose();
    autoClient.stop();
  }
});

test("Closed-model sessions expose assumed size rows, evidence grades, and low/high tier totals in both backends", async () => {
  const jsClient = new EmissionsClient({ mode: "js" });
  expect(await jsClient.start()).toBe(true);
  try {
    const req = { model: "claude-sonnet-5", provider: "Anthropic", input_tokens: 4000, output_tokens: 800 };
    const pyEst = await emissions.estimate(req);
    const jsEst = await jsClient.estimate(req);
    for (const est of [pyEst, jsEst]) {
      expect(est.ok).toBe(true);
      expect(est.size_kind).toBe("estimated");
      expect(est.size_tier).toBe("claude-sonnet-5");
      expect(est.size_evidence).toBe("weak to moderate");
      expect(est.size_pairs).toEqual({ low: [350, 25], mid: [700, 50], high: [1500, 100] });
      expect(est.size_co2e_g_low).toBeGreaterThan(0);
      expect(est.size_co2e_g_low!).toBeLessThan(est.co2e_g_mid);
      expect(est.size_co2e_g_high!).toBeGreaterThan(est.co2e_g_mid);
    }
    expect(Math.abs(pyEst.size_co2e_g_low! - jsEst.size_co2e_g_low!) / pyEst.size_co2e_g_low!).toBeLessThan(0.15);
    expect(Math.abs(pyEst.size_co2e_g_high! - jsEst.size_co2e_g_high!) / pyEst.size_co2e_g_high!).toBeLessThan(0.15);

    const openEst = await emissions.estimate({ model: "deepseek/deepseek-v3.1", provider: "DeepSeek", input_tokens: 4000, output_tokens: 800 });
    expect(openEst.size_kind).toBe("published");
    expect(openEst.size_evidence).toBeNull();
    expect(openEst.size_co2e_g_low).toBe(openEst.co2e_g_mid);
    expect(openEst.size_co2e_g_high).toBe(openEst.co2e_g_mid);

    // Import a closed-model session and verify /api/usage-days and /api/sessions/:id carry size assumptions
    const root = path.join(tmpDir, "closed-assumptions");
    const proj = path.join(root, "-Users-dev-closed");
    fs.mkdirSync(proj, { recursive: true });
    fs.writeFileSync(
      path.join(proj, "s-closed.jsonl"),
      [
        JSON.stringify({
          sessionId: "closed-sess-1",
          timestamp: "2026-12-15T10:00:00Z",
          cwd: "/Users/dev/closed",
          message: { role: "user", content: "Refactor auth middleware" },
        }),
        JSON.stringify({
          sessionId: "closed-sess-1",
          requestId: "req-closed-1",
          timestamp: "2026-12-15T10:00:05Z",
          message: {
            id: "msg-closed-1",
            role: "assistant",
            model: "claude-sonnet-5",
            content: [{ type: "text", text: "Done." }],
            usage: { input_tokens: 5000, cache_read_input_tokens: 1000, output_tokens: 600 },
          },
        }),
      ].join("\n"),
    );

    const db = new AppDatabase(":memory:");
    try {
      const imp = await importLocalSessions(db, emissions, {
        claudeRoots: [root],
        codexRoots: [],
        piRoots: [],
        opencodeRoots: [],
        geminiRoots: [],
        antigravityRoots: [],
      });
      expect(imp.imported).toBe(1);
      const days = db.usageDays() as Array<{
        id: string;
        carbon: number;
        size_kind: string;
        size_low: number;
        size_high: number;
        estimated_share: number;
        size_assumptions: string;
      }>;
      expect(days).toHaveLength(1);
      expect(days[0].size_kind).toBe("estimated");
      expect(days[0].size_low).toBeGreaterThan(0);
      expect(days[0].size_low).toBeLessThan(days[0].carbon);
      expect(days[0].size_high).toBeGreaterThan(days[0].carbon);
      expect(days[0].estimated_share).toBeCloseTo(1, 5);
      const parsed = JSON.parse(days[0].size_assumptions) as Array<{
        tier: string;
        evidence: string;
        pairs: { low: number[]; mid: number[]; high: number[] };
        co2e_g_low_tier: number;
        co2e_g_mid_tier: number;
        co2e_g_high_tier: number;
      }>;
      expect(parsed).toHaveLength(1);
      expect(parsed[0].tier).toBe("claude-sonnet-5");
      expect(parsed[0].evidence).toBe("weak to moderate");
      expect(parsed[0].pairs.mid).toEqual([700, 50]);
      expect(parsed[0].co2e_g_low_tier).toBeCloseTo(days[0].size_low, 6);
      expect(parsed[0].co2e_g_high_tier).toBeCloseTo(days[0].size_high, 6);
    } finally {
      db.close();
    }
  } finally {
    jsClient.stop();
  }
});

describe("Imported text is opt-in and can be deleted", () => {
  const secret = "zebrafish-kumquat";
  const setup = (name: string) => {
    const root = path.join(tmpDir, name, "projects");
    const proj = path.join(root, "-Users-dev-private");
    fs.mkdirSync(proj, { recursive: true });
    const line = (id: string, n: number) => [
      JSON.stringify({ sessionId: id, timestamp: "2026-12-10T10:00:00Z", cwd: "/Users/dev/private", message: { role: "user", content: `${secret} question ${n}` } }),
      JSON.stringify({ sessionId: id, requestId: `r${n}`, timestamp: "2026-12-10T10:00:05Z", message: { id: `m${n}`, role: "assistant", model: "claude-sonnet-4-5", content: [{ type: "text", text: `${secret} answer` }], usage: { input_tokens: 500, output_tokens: 100 } } }),
    ].join("\n") + "\n";
    fs.writeFileSync(path.join(proj, "a.jsonl"), line("a", 1));
    fs.writeFileSync(path.join(proj, "b.jsonl"), line("b", 2));
    const dbPath = path.join(tmpDir, name, "db.sqlite");
    const opts = { claudeRoots: [root], codexRoots: [], piRoots: [], opencodeRoots: [], geminiRoots: [], antigravityRoots: [] };
    // Any trace of the words in the database, its write-ahead log or shared memory file.
    const onDisk = () => ["", "-wal", "-shm"].some((ext) => fs.existsSync(dbPath + ext) &&
      [secret, "zebrafish", "kumquat"].some((word) => fs.readFileSync(dbPath + ext).includes(word)));
    return { dbPath, opts, onDisk, append: () => fs.appendFileSync(path.join(proj, "a.jsonl"), line("a", 3)) };
  };

  test("the default import keeps usage and writes no message text or title to disk", async () => {
    const { dbPath, opts, onDisk } = setup("usage-only");
    const db = new AppDatabase(dbPath);
    try {
      expect((await importLocalSessions(db, emissions, opts)).imported).toBe(2);
      const { session, messages } = db.getSession("claude-code:a");
      expect(messages).toEqual([]);
      expect(session!.title).toBe("private session");
      expect(session!.input_tokens).toBe(500);
      expect(session!.messages).toBe(2);
      expect(db.matchingSessions("zebrafish")).toEqual([]);
      expect(onDisk()).toBe(false);
    } finally { db.close(); }
    expect(onDisk()).toBe(false);
  });

  test("opting in later saves the text of unchanged files, and a usage-only import leaves saved text alone", async () => {
    const { dbPath, opts, append } = setup("opt-in");
    const db = new AppDatabase(dbPath);
    try {
      await importLocalSessions(db, emissions, opts);
      expect((await importLocalSessions(db, emissions, { ...opts, saveText: true })).imported).toBe(2);
      expect((await importLocalSessions(db, emissions, { ...opts, saveText: true })).skippedUnchanged).toBe(2);
      expect(db.matchingSessions("zebrafish").sort()).toEqual(["claude-code:a", "claude-code:b"]);
      append();
      expect((await importLocalSessions(db, emissions, opts)).imported).toBe(1);
      const { session, messages } = db.getSession("claude-code:a");
      expect(messages).toHaveLength(2);
      expect(session!.title).toBe(`${secret} question 1`);
      expect(session!.input_tokens).toBe(1000);
    } finally { db.close(); }
  });

  test("reimport refreshes stale estimates only after successful estimation, keeping saved text", async () => {
    const { dbPath, opts } = setup("estimate-version");
    const db = new AppDatabase(dbPath);
    const js = new EmissionsClient({ mode: "js", customSizesPath: path.join(tmpDir, "version-sizes.json") });
    try {
      expect(await js.start()).toBe(true);
      expect((await importLocalSessions(db, js, { ...opts, saveText: true })).imported).toBe(2);
      const id = "claude-code:a";
      const first = db.getSession(id);
      expect(first.session!.embodied_g).toBeGreaterThan(0);
      db.db.query("UPDATE sessions SET explain_json = '{}', embodied_g = 1234 WHERE id = ?").run(id);
      expect((await importLocalSessions(db, new EmissionsClient(), opts)).errors).toBe(2);
      expect(db.getSession(id).session!.embodied_g).toBe(1234);
      expect((await importLocalSessions(db, js, opts)).imported).toBe(1);
      const refreshed = db.getSession(id);
      expect(refreshed.session!.embodied_g).toBe(first.session!.embodied_g);
      expect(refreshed.messages).toEqual(first.messages);
      expect((await importLocalSessions(db, js, opts)).skippedUnchanged).toBe(2);
      expect((await importLocalSessions(db, emissions, opts)).imported).toBe(2);
    } finally {
      js.stop();
      db.close();
    }
  });

  test("deleting also clears words left in freed pages by earlier versions", async () => {
    const { dbPath, opts, onDisk } = setup("leftovers");
    const db = new AppDatabase(dbPath);
    try {
      await importLocalSessions(db, emissions, { ...opts, saveText: true });
      db.db.exec("PRAGMA secure_delete = OFF; DELETE FROM messages WHERE session_id = 'claude-code:b';");
      expect(onDisk()).toBe(true);
      db.deleteAllText();
      expect(onDisk()).toBe(false);
    } finally { db.close(); }
  });

  test("the routes delete one session or all text, and the words leave the database files", async () => {
    const { dbPath, opts, onDisk } = setup("delete");
    const port = 34571;
    const ctx = createApp({ port, dbPath, workspaceDir: tmpDir, emissions });
    const req = (p: string, init: RequestInit = {}, auth: string = ctx.token) => ctx.app.fetch(new Request(`http://127.0.0.1:${port}${p}`, {
      ...init, headers: { Host: `127.0.0.1:${port}`, Authorization: `Bearer ${auth}`, "Content-Type": "application/json", ...(init.headers ?? {}) },
    }));
    try {
      await importLocalSessions(ctx.db, emissions, { ...opts, saveText: true });
      expect(onDisk()).toBe(true);
      const span = (traceId: string) => ({ traceId, spanId: "same-id", name: "llm.call", startTimeUnixNano: "1", endTimeUnixNano: "2",
        attributes: ["input.value", "output.value", "acme.custom"].map(key => ({ key, value: { stringValue: `${secret} in ${traceId}` } })) });
      expect((await req("/v1/traces", { method: "POST", body: JSON.stringify({ resourceSpans: [{ scopeSpans: [{ spans: [span("t1"), span("t2")] }] }] }) })).status).toBe(200);
      expect(["t1", "t2"].map(t => ctx.db.getTraceSpans(t).map(s => s.input))).toEqual([[`${secret} in t1`], [`${secret} in t2`]]);
      expect(await (await req("/api/saved-text")).json()).toEqual({ sessions: 2, traces: 2 });
      expect((await req("/api/saved-text", { method: "DELETE" }, "wrong")).status).toBe(401);
      expect((await req("/api/saved-text", { method: "DELETE", headers: { Origin: "http://evil.example" } })).status).toBe(403);
      expect((await req("/api/import", { method: "POST", body: JSON.stringify({ agents: [], saveText: "yes" }) })).status).toBe(400);

      const b = "/api/sessions/" + encodeURIComponent("claude-code:b");
      expect((await req(b, { method: "DELETE" })).status).toBe(200);
      expect((await req(b)).status).toBe(404);
      expect((await req(b, { method: "DELETE" })).status).toBe(404);
      expect(ctx.db.matchingSessions("zebrafish")).toEqual(["claude-code:a"]);
      expect(ctx.db.usageDays()).toHaveLength(1);

      expect(await (await req("/api/saved-text", { method: "DELETE" })).json()).toEqual({ ok: true, sessions: 1, traces: 2 });
      expect(await (await req("/api/saved-text")).json()).toEqual({ sessions: 0, traces: 0 });
      expect(ctx.db.getTraceSpans("t1")).toHaveLength(1);
      const { session, messages } = ctx.db.getSession("claude-code:a");
      expect(messages).toEqual([]);
      expect(session!.title).toBe("private session");
      expect(session!.input_tokens).toBe(500);
      expect(onDisk()).toBe(false);
    } finally { ctx.dispose(); }
    expect(onDisk()).toBe(false);
  });
});

test("traces saved by earlier versions keep their spans, and a repeated span ID no longer replaces one", () => {
  const dbPath = path.join(tmpDir, "spans-v2.sqlite");
  new AppDatabase(dbPath).close();
  const raw = new Database(dbPath);
  const { sql } = raw.query("SELECT sql FROM sqlite_master WHERE name = 'spans'").get() as { sql: string };
  raw.exec("DROP TABLE spans;" + sql.replace("span_id TEXT NOT NULL", "span_id TEXT PRIMARY KEY").replace(/,\s*PRIMARY KEY\(trace_id, span_id\)/, ""));
  raw.exec("INSERT INTO spans (trace_id, span_id, name, start_ns, end_ns, input) VALUES ('old', 's', 'kept', 1, 2, 'text'); PRAGMA user_version = 2;");
  raw.close();
  for (let open = 0; open < 2; open++) {
    const db = new AppDatabase(dbPath);
    const [span] = db.getTraceSpans("old");
    expect([span.name, span.input]).toEqual(["kept", "text"]);
    db.insertSpan({ ...span, trace_id: "new", name: "other" });
    expect(db.getTraceSpans("old")).toHaveLength(1);
    expect(db.getTraceSpans("new")).toHaveLength(1);
    db.close();
  }
});

test("both estimators skip the same local providers, and one failure does not stop a batch", async () => {
  const js = new EmissionsClient({ mode: "js", customSizesPath: path.join(tmpDir, "local-providers.json") });
  expect(await js.start()).toBe(true);
  const call = (provider: string): EmissionRequest => ({ model: "openai/gpt-oss-120b", provider, input_tokens: 1000, output_tokens: 100 });
  const local = usageSpec.local_providers;
  expect(local).toEqual(expect.arrayContaining(["oss", "vllm", "lm-studio", "ollama"]));
  for (const client of [js, emissions]) {
    for (const est of await client.estimateBatch(local.map(call))) {
      expect(est.ok).toBe(true);
      expect(est.size_kind).toBe("none");
      expect(est.co2e_g_mid).toBe(0);
    }
  }
  const fallback = (js as unknown as { fallback: { annualDb: { zones: Record<string, unknown> } } }).fallback;
  const good = (await js.estimate(call("DeepInfra")));
  const zones = fallback.annualDb.zones;
  fallback.annualDb.zones = {};
  const [bad, skipped] = await js.estimateBatch([call("DeepInfra"), call("ollama")]);
  expect((await js.estimate(call("DeepInfra"))).ok).toBe(false);
  fallback.annualDb.zones = zones;
  expect(good.ok).toBe(true);
  expect(bad.ok).toBe(false);
  expect(bad.error).toContain("JavaScript estimator failed");
  expect(skipped.ok).toBe(true);
  js.stop();
});
