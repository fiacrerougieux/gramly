import { afterAll, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AppDatabase } from "../src/db.ts";
import { EmissionsClient } from "../src/emissions.ts";
import { importLocalSessions } from "../src/importers/index.ts";
import { replyMs, speedTable, timedMs, type SpeedSample } from "../src/importers/speeds.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-speeds-"));
const claude = path.join(root, "claude"), codex = path.join(root, "codex");
afterAll(() => fs.rmSync(root, { recursive: true, force: true }));

const at = (minute: number, second: number) => new Date(Date.UTC(2026, 10, 3, 9, minute, second)).toISOString();
const lines = (rows: unknown[]) => rows.map(row => JSON.stringify(row)).join("\n") + "\n";

/** Six timed Claude replies, one untimed, one model without timings, and a Codex session. */
function writeLogs() {
  fs.mkdirSync(path.join(claude, "-work-demo"), { recursive: true });
  fs.mkdirSync(codex, { recursive: true });
  const reply = (id: number, model: string, when: string, out: number) => ({
    type: "assistant", timestamp: when, sessionId: "s1", cwd: "/work/demo", requestId: `req_${id}`,
    message: { id: `msg_${id}`, role: "assistant", model, content: [],
      usage: { input_tokens: 900, cache_read_input_tokens: 40000, cache_creation_input_tokens: 2000, output_tokens: out } },
  });
  fs.writeFileSync(path.join(claude, "-work-demo", "s1.jsonl"), lines([
    ...Array.from({ length: 6 }, (_, i) => [
      { type: "api-request", timestamp: at(i, 0) },
      reply(i, "claude-opus-5-5", at(i, 4), 700 + i * 100),
      reply(i, "claude-opus-5-5", at(i, 9 + i), 700 + i * 100),
    ]).flat(),
    reply(10, "claude-opus-5-5", at(20, 0), 1500),
    reply(11, "claude-haiku-5-5", at(21, 0), 1200),
  ]));
  fs.writeFileSync(path.join(codex, "rollout-1.jsonl"), lines([
    { type: "session_meta", timestamp: at(30, 0), payload: { id: "c1", cwd: "/work/demo", model_provider: "openai" } },
    { type: "turn_context", timestamp: at(30, 0), payload: { model: "gpt-5.4" } },
    ...Array.from({ length: 6 }, (_, i) => [
      { type: "response_item", timestamp: at(31 + i, 0), payload: { type: "message", role: "user", content: [] } },
      { type: "token_usage_record", timestamp: at(31 + i, 12 + i), payload: { response_id: `r${i}`,
        usage: { input_tokens: 30000, cached_input_tokens: 20000, output_tokens: 900 + i * 50 } } },
    ]).flat(),
  ]));
}

test("the dashboard and grams-report give the same total for the same logs", async () => {
  writeLogs();
  const out = path.join(root, "report");
  const run = spawnSync(process.env.PYTHON_BIN ?? "python3", [path.resolve(import.meta.dir, "../../report.py"),
    "--claude-dir", claude, "--codex-dir", codex, "--no-discovery", "--no-cache", "--yes", "--out", out],
    { encoding: "utf8", env: { ...process.env, HOME: root, XDG_CACHE_HOME: path.join(root, "cache") } });
  expect(run.stderr + run.stdout).toContain("Estimated 14 calls");
  const report = JSON.parse(fs.readFileSync(path.join(out, "report.json"), "utf8"));

  for (const mode of ["python", "js"] as const) {
    const db = new AppDatabase(":memory:");
    const emissions = new EmissionsClient({ port: 18931, mode, customSizesPath: path.join(root, "sizes.json") });
    try {
      expect(await emissions.start()).toBe(true);
      const options = { agents: ["claude-code", "codex"] as ("claude-code" | "codex")[], claudeRoots: [claude], codexRoots: [codex] };
      const result = await importLocalSessions(db, emissions, options);
      expect(result.errors).toBe(0);
      const total = db.db.query("SELECT sum(co2e_g_low) low, sum(co2e_g_mid) mid, sum(co2e_g_high) high FROM sessions").get() as
        { low: number; mid: number; high: number };
      for (const key of ["low", "mid", "high"] as const)
        expect(Math.abs(total[key] / report.total[{ low: "lo", mid: "mid", high: "hi" }[key]] - 1)).toBeLessThan(0.005);
      expect((await importLocalSessions(db, emissions, options)).imported).toBe(0);
    } finally {
      emissions.stop();
      db.close();
    }
  }
}, 60000);

test("reply speeds need five timed calls, count each request once and ignore stalled replies", () => {
  const four: SpeedSample[] = [1, 2, 3, 4].map(n => ["anthropic/claude-opus-5.5", n / 100, `r${n}`]);
  expect(speedTable([...four, four[0]]).size).toBe(0);
  const table = speedTable([...four, ["anthropic/claude-opus-5.5", 0.05, "r5"]]);
  expect(table.get("anthropic/claude-opus-5.5")).toBe(0.03);
  const call = { model: "claude-opus-5-5", provider: "Anthropic", outputTokens: 100 };
  expect(replyMs(call, table)).toBe(3000);
  expect(replyMs({ ...call, generationTimeMs: 1234 }, table)).toBe(1234);
  expect(replyMs({ ...call, model: "claude-haiku-5-5" })).toBeCloseTo(100 / 124.9 * 1000, 0);
  expect(replyMs({ ...call, model: "acme/unknown" })).toBeUndefined();
  expect(timedMs(0, 1800 * 1000 + 1)).toBeUndefined();
  expect(timedMs(5, 5)).toBeUndefined();
});
