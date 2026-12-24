import { Database } from "bun:sqlite";
import { test, expect } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import fixtures from "../../fixtures/usage/sources.json";
import { AppDatabase } from "../src/db.ts";
import { EmissionsClient } from "../src/emissions.ts";
import { createApp } from "../src/server.ts";
import { importLocalSessions, scanLocalSessions } from "../src/importers/index.ts";
import { parseUsage, native, type UsageAgent } from "../src/importers/usage.ts";

test("Shared source fixtures reconcile database, export and local log counters", async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-fixtures-"));
  const db = new AppDatabase(":memory:");
  const emissions = new EmissionsClient({ mode: "js" });
  try {
    await emissions.start();
    for (const f of fixtures) {
      const agent = f.agent as UsageAgent;
      const filePath = path.join(tmp, agent, f.path);
      fs.mkdirSync(path.dirname(filePath), { recursive: true });
      if (f.sql) {
        const src = new Database(filePath);
        src.exec(f.sql);
        src.close();
      } else
        fs.writeFileSync(
          filePath,
          f.text ?? f.records?.map((i) => JSON.stringify(i)).join("\n") ?? JSON.stringify(f.doc),
        );
      const stats = { skipped: 0, duplicates: 0 };
      const sessions = parseUsage({ agent, filePath, project: "", size: 1, mtimeMs: 1 }, stats);
      expect(stats.skipped).toBe(0);
      expect(sessions).toHaveLength(1);
      expect(JSON.stringify(sessions)).not.toContain("private-");
      const [c] = sessions[0].calls;
      expect(c.createdAt).toBe("2026-01-01T12:00:00.000Z");
      if (f.excluded) {
        expect(c.excluded).toBe("C");
        expect(c.inputTokens + c.outputTokens).toBe(120);
      } else {
        expect(c.excluded).toBeUndefined();
        expect([c.inputTokens, c.outputTokens, c.cacheReadTokens, c.cacheWriteTokens, c.reasoningTokens]).toEqual([
          100,
          20,
          30,
          f.write ?? 10,
          f.reasoning ?? 0,
        ]);
      }
    }
    const options = {
      agents: native,
      usageRoots: Object.fromEntries(native.map((a) => [a, [path.join(tmp, a)]])),
      claudeRoots: [],
      codexRoots: [],
      piRoots: [],
      opencodeRoots: [],
      geminiRoots: [],
      antigravityRoots: [],
    };
    expect(scanLocalSessions(options).totalFiles).toBe(12);
    for (let i = 0; i < 2; i++) {
      const result = await importLocalSessions(db, emissions, options);
      expect(result.errors).toBe(0);
      for (const f of fixtures)
        if (f.agent === "otel" || f.agent === "cursor") {
          const text = fs.readFileSync(path.join(tmp, f.agent, f.path), "utf8");
          expect((await importLocalSessions(db, emissions, { upload: { agent: f.agent, text } })).errors).toBe(0);
        }
      const rows = db.usageDays() as { tokens: number; aggregate_tokens: number }[];
      expect(rows.reduce((n, r) => n + r.tokens, 0)).toBe(1200);
      expect(rows.reduce((n, r) => n + r.aggregate_tokens, 0)).toBe(480);
      expect(db.getSessionsSummary().totals.input_tokens).toBe(1000);
      expect(db.getSessionsSummary().totals.output_tokens).toBe(200);
      expect(db.importStats().matches).toEqual({removed:1});
      expect(JSON.stringify(db.listSessions())).not.toContain("private-");
      expect(db.matchingSessions("private")).toHaveLength(0);
    }
  } finally {
    db.close();
    emissions.stop();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Date selection follows individual calls, with the original session retained", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-days-"));
  const db = new AppDatabase(":memory:");
  const emissions = new EmissionsClient({ mode: "js" });
  try {
    await emissions.start();
    // Bun's test runner forces JS to UTC even when SQLite and the browser use local time.
    const date = new Date(
      (db.db.query("SELECT unixepoch('2026-01-03 00:00:00','utc')*1000 AS start").get() as { start: number })
        .start,
    );
    const data = [
      { type: "session_meta", payload: { id: "example" } },
      ...[0, 1].map((i) => ({
        type: "token_usage_record",
        timestamp: new Date(+date + (i ? 1000 : -1000)).toISOString(),
        payload: {
          response_id: "r" + i,
          model: "gpt-5",
          usage: { input_tokens: 100 * (i + 1), output_tokens: 20 },
        },
      })),
    ];
    fs.writeFileSync(path.join(root, "rollout-example.jsonl"), data.map((r) => JSON.stringify(r)).join("\n"));
    const res = await importLocalSessions(db, emissions, {
      agents: ["codex"],
      codexRoots: [root],
      range: { start: +date, endExclusive: +date + 60000 },
    });
    expect(res.imported).toBe(1);
    expect(db.listSessions()[0].input_tokens).toBe(300);
    expect((db.usageDays() as any[]).map((x) => x.tokens)).toEqual([220, 120]);
  } finally {
    db.close();
    emissions.stop();
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("Copilot checkpoints become increments for every counter and restart with each session", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "gramly-copilot-"));
  try {
    const filePath = path.join(root, "events.jsonl");
    const start = (sessionId: string) => ({ type: "session.start", data: { sessionId } });
    const checkpoint = (inputTokens: number, outputTokens: number, cacheReadTokens: number, reasoningTokens: number) => ({
      type: "session.usage_checkpoint",
      timestamp: "2026-01-01T12:00:00Z",
      data: { modelMetrics: { "gpt-5": { usage: { inputTokens, outputTokens, cacheReadTokens, reasoningTokens } } } },
    });
    const rows = [start("a"), checkpoint(100, 20, 50, 5), checkpoint(150, 30, 70, 9), start("b"), checkpoint(40, 10, 0, 0)];
    fs.writeFileSync(filePath, rows.map((r) => JSON.stringify(r)).join("\n"));
    const stats = { skipped: 0, duplicates: 0 };
    const sessions = parseUsage({ agent: "copilot", filePath, project: "", size: 1, mtimeMs: 1 }, stats);
    expect(
      sessions.map((s) => s.calls.map((c) => [c.inputTokens, c.outputTokens, c.cacheReadTokens, c.reasoningTokens])),
    ).toEqual([[[100, 20, 50, 5], [50, 10, 20, 4]], [[40, 10, 0, 0]]]);
    expect(stats.skipped).toBe(0);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test("Local export import requires dashboard auth, allowlisted source and file bytes", async () => {
  const ctx = createApp({ dbPath: ":memory:", port: 3199, emissions: new EmissionsClient({ mode: "js" }) });
  try {
    await ctx.emissions.start();
    const body = fixtures.find((f) => f.agent === "cursor")!.text!;
    const headers = {
      host: "127.0.0.1:3199",
      authorization: "Bearer " + ctx.token,
      "content-length": String(body.length),
    };
    const post = (kind: string, h: Record<string, string>) =>
      ctx.app.request("http://127.0.0.1:3199/api/import-export/" + kind, { method: "POST", body, headers: h });
    expect((await post("cursor", { ...headers, authorization: "" })).status).toBe(401);
    expect((await post("cursor", { ...headers, origin: "https://example.org" })).status).toBe(403);
    expect((await post("file", headers)).status).toBe(400);
    expect((await post("cursor", headers)).status).toBe(200);
    expect(ctx.db.usageDays()).toMatchObject([{ tokens: 120, complete: 1 }]);
  } finally {
    ctx.emissions.stop();
    ctx.dispose();
  }
});
