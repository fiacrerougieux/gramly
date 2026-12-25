import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import { streamSSE } from "hono/streaming";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AgentManager, listAvailableModels, listProviderStatuses, saveProviderKey } from "./agent.ts";
import { AppDatabase } from "./db.ts";
import { EmissionsClient } from "./emissions.ts";
import usageSpec from "../../data/usage_sources.json";
import { ALL_AGENTS, importLocalSessions, scanLocalSessions } from "./importers/index.ts";
import {
  applyRefinement,
  compareRefinementTraces,
  proposeRefinement,
  rejectRefinement,
  rollbackRefinement,
} from "./refine.ts";
import { ApprovalManager } from "./security/approvals.ts";
import { SandboxedBashRunner } from "./security/jail.ts";
import { ingestOtlpJson } from "./tracing/otlp.ts";

const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;

export interface AppServerOptions {
  port?: number;
  workspaceDir?: string;
  dbPath?: string;
  emissions?: EmissionsClient;
  bashRunner?: SandboxedBashRunner;
}

export function createApp(options?: AppServerOptions) {
  const port = options?.port ?? Number(process.env.PORT || 3000);
  const dbPath =
    options?.dbPath ?? process.env.TOKEN_TRACE_DB ?? path.resolve(import.meta.dir, "..", "data", "token-trace.sqlite");

  const token = crypto.randomUUID();
  const traceToken = crypto.randomUUID();
  // Chat can edit files and run commands, so it needs a folder chosen on purpose.
  const chosenWorkspace = options?.workspaceDir ?? process.env.GRAMLY_WORKSPACE;
  const workspaceDir = chosenWorkspace ? fs.realpathSync(chosenWorkspace) : "";
  const workspaceAllowed = (requested?: string) =>
    workspaceDir !== "" && workspaceDir !== path.parse(workspaceDir).root && workspaceDir !== fs.realpathSync(os.homedir()) &&
    (requested === undefined || requested === workspaceDir) &&
    fs.realpathSync(workspaceDir) === workspaceDir;
  const db = new AppDatabase(dbPath);
  const emissions = options?.emissions ?? new EmissionsClient();
  const approvals = new ApprovalManager();
  const bashRunner = options?.bashRunner ?? new SandboxedBashRunner();
  const agent = new AgentManager({
    traceToken,
    otlpUrl: `http://127.0.0.1:${port}/v1/traces`,
    phoenixUrl: process.env.PHOENIX_OTLP_URL,
    approvals,
    bashRunner,
    emissions,
  });

  const app = new Hono();

  const dcAssets: Record<string, string> = {
    "/dc/d3.v7.min.js": "vendor/d3.v7.min.js",
    "/dc/d3-sankey.min.js": "vendor/d3-sankey.min.js",
    "/dc/dc-power-data.js": "dc-power-data.js",
    "/dc/dc-power-viz.js": "dc-power-viz.js",
    "/dc/dc-power-viz.css": "dc-power-viz.css",
  };
  const assets = new Set([
    "/", "/index.html", "/app.js", "/api.js", "/dashboard.js", "/styles.css", "/mark.svg",
    ...Object.keys(dcAssets),
  ]);
  app.use("*", async (c, next) => {
    const host = c.req.header("host");
    const origin = c.req.header("origin");
    const site = c.req.header("sec-fetch-site");
    if ((host !== "127.0.0.1:" + port && host !== "localhost:" + port) ||
        (origin !== undefined && origin !== "http://" + host) ||
        (site && site !== "none" && site !== "same-origin")) {
      return c.json({ error: "Forbidden origin or host" }, 403);
    }
    c.header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'");
    c.header("Referrer-Policy", "no-referrer");
    c.header("X-Content-Type-Options", "nosniff");
    c.header("Cache-Control", "no-store");
    if (!assets.has(c.req.path)) {
      const auth = c.req.header("authorization");
      if (auth !== "Bearer " + token && !(c.req.path === "/v1/traces" && auth === "Bearer " + traceToken)) {
        return c.json({ error: "Open the private link printed by Gramly." }, 401);
      }
    }
    await next();
  });

  // ---- Health & Status ----
  app.get("/api/health", async (c) => {
    const [emHealth, modelsInfo] = await Promise.all([emissions.health(), listAvailableModels()]);
    return c.json({
      ok: true,
      workspaceDefault: workspaceDir,
      homeDir: os.homedir(),
      emissions: emHealth,
      sandbox: bashRunner.getStatus(),
      ollamaAvailable: modelsInfo.ollamaAvailable,
      providers: modelsInfo.providers,
    });
  });

  // ---- First-run Scan & Session Archive ----
  app.get("/api/scan", (c) => {
    const result = scanLocalSessions();
    const summary = db.getSessionsSummary();
    return c.json({ ...result, alreadyImported: summary.totals.sessions });
  });

  app.post("/api/import", async (c) => {
    const body = (await c.req.json().catch(() => null)) as {
      range?: { start: number; endExclusive: number };
      agents?: typeof ALL_AGENTS;
      maxFiles?: number;
      saveText?: boolean;
    };
    if (!body || typeof body !== "object" || Array.isArray(body)) return c.json({ok:false},400);
    if (body.agents !== undefined && (!Array.isArray(body.agents) || body.agents.some(a=>!ALL_AGENTS.includes(a))))
      return c.json({ok:false,error:"Invalid agent"},400);
    if (body.saveText !== undefined && typeof body.saveText !== "boolean")
      return c.json({ok:false,error:"saveText must be true or false"},400);
    const range = body.range;
    if (range !== undefined && (!range || !Number.isSafeInteger(range.start) ||
        !Number.isSafeInteger(range.endExclusive) || range.start >= range.endExclusive)) {
      return c.json({ok:false,error:"Invalid date range"},400);
    }
    const result = await importLocalSessions(db, emissions, {
      range,
      agents: body.agents,
      maxFiles: body.maxFiles,
      saveText: body.saveText,
    });
    return c.json({ ok: true, ...result });
  });

  // Accept file contents only. Uploaded strings are never treated as paths.
  app.post("/api/import-export/:source", async c=>{
    const agent=c.req.param("source");
    if(agent!=="cursor" && agent!=="otel") return c.json({ok:false},400);
    const max=MAX_UPLOAD_BYTES;
    const length=Number(c.req.header("content-length"));
    if(!Number.isSafeInteger(length)||length<1||length>max) return c.json({ok:false},413);
    const text=await c.req.text();
    const result=await importLocalSessions(db,emissions,{upload:{agent,text}});
    return c.json({ok:true,...result});
  });
  app.get("/api/usage-days",c=>c.json({sessions:db.usageDays(),diagnostics:db.importStats(),labels:Object.fromEntries(
    Object.entries(usageSpec.sources).map(([key,cfg])=>[key,cfg.label]))}));
  app.get("/api/analytics/search", (c) => c.json({ ids: db.matchingSessions(c.req.query("q") || "") }));
  app.get("/api/analytics", (c) => c.json({ sessions: db.analyticsSessions() }));

  app.get("/api/sessions/summary", (c) => {
    return c.json(db.getSessionsSummary());
  });

  app.get("/api/sessions", (c) => {
    const agentFilter = c.req.query("agent") || undefined;
    const projectFilter = c.req.query("project") || undefined;
    const limit = Number(c.req.query("limit") || 200);
    return c.json({ sessions: db.listSessions({ agent: agentFilter, project: projectFilter, limit }) });
  });

  app.get("/api/sessions/:id", (c) => {
    const id = decodeURIComponent(c.req.param("id"));
    const detail = db.getSession(id);
    if (!detail.session) return c.json({ ok: false, error: "Session not found" }, 404);
    return c.json(detail);
  });

  app.delete("/api/sessions/:id", (c) => {
    const id = decodeURIComponent(c.req.param("id"));
    if (!db.deleteSession(id)) return c.json({ ok: false, error: "Session not found" }, 404);
    return c.json({ ok: true });
  });

  app.get("/api/saved-text", (c) => c.json(db.savedText()));
  app.delete("/api/saved-text", (c) => c.json({ ok: true, ...db.deleteAllText() }));

  app.get("/api/search", (c) => {
    const q = c.req.query("q") || "";
    const limit = Number(c.req.query("limit") || 50);
    return c.json({ query: q, results: db.searchMessages(q, limit) });
  });

  // ---- Emissions Closed-Model Size Assumptions ----
  app.get("/api/sizes", async (c) => {
    try {
      return c.json(await emissions.getSizes());
    } catch (err) {
      return c.json({ ok: false, error: String(err) }, 503);
    }
  });

  app.post("/api/sizes", async (c) => {
    const body = (await c.req.json()) as { model: string; total_b?: number; active_b?: number; delete?: boolean };
    try {
      return c.json(await emissions.setCustomSize(body));
    } catch (err) {
      return c.json({ ok: false, error: String(err) }, 503);
    }
  });

  // ---- Provider Keys & Models ----
  app.get("/api/keys", (c) => {
    return c.json({ providers: listProviderStatuses() });
  });

  app.post("/api/keys", async (c) => {
    const body = (await c.req.json()) as { provider?: string; apiKey?: string };
    const provider = (body.provider || "").trim().toLowerCase();
    if (!provider) return c.json({ ok: false, error: "provider is required" }, 400);
    try {
      saveProviderKey(provider, body.apiKey ?? "");
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 409);
    }
    return c.json({ ok: true, providers: listProviderStatuses() });
  });

  app.post("/api/keys/test", async (c) => {
    const body = (await c.req.json()) as { provider?: string; modelId?: string };
    const provider = (body.provider || "").trim().toLowerCase();
    if (!provider) return c.json({ ok: false, error: "provider is required" }, 400);
    const res = await agent.testProvider(provider, body.modelId);
    return c.json(res, res.ok ? 200 : 400);
  });

  app.get("/api/models", async (c) => {
    return c.json(await listAvailableModels());
  });

  // ---- Chat (SSE) & Approvals ----
  app.post("/api/chat", async (c) => {
    const body = (await c.req.json()) as {
      chatId?: string;
      text?: string;
      workspaceDir?: string;
      provider?: string;
      modelId?: string;
    };
    const chatId = body.chatId || crypto.randomUUID();
    const text = (body.text || "").trim();
    if (!workspaceAllowed(body.workspaceDir)) return c.json({ error: "Chat needs a project folder. Restart Gramly with GRAMLY_WORKSPACE set to its path. Your home folder cannot be used." }, 403);
    if (!text) return c.json({ ok: false, error: "text is required" }, 400);

    // Handle `/refine` slash command directly in chat
    if (text === "/refine" || text.startsWith("/refine ")) {
      const targetTrace = text.split(/\s+/)[1] || agent.getLastTraceId(chatId) || db.listTraces(1)[0]?.trace_id;
      if (!targetTrace) {
        return c.json({ ok: false, error: "No trace available to refine yet." }, 400);
      }
      const proposal = proposeRefinement(db, targetTrace, workspaceDir);
      return streamSSE(c, async (stream) => {
        await stream.writeSSE({
          data: JSON.stringify({ type: "refine_proposal", refinement: proposal }),
        });
        await stream.writeSSE({ data: JSON.stringify({ type: "done", chatId, traceId: targetTrace }) });
      });
    }

    return streamSSE(c, async (stream) => {
      const ac = new AbortController();
      stream.onAbort(() => ac.abort());

      try {
        await stream.writeSSE({ data: JSON.stringify({ type: "start", chatId }) });
        const { traceId } = await agent.prompt({
          chatId,
          workspaceDir,
          text,
          provider: body.provider,
          modelId: body.modelId,
          signal: ac.signal,
          onEvent: (ev) => {
            stream.writeSSE({ data: JSON.stringify(ev) }).catch(() => {});
          },
        });
        await stream.writeSSE({ data: JSON.stringify({ type: "done", chatId, traceId }) });
      } catch (err) {
        await stream.writeSSE({
          data: JSON.stringify({
            type: "error",
            error: err instanceof Error ? err.message : String(err),
          }),
        });
      }
    });
  });

  app.get("/api/approvals", (c) => {
    const chatId = c.req.query("chatId") || undefined;
    return c.json({ pending: approvals.listPending(chatId) });
  });

  app.post("/api/approve", async (c) => {
    const body = (await c.req.json()) as { id?: string; allowed?: boolean; reason?: string };
    if (!body.id || typeof body.allowed !== "boolean") return c.json({ ok: false, error: "id and boolean allowed are required" }, 400);
    const ok = approvals.decide(body.id, Boolean(body.allowed), body.reason);
    if (!ok) return c.json({ ok: false, error: "Approval not found or already resolved" }, 404);
    return c.json({ ok: true });
  });

  // ---- OTLP/HTTP JSON Trace Intake & Traces API ----
  app.post("/v1/traces", bodyLimit({ maxSize: MAX_UPLOAD_BYTES, onError: c => c.json({ ok: false, error: "Trace body is over 32 MiB" }, 413) }), async (c) => {
    try {
      const payload = (await c.req.json()) as Record<string, unknown>;
      const res = await ingestOtlpJson(payload, db, emissions);
      return c.json({ ok: true, ...res });
    } catch (err) {
      return c.json({ ok: false, error: String(err) }, 400);
    }
  });

  app.get("/api/traces", (c) => {
    const limit = Number(c.req.query("limit") || 100);
    return c.json({ traces: db.listTraces(limit) });
  });

  app.get("/api/traces/:id", (c) => {
    const id = c.req.param("id");
    const spans = db.getTraceSpans(id);
    if (spans.length === 0) return c.json({ ok: false, error: "Trace not found" }, 404);
    return c.json({ traceId: id, spans });
  });

  // ---- Refine Loop ----
  app.get("/api/refinements", (c) => {
    return c.json({ refinements: db.listRefinements() });
  });

  app.post("/api/refine", async (c) => {
    const body = (await c.req.json()) as {
      traceId?: string;
      workspaceDir?: string;
      kind?: "memory" | "skill";
      customNote?: string;
    };
    if (!workspaceAllowed(body.workspaceDir)) return c.json({ error: "Workspace unavailable" }, 403);
    const traceId = body.traceId || db.listTraces(1)[0]?.trace_id;
    if (!traceId) return c.json({ ok: false, error: "No traceId provided and no traces stored" }, 400);
    try {
      const refinement = proposeRefinement(db, traceId, workspaceDir, {
        kind: body.kind,
        customNote: body.customNote,
      });
      return c.json({ ok: true, refinement });
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post("/api/refinements/:id/apply", (c) => {
    try {
      const id = Number(c.req.param("id"));
      const row = db.getRefinement(id);
      if (!row || !workspaceAllowed(row.workspace_dir) || c.req.header("x-gramly-confirm") !== "apply-" + id) {
        return c.json({ error: "Review and confirm this change in the current workspace." }, 403);
      }
      const refinement = applyRefinement(db, id);
      return c.json({ ok: true, refinement });
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post("/api/refinements/:id/rollback", (c) => {
    try {
      const id = Number(c.req.param("id"));
      const row = db.getRefinement(id);
      if (!row || !workspaceAllowed(row.workspace_dir) || c.req.header("x-gramly-confirm") !== "rollback-" + id) {
        return c.json({ error: "Review and confirm this change in the current workspace." }, 403);
      }
      const refinement = rollbackRefinement(db, id);
      return c.json({ ok: true, refinement });
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post("/api/refinements/:id/reject", (c) => {
    try {
      const refinement = rejectRefinement(db, Number(c.req.param("id")));
      return c.json({ ok: true, refinement });
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post("/api/refinements/:id/compare", async (c) => {
    const body = (await c.req.json()) as { afterTraceId?: string };
    if (!body.afterTraceId) return c.json({ ok: false, error: "afterTraceId is required" }, 400);
    try {
      return c.json({ ok: true, ...compareRefinementTraces(db, Number(c.req.param("id")), body.afterTraceId) });
    } catch (err) {
      return c.json({ ok: false, error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  // ---- Static UI ----
  const publicDir = path.resolve(import.meta.dir, "..", "public");
  const docsDir = path.resolve(import.meta.dir, "..", "..", "docs");
  const mimeTypes: Record<string, string> = {
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
  };

  app.get("/*", (c) => {
    const dcRel = dcAssets[c.req.path];
    const baseDir = dcRel ? docsDir : publicDir;
    const reqPath = dcRel ? "/" + dcRel : (c.req.path === "/" ? "/index.html" : c.req.path);
    const safeFile = path.resolve(baseDir, "." + reqPath);
    if (!assets.has(c.req.path) || !safeFile.startsWith(baseDir + path.sep) ||
        !fs.lstatSync(safeFile, { throwIfNoEntry: false })?.isFile()) return c.text("Not found", 404);
    const ext = path.extname(safeFile);
    return c.body(fs.readFileSync(safeFile), 200, {
      "Content-Type": mimeTypes[ext] ?? "application/octet-stream",
    });
  });

  return {
    app,
    token,
    db,
    emissions,
    approvals,
    bashRunner,
    agent,
    dispose: () => {
      agent.disposeAll();
      if (!options?.emissions) emissions.stop();
      db.close();
    },
  };
}

if (import.meta.main) {
  const port = Number(process.env.PORT || 3000);
  const ctx = createApp({ port });

  const sidecarOk = await ctx.emissions.start();
  console.log(`Emissions estimator: ${sidecarOk ? ctx.emissions.backend : "unavailable (degraded mode)"}`);

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    fetch: ctx.app.fetch,
    idleTimeout: 120,
  });

  console.log(`Gramly private link: http://127.0.0.1:${server.port}/#token=${ctx.token}`);

  const shutdown = () => {
    ctx.dispose();
    server.stop(true);
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}
