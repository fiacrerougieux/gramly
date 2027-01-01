import { atMs, timedMs } from "./speeds.ts";
import { hash } from "./hash.ts";
import { Database } from "bun:sqlite";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import spec from "../../../data/usage_sources.json";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

const LOCAL_PROVIDERS = new Set(spec.local_providers);
const PROVIDER_MAP: Record<string, string | null> = {
  anthropic: "Anthropic",
  openai: "OpenAI",
  google: "Google",
  vertex: "Google",
  "google-vertex": "Google",
  azure: "Azure",
  bedrock: "Amazon Bedrock",
  "amazon-bedrock": "Amazon Bedrock",
  "aws-bedrock": "Amazon Bedrock",
  openrouter: null,
  deepseek: "DeepSeek",
  mistral: "Mistral",
  xai: "xAI",
  groq: "Groq",
  fireworks: "Fireworks",
  together: "Together",
  deepinfra: "DeepInfra",
};

export function opencodeRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const xdg = process.env.XDG_DATA_HOME;
  const candidates = [
    process.env.OPENCODE_DATA_DIR || "",
    xdg ? path.join(xdg, "opencode") : "",
    path.join(home, ".local", "share", "opencode"),
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "opencode") : "",
    process.env.APPDATA ? path.join(process.env.APPDATA, "opencode") : "",
    ...(extraRoots ?? []),
  ].filter(Boolean);
  return [...new Set(candidates)].filter((p) => fs.existsSync(p));
}

function walkJson(dir: string, out: string[]): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      walkJson(full, out);
    } else if (e.isFile() && e.name.endsWith(".json")) {
      out.push(full);
    }
  }
}

export function discoverOpenCodeFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? opencodeRoots()) {
    const dbPath = path.join(root, "opencode.db");
    try {
      if (fs.existsSync(dbPath)) {
        const st = fs.statSync(dbPath);
        if (st.isFile() && st.size > 0) {
          found.push({
            agent: "opencode",
            filePath: dbPath,
            project: "opencode",
            mtimeMs: Math.trunc(st.mtimeMs),
            size: st.size,
          });
        }
      }
    } catch {
      // skip
    }

    const msgDir = path.join(root, "storage", "message");
    if (fs.existsSync(msgDir)) {
      const files: string[] = [];
      walkJson(msgDir, files);
      for (const filePath of files) {
        try {
          const st = fs.statSync(filePath);
          if (st.size === 0) continue;
          found.push({
            agent: "opencode",
            filePath,
            project: path.basename(path.dirname(filePath)) || "opencode",
            mtimeMs: Math.trunc(st.mtimeMs),
            size: st.size,
          });
        } catch {
          // skip
        }
      }
    }

    try {
      for (const e of fs.readdirSync(root, { withFileTypes: true })) {
        if (!e.isFile() || !e.name.endsWith(".json")) continue;
        if (e.name === "auth.json" || e.name === "config.json" || e.name === "opencode.json") continue;
        const filePath = path.join(root, e.name);
        const st = fs.statSync(filePath);
        if (st.size === 0) continue;
        found.push({
          agent: "opencode",
          filePath,
          project: path.basename(root) || "opencode",
          mtimeMs: Math.trunc(st.mtimeMs),
          size: st.size,
        });
      }
    } catch {
      // skip
    }
  }
  return found;
}

function toIso(ts: unknown): string | null {
  if (ts === null || ts === undefined || ts === "") return null;
  if (typeof ts === "number" && Number.isFinite(ts)) {
    const ms = ts > 1e11 ? ts : ts * 1000;
    const d = new Date(ms);
    return Number.isNaN(d.getTime()) ? null : d.toISOString();
  }
  if (typeof ts === "string") {
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? null : d.toISOString();
  }
  return null;
}

function normalizeProvider(raw: unknown): { provider: string | null; isLocal: boolean } {
  if (typeof raw !== "string" || !raw.trim()) return { provider: null, isLocal: false };
  const low = raw.trim().toLowerCase();
  if (LOCAL_PROVIDERS.has(low)) return { provider: null, isLocal: true };
  if (Object.prototype.hasOwnProperty.call(PROVIDER_MAP, low)) {
    return { provider: PROVIDER_MAP[low], isLocal: false };
  }
  return { provider: raw.trim(), isLocal: false };
}

function extractCallFromData(data: Record<string, unknown>, fallbackTs: unknown): ParsedCallUsage | null {
  if (data.role !== "assistant") return null;
  const tokens = data.tokens as Record<string, unknown> | undefined;
  const model = typeof data.modelID === "string"
    ? data.modelID
    : typeof data.model === "string"
      ? data.model
      : null;
  if (!tokens || typeof tokens !== "object" || !model) return null;

  const { provider, isLocal } = normalizeProvider(data.providerID ?? data.provider);
  if (isLocal) return null;

  const cache = (tokens.cache && typeof tokens.cache === "object"
    ? tokens.cache
    : {}) as Record<string, unknown>;
  const baseIn = Math.max(0, Number(tokens.input ?? 0) || 0);
  const cacheRead = Math.max(0, Number(cache.read ?? 0) || 0);
  const cacheWrite = Math.max(0, Number(cache.write ?? 0) || 0);
  const prompt = baseIn + cacheRead + cacheWrite;
  const outRaw = Math.max(0, Number(tokens.output ?? 0) || 0);
  const reasoning = Math.max(0, Number(tokens.reasoning ?? 0) || 0);
  const totalLogged = Math.max(0, Number(tokens.total ?? 0) || 0);
  const out = totalLogged > 0 && reasoning > 0 && totalLogged === prompt + outRaw ? outRaw : outRaw + reasoning;
  if (prompt === 0 && out === 0) return null;

  const timeObj = (data.time && typeof data.time === "object"
    ? data.time
    : {}) as Record<string, unknown>;
  const createdAt = toIso(timeObj.created ?? data.time_created ?? data.createdAt ?? fallbackTs);

  const completedAt = toIso(timeObj.completed ?? data.time_completed ?? null);

  // A fork copies every message under new ids but keeps its times and tokens, so name the call by those.
  const shared = createdAt && completedAt
    ? hash(["opencode", createdAt, completedAt, model, prompt, cacheRead, cacheWrite, out]) : undefined;

  return {
    key: shared,
    request: shared,
    model,
    provider,
    createdAt,
    inputTokens: prompt,
    outputTokens: out,
    cacheObserved: cache.read != null,
    cacheReadTokens: Math.min(cacheRead, prompt),
    cacheWriteTokens: Math.min(cacheWrite, Math.max(0, prompt - cacheRead)),
    reasoningTokens: Math.min(reasoning, out),
    generationTimeMs: timedMs(atMs(createdAt), atMs(completedAt)),
  };
}

function parseOpenCodeDb(file: DiscoveredFile): ParsedSession[] {
  let db: Database;
  try {
    db = new Database(file.filePath, { readonly: true });
  } catch {
    return [];
  }

  try {
    const tables = new Set(
      (db.query("SELECT name FROM sqlite_master WHERE type='table'").all() as Array<{ name: string }>).map(
        (r) => r.name,
      ),
    );
    const sessionMeta = new Map<string, { project: string; title: string; started: string | null }>();
    for (const stab of ["session", "session_v2"]) {
      if (!tables.has(stab)) continue;
      const cols = new Set(
        (db.query(`PRAGMA table_info(${stab})`).all() as Array<{ name: string }>).map((c) => c.name),
      );
      if (!cols.has("id")) continue;
      const dirCol = cols.has("directory") ? "directory" : cols.has("project_id") ? "project_id" : "NULL";
      const titleCol = cols.has("title") ? "title" : "NULL";
      const timeCol = cols.has("time_created") ? "time_created" : "NULL";
      const rows = db.query(`SELECT id, ${dirCol} AS proj, ${titleCol} AS title, ${timeCol} AS tc FROM ${stab}`).all() as Array<{
        id: string;
        proj: string | null;
        title: string | null;
        tc: unknown;
      }>;
      for (const r of rows) {
        if (!r.id) continue;
        const proj = r.proj ? path.basename(r.proj) || r.proj : "opencode";
        sessionMeta.set(r.id, {
          project: proj,
          title: (r.title || "").trim(),
          started: toIso(r.tc),
        });
      }
    }

    const bySession = new Map<string, { calls: ParsedCallUsage[]; messages: ParsedMessage[]; started: string | null; ended: string | null; project: string; title: string }>();

    for (const mtab of ["message", "session_message"]) {
      if (!tables.has(mtab)) continue;
      const cols = new Set(
        (db.query(`PRAGMA table_info(${mtab})`).all() as Array<{ name: string }>).map((c) => c.name),
      );
      if (!cols.has("id") || !cols.has("session_id") || !cols.has("data")) continue;
      const tcCol = cols.has("time_created") ? "time_created" : "NULL";
      const rows = db.query(`SELECT id, session_id, data, ${tcCol} AS tc FROM ${mtab} ORDER BY rowid ASC`).all() as Array<{
        id: string;
        session_id: string;
        data: string;
        tc: unknown;
      }>;

      for (const row of rows) {
        let data: Record<string, unknown>;
        try {
          data = JSON.parse(row.data) as Record<string, unknown>;
        } catch {
          continue;
        }
        if (!data || typeof data !== "object") continue;
        const sid = row.session_id || "default";
        const meta = sessionMeta.get(sid);
        let bucket = bySession.get(sid);
        if (!bucket) {
          const pathObj = (data.path && typeof data.path === "object" ? data.path : {}) as Record<string, unknown>;
          const fallbackProj = typeof pathObj.cwd === "string"
            ? path.basename(pathObj.cwd) || pathObj.cwd
            : "opencode";
          bucket = {
            calls: [],
            messages: [],
            started: meta?.started ?? null,
            ended: meta?.started ?? null,
            project: meta?.project || fallbackProj,
            title: meta?.title || "",
          };
          bySession.set(sid, bucket);
        }

        const timeObj = (data.time && typeof data.time === "object" ? data.time : {}) as Record<string, unknown>;
        const ts = toIso(timeObj.created ?? data.time_created ?? row.tc);
        if (ts) {
          if (!bucket.started || ts < bucket.started) bucket.started = ts;
          if (!bucket.ended || ts > bucket.ended) bucket.ended = ts;
        }

        const call = extractCallFromData(data, row.tc);
        if (call) {
          bucket.calls.push(call);
          bucket.messages.push({
            ts: call.createdAt ?? ts,
            role: "assistant",
            text: typeof data.summary === "string" ? data.summary : "",
            model: call.model,
            inputTokens: call.inputTokens,
            outputTokens: call.outputTokens,
          });
        } else if (data.role === "user") {
          const summary = data.summary as Record<string, unknown> | string | undefined;
          const text = typeof summary === "string"
            ? summary
            : typeof summary?.title === "string"
              ? summary.title
              : "";
          if (text) {
            if (!bucket.title) bucket.title = text.replace(/\s+/g, " ").slice(0, 100);
            bucket.messages.push({ ts, role: "user", text });
          }
        }
      }
    }

    const sessions: ParsedSession[] = [];
    for (const [sid, b] of bySession) {
      if (b.calls.length === 0 && b.messages.length === 0) continue;
      sessions.push({
        id: `opencode:${sid}`,
        agent: "opencode",
        project: b.project,
        title: b.title || `${b.project} opencode session`,
        started: b.started,
        ended: b.ended,
        filePath: file.filePath,
        messages: b.messages.filter((m) => m.text),
        calls: b.calls,
      });
    }
    return sessions;
  } finally {
    db.close();
  }
}

export function parseOpenCodeFile(file: DiscoveredFile): ParsedSession[] {
  if (file.filePath.toLowerCase().endsWith(".db")) {
    return parseOpenCodeDb(file);
  }

  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(fs.readFileSync(file.filePath, "utf-8")) as Record<string, unknown>;
  } catch {
    return [];
  }
  if (!doc || typeof doc !== "object") return [];

  if (Array.isArray(doc.messages)) {
    const info = (doc.info && typeof doc.info === "object" ? doc.info : {}) as Record<string, unknown>;
    const sid = typeof info.id === "string" && info.id ? info.id : path.basename(file.filePath, ".json");
    const dir = typeof info.directory === "string" && info.directory ? path.basename(info.directory) || info.directory : file.project;
    let title = typeof info.title === "string" ? info.title.trim() : "";
    let started: string | null = null;
    let ended: string | null = null;
    const calls: ParsedCallUsage[] = [];
    const messages: ParsedMessage[] = [];

    for (const entry of doc.messages) {
      if (!entry || typeof entry !== "object") continue;
      const e = entry as Record<string, unknown>;
      const data = (e.info && typeof e.info === "object" ? e.info : e) as Record<string, unknown>;
      const parts = Array.isArray(e.parts) ? e.parts : [];
      const text = parts
        .map((p: unknown) => (p && typeof p === "object" && (p as Record<string, unknown>).type === "text"
          ? String((p as Record<string, unknown>).text ?? "")
          : ""))
        .filter(Boolean)
        .join("\n")
        .trim();
      const timeObj = (data.time && typeof data.time === "object" ? data.time : {}) as Record<string, unknown>;
      const ts = toIso(timeObj.created ?? data.createdAt);
      if (ts) {
        if (!started || ts < started) started = ts;
        if (!ended || ts > ended) ended = ts;
      }
      const call = extractCallFromData(data, null);
      if (call) calls.push(call);
      if (text && (data.role === "user" || data.role === "assistant")) {
        if (!title && data.role === "user") title = text.replace(/\s+/g, " ").slice(0, 100);
        messages.push({
          ts,
          role: String(data.role),
          text,
          model: call?.model ?? null,
          inputTokens: call?.inputTokens ?? 0,
          outputTokens: call?.outputTokens ?? 0,
        });
      }
    }
    if (calls.length === 0 && messages.length === 0) return [];
    return [{
      id: `opencode:${sid}`,
      agent: "opencode",
      project: dir || "opencode",
      title: title || `${dir || "opencode"} opencode session`,
      started,
      ended,
      filePath: file.filePath,
      messages,
      calls,
    }];
  }

  const call = extractCallFromData(doc, null);
  if (!call) return [];
  const sid = typeof doc.sessionID === "string" && doc.sessionID ? doc.sessionID : path.basename(path.dirname(file.filePath));
  const pathObj = (doc.path && typeof doc.path === "object" ? doc.path : {}) as Record<string, unknown>;
  const project = typeof pathObj.cwd === "string" && pathObj.cwd ? path.basename(pathObj.cwd) || pathObj.cwd : file.project;
  return [{
    id: `opencode:${sid}:${path.basename(file.filePath, ".json")}`,
    agent: "opencode",
    project,
    title: `${project} opencode session`,
    started: call.createdAt,
    ended: call.createdAt,
    filePath: file.filePath,
    messages: [],
    calls: [call],
  }];
}
