import { atMs, timedMs } from "./speeds.ts";
import { hash } from "./hash.ts";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

export function claudeCodeRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const candidates = [
    process.env.CLAUDE_CONFIG_DIR ? path.join(process.env.CLAUDE_CONFIG_DIR, "projects") : "",
    path.join(home, ".claude", "projects"),
    path.join(home, ".config", "claude", "projects"),
    ...(extraRoots ?? []),
  ].filter(Boolean);
  return [...new Set(candidates)].filter((p) => fs.existsSync(p));
}

function decodeClaudeProjectDir(dirName: string): string {
  // Claude Code encodes /Users/foo/proj as -Users-foo-proj
  const parts = dirName.split("-").filter(Boolean);
  return parts.length > 0 ? parts[parts.length - 1] : dirName || "unknown";
}

export function discoverClaudeCodeFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? claudeCodeRoots()) {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(root, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const projDir = path.join(root, entry.name);
      const project = decodeClaudeProjectDir(entry.name);
      visit(projDir, project);
    }
  }
  return found;

  function visit(projDir: string, project: string) {
    let files: fs.Dirent[];
    try {
      files = fs.readdirSync(projDir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const f of files) {
      if (f.isDirectory()) visit(path.join(projDir, f.name), project);
      if (!f.isFile() || !f.name.endsWith(".jsonl")) continue;
      const filePath = path.join(projDir, f.name);
      try {
        const st = fs.statSync(filePath);
        if (st.size === 0) continue;
        found.push({
          agent: "claude-code",
          filePath,
          project,
          mtimeMs: Math.trunc(st.mtimeMs),
          size: st.size,
        });
      } catch {
        // ignore unreadable file
      }
    }
  }
}

function extractContentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const block of content) {
    if (!block || typeof block !== "object") continue;
    const b = block as Record<string, unknown>;
    if (b.type === "text" && typeof b.text === "string") {
      parts.push(b.text);
    } else if (b.type === "tool_use") {
      parts.push(`[tool:${String(b.name ?? "unknown")}]`);
    } else if (b.type === "tool_result") {
      const inner = typeof b.content === "string" ? b.content : "";
      if (inner) parts.push(`[tool_result] ${inner.slice(0, 400)}`);
    }
  }
  return parts.join("\n").trim();
}

export function parseClaudeCodeFile(file: DiscoveredFile): ParsedSession | null {
  let raw: string;
  try {
    raw = fs.readFileSync(file.filePath, "utf-8");
  } catch {
    return null;
  }

  const lines = raw.split(/\r?\n/);
  const messages: ParsedMessage[] = [];
  const callsByKey = new Map<string, ParsedCallUsage>();
  let started: string | null = null;
  let ended: string | null = null;
  let project = file.project;
  let sessionId = `claude-code:${path.basename(file.filePath, ".jsonl")}`;
  let title = "";
  // Claude Code logs an "api-request" line, then one assistant line per finished block.
  let requestAt: number | null = null;
  const startedAt = new Map<string, number>();

  for (const line of lines) {
    if (!line.trim()) continue;
    let obj: Record<string, unknown>;
    try {
      obj = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }

    const ts = typeof obj.timestamp === "string" ? obj.timestamp : null;
    if (ts) {
      if (!started || ts < started) started = ts;
      if (!ended || ts > ended) ended = ts;
    }
    if (typeof obj.cwd === "string" && obj.cwd) {
      project = path.basename(obj.cwd) || project;
    }
    if (typeof obj.sessionId === "string" && obj.sessionId) {
      sessionId = `claude-code:${obj.sessionId}`;
    }

    if (obj.type === "api-request") {
      requestAt = atMs(ts);
      continue;
    }

    const msg = obj.message as Record<string, unknown> | undefined;
    if (!msg || typeof msg !== "object") continue;

    const role = typeof msg.role === "string" ? msg.role : String(obj.type ?? "");
    const text = extractContentText(msg.content);
    const model = typeof msg.model === "string" ? msg.model : null;

    // Deduplicate usage by message.id + requestId (Claude Code writes one line per block)
    const usage = msg.usage as Record<string, unknown> | undefined;
    let inTok = 0;
    let outTok = 0;
    if (usage && typeof usage === "object" && model && model !== "<synthetic>" && !obj.isApiErrorMessage) {
      const baseIn = Number(usage.input_tokens ?? 0) || 0;
      const cacheRead = Number(usage.cache_read_input_tokens ?? 0) || 0;
      const cacheWrite = Number(usage.cache_creation_input_tokens ?? 0) || 0;
      const promptTotal = baseIn + cacheRead + cacheWrite;
      const out = Number(usage.output_tokens ?? 0) || 0;
      inTok = promptTotal;
      outTok = out;

      if (promptTotal > 0 || out > 0) {
        const dedupKey = msg.id || obj.requestId
          ? JSON.stringify([msg.id, obj.requestId])
          : "line:" + callsByKey.size;
        const prev = callsByKey.get(dedupKey);
        if (!prev && requestAt !== null) {
          startedAt.set(dedupKey, requestAt);
          requestAt = null;
        }
        const generationTimeMs = timedMs(startedAt.get(dedupKey), atMs(ts));
        if (prev) prev.generationTimeMs = generationTimeMs;
        if (!prev || out >= prev.outputTokens) {
          callsByKey.set(dedupKey, {
            model,
            provider: "Anthropic",
            createdAt: prev?.createdAt ?? ts,
            inputTokens: promptTotal,
            outputTokens: out,
            request: obj.requestId ? hash(obj.requestId) : msg.id ? hash(["claude-code", msg.id]) : undefined,
            cacheObserved: usage.cache_read_input_tokens != null,
            cacheReadTokens: cacheRead,
            cacheWriteTokens: cacheWrite,
            reasoningTokens: 0,
            generationTimeMs,
          });
        }
      }
    }

    if (text && (role === "user" || role === "assistant")) {
      if (!title && role === "user") {
        title = text.replace(/\s+/g, " ").slice(0, 100);
      }
      messages.push({
        ts,
        role,
        text,
        model,
        inputTokens: inTok,
        outputTokens: outTok,
      });
    }
  }

  if (messages.length === 0 && callsByKey.size === 0) return null;

  return {
    // Subagent files can carry the parent sessionId. Keep each transcript separate. Older ones sit beside it.
    id: file.filePath.includes(path.sep + "subagents" + path.sep) || path.basename(file.filePath).startsWith("agent-")
      ? sessionId + ":subagent:" + path.basename(file.filePath, ".jsonl") : sessionId,
    agent: "claude-code",
    project,
    title: title || `${project} session`,
    started,
    ended,
    filePath: file.filePath,
    messages,
    calls: [...callsByKey.values()],
  };
}
