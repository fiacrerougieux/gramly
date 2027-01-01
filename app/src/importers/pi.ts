import { hash } from "./hash.ts";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

export function piRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const candidates = [
    process.env.PI_AGENT_DIR ? path.join(process.env.PI_AGENT_DIR, "sessions") : "",
    path.join(home, ".pi", "agent", "sessions"),
    ...(extraRoots ?? []),
  ].filter(Boolean);
  return [...new Set(candidates)].filter((p) => fs.existsSync(p));
}

function walkJsonl(dir: string, out: string[]): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      walkJsonl(full, out);
    } else if (e.isFile() && e.name.endsWith(".jsonl")) {
      out.push(full);
    }
  }
}

export function discoverPiFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? piRoots()) {
    const files: string[] = [];
    walkJsonl(root, files);
    for (const filePath of files) {
      try {
        const st = fs.statSync(filePath);
        if (st.size === 0) continue;
        const parentName = path.basename(path.dirname(filePath));
        found.push({
          agent: "pi",
          filePath,
          project: parentName || "pi",
          mtimeMs: Math.trunc(st.mtimeMs),
          size: st.size,
        });
      } catch {
        // skip
      }
    }
  }
  return found;
}

function extractPiContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block: unknown) => {
      if (!block || typeof block !== "object") return "";
      const b = block as Record<string, unknown>;
      if (b.type === "text" && typeof b.text === "string") return b.text;
      if (b.type === "toolCall") return `[tool:${String(b.name ?? "unknown")}]`;
      return "";
    })
    .filter(Boolean)
    .join("\n")
    .trim();
}

export function parsePiFile(file: DiscoveredFile): ParsedSession | null {
  let raw: string;
  try {
    raw = fs.readFileSync(file.filePath, "utf-8");
  } catch {
    return null;
  }

  const lines = raw.split(/\r?\n/);
  const messages: ParsedMessage[] = [];
  const calls: ParsedCallUsage[] = [];
  let started: string | null = null;
  let ended: string | null = null;
  let project = file.project;
  let sessionId = `pi:${path.basename(file.filePath, ".jsonl")}`;
  let title = "";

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

    if (obj.type === "session") {
      if (typeof obj.id === "string" && obj.id) sessionId = `pi:${obj.id}`;
      if (typeof obj.cwd === "string" && obj.cwd) project = path.basename(obj.cwd) || project;
      continue;
    }

    if (obj.type === "message" && obj.message && typeof obj.message === "object") {
      const msg = obj.message as Record<string, unknown>;
      const role = typeof msg.role === "string" ? msg.role : "unknown";
      const text = extractPiContent(msg.content);
      const model = typeof msg.model === "string" ? msg.model : null;
      const provider = typeof msg.provider === "string" ? msg.provider : null;
      const usage = msg.usage as Record<string, unknown> | undefined;

      let inTok = 0;
      let outTok = 0;
      if (usage && typeof usage === "object" && model) {
        const baseIn = Number(usage.input ?? usage.inputTokens ?? 0) || 0;
        const cacheRead = Number(usage.cacheRead ?? 0) || 0;
        const cacheWrite = Number(usage.cacheWrite ?? 0) || 0;
        inTok = baseIn + cacheRead + cacheWrite;
        outTok = Number(usage.output ?? usage.outputTokens ?? 0) || 0;
        if (inTok > 0 || outTok > 0) {
          // A forked session copies its parent's entries, id and time included.
          const id = msg.id || obj.id;
          const shared = id ? hash(["pi", id, obj.timestamp ?? msg.timestamp]) : undefined;
          if (!shared || !calls.some((c) => c.key === shared)) calls.push({
            key: shared,
            request: shared,
            model,
            provider,
            createdAt: ts,
            inputTokens: inTok,
            outputTokens: outTok,
            cacheObserved: usage.cacheRead != null,
            cacheReadTokens: cacheRead,
            cacheWriteTokens: cacheWrite,
            reasoningTokens: 0,
          });
        }
      }

      if (text && (role === "user" || role === "assistant")) {
        if (!title && role === "user") title = text.replace(/\s+/g, " ").slice(0, 100);
        messages.push({ ts, role, text, model, inputTokens: inTok, outputTokens: outTok });
      }
    }
  }

  if (messages.length === 0 && calls.length === 0) return null;

  return {
    id: sessionId,
    agent: "pi",
    project,
    title: title || `${project} pi session`,
    started,
    ended,
    filePath: file.filePath,
    messages,
    calls,
  };
}
