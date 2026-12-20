import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

export function geminiCliRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const candidates = [
    process.env.GEMINI_CLI_HOME ? path.join(process.env.GEMINI_CLI_HOME, ".gemini", "tmp") : "",
    path.join(home, ".gemini", "tmp"),
    ...(extraRoots ?? []),
  ].filter(Boolean);
  return [...new Set(candidates)].filter((p) => fs.existsSync(p));
}

export function discoverGeminiCliFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? geminiCliRoots()) {
    let projects: fs.Dirent[];
    try {
      projects = fs.readdirSync(root, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const proj of projects) {
      if (!proj.isDirectory()) continue;
      const chatsDir = path.join(root, proj.name, "chats");
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(chatsDir, { withFileTypes: true });
      } catch {
        continue;
      }
      for (const e of entries) {
        if (!e.isFile() || !e.name.endsWith(".json")) continue;
        const filePath = path.join(chatsDir, e.name);
        try {
          const st = fs.statSync(filePath);
          if (st.size === 0) continue;
          found.push({
            agent: "gemini-cli",
            filePath,
            project: proj.name || "gemini-cli",
            mtimeMs: Math.trunc(st.mtimeMs),
            size: st.size,
          });
        } catch {
          // skip
        }
      }
    }
  }
  return found;
}

export function parseGeminiCliFile(file: DiscoveredFile): ParsedSession | null {
  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(fs.readFileSync(file.filePath, "utf-8")) as Record<string, unknown>;
  } catch {
    return null;
  }
  if (!doc || typeof doc !== "object") return null;

  const sid = typeof doc.sessionId === "string" && doc.sessionId
    ? doc.sessionId
    : path.basename(file.filePath, ".json");
  const project = typeof doc.projectHash === "string" && doc.projectHash
    ? doc.projectHash.slice(0, 12)
    : file.project;
  const msgs = Array.isArray(doc.messages) ? doc.messages : [];

  const calls: ParsedCallUsage[] = [];
  const messages: ParsedMessage[] = [];
  let started: string | null = null;
  let ended: string | null = null;
  let title = "";

  for (const raw of msgs) {
    if (!raw || typeof raw !== "object") continue;
    const m = raw as Record<string, unknown>;
    const ts = typeof m.timestamp === "string" ? m.timestamp : null;
    if (ts) {
      if (!started || ts < started) started = ts;
      if (!ended || ts > ended) ended = ts;
    }
    const content = typeof m.content === "string" ? m.content.trim() : "";

    if (m.type === "user" && content) {
      if (!title) title = content.replace(/\s+/g, " ").slice(0, 100);
      messages.push({ ts, role: "user", text: content });
      continue;
    }

    if (m.type !== "gemini") continue;
    const tokens = m.tokens as Record<string, unknown> | undefined;
    const model = typeof m.model === "string" ? m.model : null;
    let prompt = 0;
    let out = 0;
    if (tokens && typeof tokens === "object" && model) {
      const thoughts = Math.max(0, Number(tokens.thoughts ?? 0) || 0);
      out = Math.max(0, Number(tokens.output ?? 0) || 0) + thoughts;
      prompt = Math.max(0, Number(tokens.input ?? 0) || 0) + Math.max(0, Number(tokens.tool ?? 0) || 0);
      const cached = Math.min(prompt, Math.max(0, Number(tokens.cached ?? 0) || 0));
      if (prompt > 0 || out > 0) {
        calls.push({
          model,
          provider: "Google",
          createdAt: ts,
          inputTokens: prompt,
          outputTokens: out,
          cacheObserved: tokens.cached != null,
          cacheReadTokens: cached,
          cacheWriteTokens: 0,
          reasoningTokens: thoughts,
        });
      }
    }
    if (content) {
      messages.push({ ts, role: "assistant", text: content, model, inputTokens: prompt, outputTokens: out });
    }
  }

  if (calls.length === 0 && messages.length === 0) return null;
  return {
    id: `gemini-cli:${sid}`,
    agent: "gemini-cli",
    project,
    title: title || `${project} gemini-cli session`,
    started,
    ended,
    filePath: file.filePath,
    messages,
    calls,
  };
}
