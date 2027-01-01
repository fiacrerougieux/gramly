import { hash } from "./hash.ts";
import { withoutEffort } from "../js_fallback.ts";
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
      visit(path.join(root, proj.name, "chats"), proj.name || "gemini-cli");
    }
  }
  return found;

  function visit(dir: string, project: string, nested = false) {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    const names = new Set(entries.map((e) => e.name));
    for (const e of entries) {
      // Subagent chats sit in a folder named after the parent session.
      if (e.isDirectory()) visit(path.join(dir, e.name), project, true);
      if (!e.isFile() || !(e.name.endsWith(".jsonl") || (!nested && e.name.endsWith(".json")))) continue;
      if (names.has(e.name + "l")) continue; // an old .json chat, resumed: the .jsonl holds a copy of all of it
      const filePath = path.join(dir, e.name);
      try {
        const st = fs.statSync(filePath);
        if (st.size === 0) continue;
        found.push({ agent: "gemini-cli", filePath, project, mtimeMs: Math.trunc(st.mtimeMs), size: st.size });
      } catch {
        // skip
      }
    }
  }
}

/**
 * Chat details and messages from either format: one JSON object, or a line per change to the chat.
 * A reply is written again when its tokens arrive, so the last copy with tokens counts. Replies the user
 * rewound past stay in: their tokens were used.
 */
function readChat(filePath: string): { info: Record<string, unknown>; messages: Record<string, unknown>[] } {
  const text = fs.readFileSync(filePath, "utf-8");
  const records: unknown[] = [];
  if (!filePath.endsWith(".jsonl")) records.push(JSON.parse(text));
  else for (const line of text.split(/\r?\n/)) {
    try {
      if (line.trim()) records.push(JSON.parse(line));
    } catch {
      // skip a damaged line
    }
  }
  const info: Record<string, unknown> = {};
  const messages = new Map<unknown, Record<string, unknown>>();
  let n = 0;
  for (const raw of records) {
    if (!raw || typeof raw !== "object") continue;
    const o = raw as Record<string, unknown>;
    const change = (o.$set && typeof o.$set === "object" ? o.$set : o) as Record<string, unknown>;
    let found: unknown[];
    if ("type" in change && "id" in change) found = [change];
    else {
      for (const k of ["sessionId", "projectHash"]) if (change[k]) info[k] ??= change[k];
      found = Array.isArray(change.messages) ? change.messages : [];
    }
    for (const m of found) {
      n++;
      if (!m || typeof m !== "object") continue;
      const message = m as Record<string, unknown>;
      const id = message.id || "line-" + n;
      if (!messages.has(id) || (message.tokens && typeof message.tokens === "object")) messages.set(id, { ...message, id });
    }
  }
  return { info, messages: [...messages.values()] };
}

export function parseGeminiCliFile(file: DiscoveredFile): ParsedSession | null {
  let chat: ReturnType<typeof readChat>;
  try {
    chat = readChat(file.filePath);
  } catch {
    return null;
  }
  const { info: doc, messages: msgs } = chat;
  const name = path.basename(file.filePath).replace(/\.jsonl?$/, "");
  const sid = typeof doc.sessionId === "string" && doc.sessionId ? doc.sessionId : name;
  const project = typeof doc.projectHash === "string" && doc.projectHash
    ? doc.projectHash.slice(0, 12)
    : file.project;

  const calls: ParsedCallUsage[] = [];
  const messages: ParsedMessage[] = [];
  let started: string | null = null;
  let ended: string | null = null;
  let title = "";

  for (const m of msgs) {
    const ts = typeof m.timestamp === "string" ? m.timestamp : null;
    if (ts) {
      if (!started || ts < started) started = ts;
      if (!ended || ts > ended) ended = ts;
    }
    const content = (typeof m.content === "string" ? m.content
      : Array.isArray(m.content) ? m.content.map((p) => (typeof p?.text === "string" ? p.text : "")).join("") : "").trim();

    if (m.type === "user" && content) {
      if (!title) title = content.replace(/\s+/g, " ").slice(0, 100);
      messages.push({ ts, role: "user", text: content });
      continue;
    }

    if (m.type !== "gemini") continue;
    const tokens = m.tokens as Record<string, unknown> | undefined;
    const model = typeof m.model === "string" ? withoutEffort(m.model) : null;
    let prompt = 0;
    let out = 0;
    if (tokens && typeof tokens === "object" && model) {
      const thoughts = Math.max(0, Number(tokens.thoughts ?? 0) || 0);
      out = Math.max(0, Number(tokens.output ?? 0) || 0) + thoughts;
      prompt = Math.max(0, Number(tokens.input ?? 0) || 0) + Math.max(0, Number(tokens.tool ?? 0) || 0);
      const cached = Math.min(prompt, Math.max(0, Number(tokens.cached ?? 0) || 0));
      if (prompt > 0 || out > 0) {
        const shared = hash(["gemini-cli", sid, m.id]);
        calls.push({
          key: shared,
          request: shared,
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
    // A subagent's chat sits in a folder named after its parent session. Keep each one separate.
    id: `gemini-cli:${sid}` + (path.basename(path.dirname(file.filePath)) === "chats" ? "" : `:subagent:${name}`),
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
