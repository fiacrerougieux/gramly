import { withoutEffort } from "../js_fallback.ts";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

export function antigravityRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const candidates = [
    path.join(home, ".gemini", "antigravity-cli", "brain"),
    ...(extraRoots ?? []),
  ].filter(Boolean);
  return [...new Set(candidates)].filter((p) => fs.existsSync(p));
}

export function discoverAntigravityFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? antigravityRoots()) {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(root, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const e of entries) {
      if (!e.isDirectory()) continue;
      const filePath = path.join(root, e.name, ".system_generated", "logs", "transcript_full.jsonl");
      try {
        const st = fs.statSync(filePath);
        if (!st.isFile() || st.size === 0) continue;
        found.push({
          agent: "antigravity",
          filePath,
          project: e.name.slice(0, 12) || "antigravity",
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

export function parseAntigravityFile(file: DiscoveredFile): ParsedSession | null {
  let raw: string;
  try {
    raw = fs.readFileSync(file.filePath, "utf-8");
  } catch {
    return null;
  }

  const conv = path.basename(path.resolve(file.filePath, "..", "..", "..")) || file.project;
  const calls: ParsedCallUsage[] = [];
  const messages: ParsedMessage[] = [];
  let started: string | null = null;
  let ended: string | null = null;
  let title = "";

  for (const line of raw.split(/\r?\n/)) {
    if (!line.trim()) continue;
    let obj: Record<string, unknown>;
    try {
      obj = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    const ts = typeof obj.created_at === "string" ? obj.created_at : null;
    if (ts) {
      if (!started || ts < started) started = ts;
      if (!ended || ts > ended) ended = ts;
    }
    if (obj.type === "USER_INPUT" && typeof obj.text === "string" && obj.text.trim()) {
      const text = obj.text.trim();
      if (!title) title = text.replace(/\s+/g, " ").slice(0, 100);
      messages.push({ ts, role: "user", text });
      continue;
    }
    if (obj.type !== "PLANNER_RESPONSE") continue;
    if (obj.output_tokens === null || obj.output_tokens === undefined || typeof obj.model !== "string" || !obj.model) {
      continue;
    }
    const cacheRead = Math.max(0, Number(obj.cache_read_tokens ?? 0) || 0);
    const prompt = Math.max(0, Number(obj.input_tokens ?? 0) || 0) + cacheRead;
    const out = Math.max(0, Number(obj.output_tokens ?? 0) || 0);
    if (prompt > 0 || out > 0) {
      calls.push({
        model: withoutEffort(obj.model),
        provider: "Google",
        createdAt: ts,
        inputTokens: prompt,
        outputTokens: out,
        cacheObserved: obj.cache_read_tokens != null,
        cacheReadTokens: cacheRead,
        cacheWriteTokens: 0,
        reasoningTokens: 0,
      });
    }
    if (typeof obj.text === "string" && obj.text.trim()) {
      messages.push({
        ts,
        role: "assistant",
        text: obj.text.trim(),
        model: obj.model,
        inputTokens: prompt,
        outputTokens: out,
      });
    }
  }

  if (calls.length === 0 && messages.length === 0) return null;
  return {
    id: `antigravity:${conv}`,
    agent: "antigravity",
    project: conv.slice(0, 12),
    title: title || `${conv.slice(0, 12)} antigravity session`,
    started,
    ended,
    filePath: file.filePath,
    messages,
    calls,
  };
}
