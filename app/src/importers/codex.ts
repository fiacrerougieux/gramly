import { atMs, timedMs } from "./speeds.ts";
import { hash } from "./hash.ts";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { DiscoveredFile, ParsedCallUsage, ParsedMessage, ParsedSession } from "./types.ts";

const FIELDS = ["input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens"];

const COPY_MS = 2000; // Codex writes the copied lines together with the fork's first line

export function codexRoots(extraRoots?: string[]): string[] {
  const home = os.homedir();
  const candidates = [
    process.env.CODEX_HOME ? path.join(process.env.CODEX_HOME, "sessions") : "",
    path.join(home, ".codex", "sessions"),
    process.env.CODEX_HOME ? path.join(process.env.CODEX_HOME, "archived_sessions") : "",
    path.join(home, ".codex", "archived_sessions"),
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

export function discoverCodexFiles(roots?: string[]): DiscoveredFile[] {
  const found: DiscoveredFile[] = [];
  for (const root of roots ?? codexRoots()) {
    const files: string[] = [];
    walkJsonl(root, files);
    for (const filePath of files) {
      try {
        const st = fs.statSync(filePath);
        if (st.size === 0) continue;
        found.push({
          agent: "codex",
          filePath,
          project: "codex",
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

export function parseCodexFile(file: DiscoveredFile): ParsedSession | null {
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
  let sessionId = `codex:${path.basename(file.filePath, ".jsonl")}`;
  let title = "";
  let currentModel = "unknown";
  const records = new Map<string, ParsedCallUsage>();
  let provider = "OpenAI";
  let family = ""; // the session this one was forked from, or itself
  let copiedUntil = -Infinity; // a fork's file opens with lines copied from its parent
  let lastTotalTokens = -1;
  // Codex logs no request start, so time a reply from the message, tool result or reply before it.
  let trigger: number | null = null;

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

    const type = String(obj.type ?? "");
    const payload = (obj.payload && typeof obj.payload === "object" ? obj.payload : obj) as Record<string, unknown>;

    // Copied lines are stamped when they are copied, so the gaps between them time nothing.
    if ((atMs(ts) ?? Infinity) <= copiedUntil) trigger = null;
    if (type === "response_item" && (String(payload.type ?? "").endsWith("_output") ||
        (payload.type === "message" && payload.role === "user"))) trigger = atMs(ts);

    if (type === "session_meta") {
      const own = typeof payload.id === "string" && payload.id ? payload.id : sessionId;
      if (!family) {
        // Later session_meta lines are copied from the session this one was forked from.
        if (typeof payload.model_provider === "string") provider = payload.model_provider;
        if (own !== sessionId) sessionId = `codex:${own}`;
        if (typeof payload.cwd === "string" && payload.cwd) project = path.basename(payload.cwd) || project;
        if (typeof payload.model === "string" && payload.model) currentModel = payload.model;
        const at = atMs(ts);
        if (payload.forked_from_id && at !== null) copiedUntil = at + COPY_MS;
      }
      family = String(payload.forked_from_id || own);
      continue;
    }

    if (type === "turn_context" && typeof payload.model === "string" && payload.model) {
      currentModel = payload.model;
      continue;
    }

    // Response item messages
    if (type === "response_item" && payload.type === "message") {
      const role = typeof payload.role === "string" ? payload.role : "assistant";
      const content = Array.isArray(payload.content) ? payload.content : [];
      const text = content
        .map((c: unknown) => {
          if (!c || typeof c !== "object") return "";
          const block = c as Record<string, unknown>;
          return typeof block.text === "string" ? block.text : "";
        })
        .filter(Boolean)
        .join("\n")
        .trim();
      if (text) {
        if (!title && role === "user") title = text.replace(/\s+/g, " ").slice(0, 100);
        messages.push({ ts, role, text, model: role === "assistant" ? currentModel : null });
      }
      continue;
    }

    if (type === "token_usage_record" && payload.usage && typeof payload.usage === "object") {
      const usage = payload.usage as Record<string, unknown>;
      const generationTimeMs = timedMs(trigger, atMs(ts));
      trigger = atMs(ts);
      const key = String(payload.response_id || "line:" + (obj.ordinal ?? records.size));
      const inputTokens = Math.max(0, Number(usage.input_tokens) || 0);
      const outputTokens = Math.max(0, Number(usage.output_tokens) || 0);
      if (inputTokens || outputTokens) records.set(key, {
        model: String(payload.model || currentModel), provider, createdAt: ts, inputTokens, outputTokens,
        request:payload.response_id?hash(payload.response_id):undefined,
        cacheObserved: usage.cached_input_tokens != null,
        cacheReadTokens: Math.min(inputTokens, Math.max(0, Number(usage.cached_input_tokens) || 0)),
        cacheWriteTokens: Math.min(inputTokens, Math.max(0, Number(usage.cache_write_input_tokens)||0)),
        reasoningTokens: Math.min(outputTokens, Math.max(0, Number(usage.reasoning_output_tokens) || 0)),
        generationTimeMs,
      });
      continue;
    }

    // Event messages: user_message, agent_message, token_count
    if (type === "event_msg") {
      const evType = String(payload.type ?? "");
      if (evType === "user_message" && typeof payload.message === "string" && payload.message.trim()) {
        const text = payload.message.trim();
        if (!title) title = text.replace(/\s+/g, " ").slice(0, 100);
        messages.push({ ts, role: "user", text });
      } else if (evType === "agent_message" && typeof payload.message === "string" && payload.message.trim()) {
        messages.push({ ts, role: "assistant", text: payload.message.trim(), model: currentModel });
      } else if (evType === "token_count") {
        const info = payload.info as Record<string, unknown> | undefined;
        const total = info?.total_token_usage as Record<string, unknown> | undefined;
        const last = info?.last_token_usage as Record<string, unknown> | undefined;
        const runningTotal = Number(total?.total_tokens ?? -1);
        // Codex copies running totals into a subagent's file without the parent's usage records, so these
        // calls could not be matched with the parent's. They are counted in the parent's file.
        const at = atMs(ts);
        if (at !== null && at <= copiedUntil) continue;
        // Once usage records start, they already hold these calls.
        if (last && !records.size && (runningTotal < 0 || runningTotal !== lastTotalTokens)) {
          if (runningTotal >= 0) lastTotalTokens = runningTotal;
          const inTok = Number(last.input_tokens ?? 0) || 0;
          const cached = Number(last.cached_input_tokens ?? 0) || 0;
          const outTok = Number(last.output_tokens ?? 0) || 0;
          const reasoning = Number(last.reasoning_output_tokens ?? 0) || 0;
          if (inTok > 0 || outTok > 0) {
            // A fork copies its parent's lines, so name the call by the running total both files show.
            const shared = total ? hash(["codex", family, currentModel, ...FIELDS.map((f) => [total[f], last[f]])]) : undefined;
            if (shared && calls.some((c) => c.key === shared)) continue;
            calls.push({
              key: shared,
              request: shared,
              model: currentModel,
              provider,
              createdAt: ts,
              inputTokens: inTok,
              outputTokens: outTok,
              cacheObserved: last.cached_input_tokens != null,
              cacheReadTokens: cached,
              cacheWriteTokens: Math.min(inTok,Math.max(0,Number(last.cache_write_input_tokens)||0)),
              reasoningTokens: reasoning,
            });
          }
        }
      }
    }
  }

  // A session begun by an older Codex has running totals first and usage records later. The last total can
  // belong to the first record.
  const [first] = records.values(), lastCount = calls.at(-1);
  if (first && lastCount && first.inputTokens === lastCount.inputTokens && first.outputTokens === lastCount.outputTokens)
    calls.pop();

  if (!records.size && messages.length === 0 && calls.length === 0) return null;

  return {
    id: sessionId,
    agent: "codex",
    project,
    title: title || `${project} codex session`,
    started,
    ended,
    filePath: file.filePath,
    messages,
    calls: [...calls, ...records.values()],
  };
}
