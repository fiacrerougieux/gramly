/** Offline usage metadata. Never pass a transcript or raw attributes to persistence. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Database } from "bun:sqlite";
import spec from "../../../data/usage_sources.json";
import { hash } from "./hash.ts";
import type { DiscoveredFile, ParsedCallUsage, ParsedSession } from "./types.ts";

export type UsageAgent = keyof typeof spec.sources;
export type NativeAgent = Exclude<UsageAgent, "cursor" | "otel">;
export const native = (Object.keys(spec.sources) as UsageAgent[]).filter(
  (a): a is NativeAgent => !("flag" in spec.sources[a]),
);
export { hash };
type Row = Record<string, any>;
export type Diagnostics = { skipped: number; duplicates: number };

export function usageRoots(agent: NativeAgent) {
  const cfg = spec.sources[agent],
    home = os.homedir();
  const app = process.env.APPDATA || path.join(home, "AppData/Roaming");
  const editors = [
    process.env.XDG_CONFIG_HOME || path.join(home, ".config"),
    app,
    path.join(home, "Library/Application Support"),
  ]
    .map((d) => path.join(d, "Code/User/globalStorage"))
    .concat(path.join(home, ".vscode-server/data/User/globalStorage"));
  const dirs =
    process.env[cfg.env]
      ?.split(",")
      .map((x) => x.trim())
      .filter(Boolean) ?? cfg.roots;
  return dirs.flatMap((d) =>
    (d.includes("$editor") ? editors : [""]).map((editor) =>
      d
        .replace("$editor", editor)
        .replace("$appdata", app)
        .replace("$data", process.env.XDG_DATA_HOME || path.join(home, ".local/share"))
        .replace(/^~/, home),
    ),
  );
}

export function discoverUsage(agent: NativeAgent, roots: string[]): DiscoveredFile[] {
  const files = new Map<string, DiscoveredFile>();
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    for (const pattern of spec.sources[agent].patterns) {
      try {
        for (const item of new Bun.Glob(pattern).scanSync({ cwd: root, onlyFiles: true, followSymlinks: false })) {
          const filePath = path.resolve(root, item);
          if (
            fs.lstatSync(filePath).isSymbolicLink() ||
            path.relative(fs.realpathSync(root), fs.realpathSync(filePath)).startsWith("..")
          )
            continue;
          const { mtimeMs, size } = fs.statSync(filePath);
          files.set(filePath, { agent, filePath, mtimeMs, size, project: "" });
        }
      } catch {
        /* Inaccessible profile. Continue scanning other roots. */
      }
    }
  }
  return [...files.values()];
}

function count(value: unknown): number {
  if (typeof value === "string" && /^\d+$/.test(value)) value = Number(value);
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw Error("Invalid counter");
  return value;
}
function counters(fmt: keyof typeof spec.counters, u: Row) {
  const [i, o, r, w, h, t] = spec.counters[fmt].map((k) => (k ? u[k] : undefined));
  const read = count(r ?? 0),
    write = count(w ?? 0),
    thinking = count(h ?? 0),
    total = count(t ?? 0);
  // Some OpenTelemetry exporters leave cached tokens out of the input, as in otel.py.
  const cacheOutside = spec.exclusive_input.includes(fmt) || (fmt === "otel" && read + write > count(i));
  const prompt = count(i) + (cacheOutside ? read + write : 0);
  if (read + write > prompt) throw Error("Invalid cache");
  let output = fmt === "qwen" && o == null && total >= prompt ? total - prompt : count(o);
  if (["kilo", "qwen", "droid"].includes(fmt))
    output += total ? Math.min(thinking, Math.max(0, total - prompt - output)) : thinking;
  if (!count(prompt + output)) throw Error("Empty usage");
  return {
    inputTokens: prompt,
    outputTokens: output,
    cacheReadTokens: read,
    cacheWriteTokens: write,
    reasoningTokens: Math.min(thinking, output),
    cacheObserved: r != null,
  };
}

function iso(value: unknown) {
  if (typeof value !== "number" && typeof value !== "string") return null;
  const date = new Date(
    typeof value === "number"
      ? value > 1e11
        ? value
        : value * 1000
      : /^\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(\.\d+)?$/.test(value)
        ? value + "Z"
        : value,
  );
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
}

// Quoted fields may contain commas, doubled quotes and line breaks.
function* csv(text: string): Generator<Row> {
  let headers: string[] = [],
    row: string[] = [],
    field = "",
    quoted = false;
  for (let j = 0; j <= text.length; j++) {
    const c = text[j] ?? "\n";
    if (c === '"') {
      if (quoted && text[j + 1] === '"') {
        field += '"';
        j++;
      } else quoted = !quoted;
    } else if (!quoted && (c === "," || c === "\n")) {
      row.push(field.trim());
      field = "";
      if (c === ",") continue;
      if (!headers.length) headers = row;
      else if (row.length > 1) yield Object.fromEntries(headers.map((h, i) => [h, row[i]]));
      row = [];
    } else field += c;
  }
  if (quoted) throw Error("Unclosed CSV field");
}

function* objects(file: DiscoveredFile, diag: Diagnostics, upload?: string): Generator<Row> {
  const { agent, filePath } = file;
  if (["kilo", "hermes", "goose"].includes(agent) && filePath.endsWith(".db")) {
    const db = new Database(filePath, { readonly: true });
    try {
      db.exec("PRAGMA trusted_schema=OFF");
      if (agent === "kilo") {
        yield* db.query("SELECT id,session_id AS sessionId,data FROM message").iterate() as Iterable<Row>;
      } else {
        const allowed = [
          "id",
          "model",
          "started_at",
          "created_at",
          "input_tokens",
          "output_tokens",
          "cache_read_tokens",
          "cache_write_tokens",
          "reasoning_tokens",
          "total_tokens",
          "accumulated_input_tokens",
          "accumulated_output_tokens",
          "accumulated_total_tokens",
        ];
        const cols = (db.query("PRAGMA table_info(sessions)").all() as Row[]).map((x) => x.name);
        yield* db
          .query("SELECT " + allowed.filter((x) => cols.includes(x)).join(",") + " FROM sessions")
          .iterate() as Iterable<Row>;
      }
    } finally {
      db.close();
    }
    return;
  }
  const text = (upload ?? fs.readFileSync(filePath, "utf8")).replace(/^\uFEFF/, "");
  if (agent === "cursor") {
    yield* csv(text);
    return;
  }
  if (["cline", "roo", "kilo", "droid", "otel"].includes(agent)) {
    let doc;
    try {
      doc = JSON.parse(text);
    } catch {
      if (agent !== "otel") throw Error("Invalid document");
    }
    if (doc) {
      yield* Array.isArray(doc) ? doc : (doc.messages ?? [doc]);
      return;
    }
  }
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    try {
      yield JSON.parse(line);
    } catch {
      diag.skipped++;
    }
  }
}

export function traceUsage(attrs: Row) {
  return Object.fromEntries(
    Object.entries(spec.otel).map(([key, names]) => [key, names.map((n) => attrs[n]).find((v) => v != null)]),
  );
}
function* spans(docs: Iterable<Row>): Generator<Row> {
  for (const doc of docs) {
    if (!doc.resourceSpans) {
      yield* doc.spans ?? [doc];
      continue;
    }
    for (const resource of doc.resourceSpans)
      for (const scope of resource.scopeSpans ?? []) yield* scope.spans ?? [];
  }
}

export function parseUsage(file: DiscoveredFile, diag: Diagnostics, upload?: string): ParsedSession[] {
  const agent = file.agent as UsageAgent;
  let session = ["openclaw", "qwen"].includes(agent)
    ? path.basename(file.filePath).split(".jsonl")[0]
    : path.basename(path.dirname(file.filePath));
  if (agent === "droid") session = path.basename(file.filePath, ".json");
  let model, provider;
  const previous = new Map<string, ReturnType<typeof counters>>(),
    recorded = new Set<string>(),
    occurrences = new Map<string, number>();
  const sessions = new Map<string, ParsedSession>(),
    seen = new Set<string>();
  function save(sid: unknown, uid: unknown, c: ParsedCallUsage, copied?: unknown[]) {
    // Two shards can carry different calls from the same source session. Keep
    // their accounting distinct, then reconcile by call/request in ranked_usage.
    const fragment = agent === "cursor" || agent === "otel" ? uid : file.filePath;
    const id = agent + ":" + hash([agent, sid, fragment]);
    const key = copied ? hash([agent, ...copied]) : hash([agent, sid, uid]); // a fork's copies keep `copied`
    if (seen.has(key)) {
      diag.duplicates++;
      return;
    }
    seen.add(key);
    const s: ParsedSession = sessions.get(id) ?? {
      agent,
      id,
      title: spec.sources[agent].label + " usage",
      project: "",
      filePath: "",
      started: null,
      ended: null,
      messages: [],
      calls: [],
    };
    if (c.createdAt && (!s.started || c.createdAt < s.started)) s.started = c.createdAt;
    if (c.createdAt && (!s.ended || c.createdAt > s.ended)) s.ended = c.createdAt;
    s.calls.push({ ...c, key });
    sessions.set(id, s);
  }
  const docs = objects(file, diag, upload);
  let n = -1;
  for (const row of agent === "otel" ? spans(docs) : docs) {
    n++;
    try {
      let copied: unknown[] | undefined;
      let fmt: keyof typeof spec.counters = agent === "cline" || agent === "roo" ? "editor" : agent;
      let stamp = row.timestamp,
        sid = row.sessionId || session,
        uid = row.id || n,
        raw = row.model,
        prov = row.provider,
        request;
      let u: Row;
      const typ = row.type;
      if (agent === "copilot") {
        const data = row.data ?? {};
        if (typ === "session.start") {
          session = data.sessionId || session;
          continue;
        }
        if (["session.shutdown", "session.usage_checkpoint"].includes(typ)) {
          if (Object.keys(data.usageAccountingWatermarks ?? {}).length) continue;
          for (const [name, m] of Object.entries(data.modelMetrics ?? {}) as [string, Row][]) {
            const meter = hash([sid, name]); // counters restart with each session
            if (recorded.has(meter) || !m.usage) continue;
            const c = counters(fmt, m.usage),
              last = previous.get(meter),
              since = (k: "inputTokens" | "outputTokens" | "cacheReadTokens" | "cacheWriteTokens" | "reasoningTokens") =>
                c[k] - (last?.[k] ?? 0);
            if (since("inputTokens") < 0 || since("outputTokens") < 0) {
              diag.skipped++;
              continue;
            }
            previous.set(meter, c);
            if (since("inputTokens") + since("outputTokens"))
              save(sid, [name, [c.inputTokens, c.outputTokens]], {
                ...c,
                inputTokens: since("inputTokens"),
                outputTokens: since("outputTokens"),
                cacheReadTokens: Math.max(0, since("cacheReadTokens")),
                cacheWriteTokens: Math.max(0, since("cacheWriteTokens")),
                reasoningTokens: Math.max(0, since("reasoningTokens")),
                createdAt: iso(stamp),
                provider: null,
                model: name,
                excluded: "C",
              });
          }
          continue;
        }
        if (typ !== "session.usage_record") continue;
        u = data.usage;
        raw = u.model;
        recorded.add(hash([sid, raw]));
        if (u.accounting?.sourceSessionId && u.accounting.sequence > 0) {
          sid = u.accounting.sourceSessionId;
          uid = u.accounting.sequence;
        }
        request = u.serviceRequestId;
      } else if (agent === "openclaw") {
        if (typ === "session") {
          session = row.id || session;
          continue;
        }
        if (typ === "model_change" || row.customType === "model-snapshot") {
          const meta = row.data ?? row;
          model = meta.modelId;
          provider = meta.provider;
          continue;
        }
        const msg = row.message;
        if (msg?.role !== "assistant" || !msg.usage) continue;
        raw = msg.model || msg.modelId || model;
        prov = msg.provider || provider;
        stamp = stamp || msg.timestamp;
        u = msg.usage;
      } else if (agent === "qwen") {
        if (typ !== "assistant" || !row.usageMetadata) continue;
        u = row.usageMetadata;
        if (row.uuid) copied = [row.uuid, stamp]; // /branch copies the record and changes only its session
      } else if (agent === "kimi") {
        sid = path.dirname(file.filePath);
        if (typ === "usage.record" && row.usageScope === "turn") {
          fmt = "kimi-code";
          stamp = row.time;
          u = row.usage;
        } else if (row.message?.type === "StatusUpdate" && row.message.payload?.token_usage) {
          u = row.message.payload.token_usage;
          uid = row.message.payload.message_id || uid;
        } else continue;
      } else if (agent === "droid") {
        stamp = row.providerLockTimestamp;
        u = row.tokenUsage;
      } else if (agent === "hermes" || agent === "goose") {
        sid = uid = row.id;
        stamp = row.started_at || row.created_at;
        u = row;
        if (agent === "goose" && row.accumulated_input_tokens != null && row.accumulated_output_tokens != null) {
          u = {
            input_tokens: row.accumulated_input_tokens,
            output_tokens: row.accumulated_output_tokens,
            total_tokens: row.accumulated_total_tokens,
          };
        }
      } else if (agent === "kilo" && file.filePath.endsWith(".db")) {
        const msg = JSON.parse(row.data);
        if (msg.role !== "assistant" || !msg.tokens) continue;
        raw = msg.modelID;
        prov = msg.providerID;
        stamp = msg.time?.created;
        u = { ...msg.tokens, ...msg.tokens.cache };
        // A fork copies the reply under a new id.
        if (msg.time?.completed) copied = [stamp, msg.time.completed, raw, msg.tokens];
      } else if (["cline", "roo", "kilo"].includes(agent)) {
        const info = row.modelInfo ?? {};
        stamp = row.ts || stamp;
        if (row.say === "api_req_started" && !row.partial) {
          fmt = "editor";
          u = JSON.parse(row.text);
          if (agent !== "cline") {
            // Roo's tokensIn includes cached tokens. Older logs left them out, which shows when the cache is larger.
            const cache = count(u.cacheReads || 0) + count(u.cacheWrites || 0);
            if (count(u.tokensIn) >= cache) u.tokensIn = count(u.tokensIn) - cache;
          }
          raw = info.modelId || u.modelId || raw;
          prov = info.providerId;
        } else if (row.role === "assistant" && row.metrics) {
          fmt = "cline-cli";
          u = row.metrics;
          raw = info.id;
          prov = info.provider;
        } else continue;
      } else if (agent === "cursor") {
        raw = row.Model;
        stamp = row.Date;
        const base = count(row["Input (w/o Cache Write)"]),
          combined = count(row["Input (w/ Cache Write)"]);
        const write = count(row["Total Tokens"]) - base - count(row["Cache Read"]) - count(row["Output Tokens"]);
        if (combined !== write && combined !== base + write) throw Error("Inconsistent CSV");
        u = { ...row, input: base, write };
        sid = stamp;
        const fp = hash([stamp, raw, base, write, row["Cache Read"], row["Output Tokens"], row.User]);
        occurrences.set(fp, (occurrences.get(fp) ?? 0) + 1);
        uid = [fp, occurrences.get(fp)];
      } else if (agent === "otel") {
        const attrs = Array.isArray(row.attributes)
          ? Object.fromEntries(row.attributes.map((i: Row) => [i.key, Object.values(i.value)[0]]))
          : (row.attributes ?? {});
        const kind = String(attrs["openinference.span.kind"] || row.span_kind || "").toLowerCase();
        if (
          (kind && kind !== "llm") ||
          ["invoke_agent", "execute_tool", "create_agent"].includes(attrs["gen_ai.operation.name"])
        )
          continue;
        u = traceUsage(attrs);
        if (u.input == null && u.output == null) continue;
        sid = row.traceId || row.context?.trace_id;
        uid = row.spanId || row.context?.span_id;
        if (!sid || !uid) throw Error("Missing trace identity");
        raw = u.model;
        prov = u.provider;
        request = u.request;
        stamp = row.startTimeUnixNano ? Number(row.startTimeUnixNano) / 1e6 : row.start_time;
      } else continue;
      const c = counters(fmt, u);
      if (spec.local_providers.includes(String(prov).toLowerCase())) {
        diag.skipped++;
        continue;
      }
      const excluded = spec.aggregate.includes(fmt)
        ? "C"
        : typeof raw !== "string" || !raw.trim() || ["auto", "unknown"].includes(raw.toLowerCase())
          ? "D"
          : undefined;
      save(sid, uid, {
        ...c,
        model: excluded ? "" : raw,
        provider: typeof prov === "string" ? prov : null,
        createdAt: iso(stamp),
        excluded,
        request: request ? hash(request) : undefined,
      }, copied);
    } catch {
      diag.skipped++;
    }
  }
  return [...sessions.values()];
}
