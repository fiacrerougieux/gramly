import fs from "node:fs";
import path from "node:path";
import type { AppDatabase, RefinementRow, SpanRow } from "./db.ts";
import { refinementPath } from "./security/jail.ts";

export interface TraceMetrics {
  traceId: string;
  spanCount: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  costUsd: number;
  co2eLow: number;
  co2eMid: number;
  co2eHigh: number;
  durationMs: number;
  errorCount: number;
  blockedCount: number;
}

export function summarizeTraceMetrics(traceId: string, spans: SpanRow[]): TraceMetrics {
  let inputTokens = 0;
  let outputTokens = 0;
  let costUsd = 0;
  let co2eLow = 0;
  let co2eMid = 0;
  let co2eHigh = 0;
  let errorCount = 0;
  let blockedCount = 0;
  let minStart = Infinity;
  let maxEnd = 0;

  for (const s of spans) {
    inputTokens += s.input_tokens;
    outputTokens += s.output_tokens;
    costUsd += s.cost_usd;
    co2eLow += s.co2e_g_low;
    co2eMid += s.co2e_g_mid;
    co2eHigh += s.co2e_g_high;
    if (s.status === "error") errorCount += 1;
    if (s.status === "blocked" || s.kind === "security") blockedCount += 1;
    if (s.start_ns < minStart) minStart = s.start_ns;
    if (s.end_ns > maxEnd) maxEnd = s.end_ns;
  }

  return {
    traceId,
    spanCount: spans.length,
    inputTokens,
    outputTokens,
    totalTokens: inputTokens + outputTokens,
    costUsd,
    co2eLow,
    co2eMid,
    co2eHigh,
    durationMs: Number.isFinite(minStart) ? Math.max(0, (maxEnd - minStart) / 1_000_000) : 0,
    errorCount,
    blockedCount,
  };
}

/**
 * Inspects a trace's spans and proposes one concrete, evidence-backed memory
 * note (in `.pi/AGENTS.md`) to prevent a wasted step, error, or security block.
 */
export function proposeRefinement(
  db: AppDatabase,
  traceId: string,
  workspaceDir: string,
  options?: { kind?: "memory" | "skill"; customNote?: string },
): RefinementRow {
  const spans = db.getTraceSpans(traceId);
  if (spans.length === 0) {
    throw new Error(`Trace not found: ${traceId}`);
  }

  const metrics = summarizeTraceMetrics(traceId, spans);
  const kind = options?.kind ?? "memory";

  // Find the most actionable span in the trace
  const blockedSpan = spans.find((s) => s.status === "blocked" || s.kind === "security");
  const errorSpan = spans.find((s) => s.status === "error");
  const toolCounts = new Map<string, SpanRow[]>();
  for (const s of spans) {
    if (s.kind === "tool") {
      const list = toolCounts.get(s.name) ?? [];
      list.push(s);
      toolCounts.set(s.name, list);
    }
  }
  const repeatedTool = [...toolCounts.entries()].sort((a, b) => b[1].length - a[1].length)[0];
  const heaviestLlm = spans
    .filter((s) => s.kind === "llm")
    .sort((a, b) => b.input_tokens + b.output_tokens - (a.input_tokens + a.output_tokens))[0];

  let summary: string;
  let rationale: string;
  let noteLine: string;
  const label = (s: string) => /^[a-z0-9:_-]{1,64}$/i.test(s) ? s : "unknown";

  if (options?.customNote?.trim()) {
    summary = "Custom harness memory note";
    rationale = `User-authored note grounded in trace ${label(traceId.slice(0, 12))}.`;
    noteLine = options.customNote.trim();
  } else if (blockedSpan) {
    summary = `Avoid blocked action (${label(blockedSpan.name)})`;
    rationale = `Span ${label(blockedSpan.span_id)} (${label(blockedSpan.name)}) was blocked: ${blockedSpan.output ?? "policy violation"}.`;
    noteLine = `Do not attempt ${label(blockedSpan.name)} outside the workspace or against denied paths/hosts (observed in span ${label(blockedSpan.span_id)}).`;
  } else if (errorSpan) {
    summary = `Prevent tool/model error in ${label(errorSpan.name)}`;
    rationale = `Span ${label(errorSpan.span_id)} (${label(errorSpan.name)}) failed with status=error.`;
    noteLine = `Before calling ${label(errorSpan.name)}, verify prerequisites and arguments to avoid the failure seen in span ${label(errorSpan.span_id)}.`;
  } else if (repeatedTool && repeatedTool[1].length >= 3) {
    summary = `Reduce repeated ${label(repeatedTool[0])} loop (${repeatedTool[1].length}x)`;
    rationale = `Tool ${label(repeatedTool[0])} was called ${repeatedTool[1].length} times in trace ${label(traceId.slice(0, 12))} (e.g. span ${repeatedTool[1][0].span_id}), inflating context tokens and gCO2e.`;
    noteLine = `Batch or plan ${label(repeatedTool[0])} calls upfront instead of issuing ${repeatedTool[1].length} sequential calls (trace ${label(traceId.slice(0, 12))}).`;
  } else if (heaviestLlm && heaviestLlm.input_tokens > 8000) {
    summary = `Trim context before ${heaviestLlm.model ?? "LLM"} call`;
    rationale = `Span ${label(heaviestLlm.span_id)} sent ${heaviestLlm.input_tokens.toLocaleString()} input tokens (≈ ${heaviestLlm.co2e_g_mid.toFixed(3)} gCO2e).`;
    noteLine = `Keep file reads targeted to specific line ranges to avoid sending ${heaviestLlm.input_tokens.toLocaleString()}+ input tokens per turn (span ${label(heaviestLlm.span_id)}).`;
  } else {
    const refSpan = spans[0];
    summary = `Concise execution reminder from ${refSpan.name}`;
    rationale = `Trace ${label(traceId.slice(0, 12))} used ${metrics.totalTokens.toLocaleString()} tokens (≈ ${metrics.co2eMid.toFixed(4)} gCO2e) across ${metrics.spanCount} spans.`;
    noteLine = `Verify the target files in one pass and keep responses concise for this workspace (from trace ${label(traceId.slice(0, 12))}).`;
  }

  const relTarget = kind === "skill" ? path.join(".pi", "skills", "refined-notes.md") : path.join(".pi", "AGENTS.md");
  const absTarget = refinementPath(workspaceDir, relTarget);
  const before = fs.existsSync(absTarget) ? fs.readFileSync(absTarget, "utf-8") : "";

  const header = before.trim()
    ? before.trimEnd() + "\n\n"
    : kind === "skill"
      ? "# Refined Workspace Skill Notes\n\n"
      : "# Workspace Agent Notes\n\n";
  const stamp = new Date().toISOString().slice(0, 10);
  const after = `${header}- [${stamp} · trace ${label(traceId.slice(0, 8))}] ${noteLine}\n`;

  return db.createRefinement({
    created: new Date().toISOString(),
    trace_id: traceId,
    workspace_dir: path.resolve(workspaceDir),
    target: relTarget,
    kind,
    summary,
    rationale,
    before,
    after,
    status: "proposed",
    baseline_tokens: metrics.totalTokens,
    baseline_co2e_mid: metrics.co2eMid,
    after_trace_id: null,
  });
}

function writeNote(target: string, note: string) {
  const fd = fs.openSync(target, fs.constants.O_NOFOLLOW | fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_TRUNC, 0o600);
  try { fs.writeFileSync(fd, note); } finally { fs.closeSync(fd); }
}

export function applyRefinement(db: AppDatabase, id: number): RefinementRow {
  const row = db.getRefinement(id);
  if (!row) throw new Error(`Refinement #${id} not found`);
  if (row.status !== "proposed") {
    throw new Error(`Refinement #${id} is "${row.status}", expected "proposed"`);
  }

  const absTarget = refinementPath(row.workspace_dir, row.target);
  const current = fs.existsSync(absTarget) ? fs.readFileSync(absTarget, "utf-8") : "";
  if (current !== row.before) {
    throw new Error("File changed since review. Refusing to overwrite it.");
  }
  fs.mkdirSync(path.dirname(absTarget), { recursive: true });

  // Write snapshot before mutating target
  const snapshotDir = refinementPath(row.workspace_dir, path.join(".pi", "snapshots"));
  fs.mkdirSync(snapshotDir, { recursive: true });
  fs.writeFileSync(path.join(snapshotDir, `refinement-${id}-before.bak`), row.before, { flag: "wx", mode: 0o600 });

  writeNote(absTarget, row.after);
  db.updateRefinementStatus(id, "applied");
  return db.getRefinement(id)!;
}

export function rollbackRefinement(db: AppDatabase, id: number): RefinementRow {
  const row = db.getRefinement(id);
  if (!row) throw new Error(`Refinement #${id} not found`);
  if (row.status !== "applied") {
    throw new Error(`Refinement #${id} is "${row.status}", expected "applied"`);
  }

  const absTarget = refinementPath(row.workspace_dir, row.target);
  const current = fs.existsSync(absTarget) ? fs.readFileSync(absTarget, "utf-8") : "";
  if (current !== row.after) {
    throw new Error("File changed since review. Refusing to overwrite it.");
  }
  if (row.before === "") {
    if (fs.existsSync(absTarget)) fs.unlinkSync(absTarget);
  } else {
    fs.mkdirSync(path.dirname(absTarget), { recursive: true });
    writeNote(absTarget, row.before);
  }

  db.updateRefinementStatus(id, "rolled_back");
  return db.getRefinement(id)!;
}

export function rejectRefinement(db: AppDatabase, id: number): RefinementRow {
  const row = db.getRefinement(id);
  if (!row) throw new Error(`Refinement #${id} not found`);
  db.updateRefinementStatus(id, "rejected");
  return db.getRefinement(id)!;
}

export function compareRefinementTraces(db: AppDatabase, id: number, afterTraceId: string) {
  const row = db.getRefinement(id);
  if (!row) throw new Error(`Refinement #${id} not found`);

  const beforeSpans = db.getTraceSpans(row.trace_id);
  const afterSpans = db.getTraceSpans(afterTraceId);
  if (afterSpans.length === 0) throw new Error(`After trace not found: ${afterTraceId}`);

  db.updateRefinementStatus(id, row.status, afterTraceId);

  const before = summarizeTraceMetrics(row.trace_id, beforeSpans);
  const after = summarizeTraceMetrics(afterTraceId, afterSpans);

  return {
    refinement: db.getRefinement(id)!,
    before,
    after,
    delta: {
      tokens: after.totalTokens - before.totalTokens,
      costUsd: after.costUsd - before.costUsd,
      co2eMid: after.co2eMid - before.co2eMid,
      durationMs: after.durationMs - before.durationMs,
    },
  };
}
