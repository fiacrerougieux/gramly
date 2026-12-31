// Reply timing, following speed_table() and fill_speeds() in report.py, so the dashboard and grams-report agree.
import publicSpeeds from "../../../data/model_speeds.json";
import { normalizeModelSlug } from "../js_fallback.ts";
import { MODEL_ALIASES } from "../estimator_profiles.ts";
import type { ParsedSession } from "./types.ts";

const MAX_TIMED_MS = 1800 * 1000; // a longer reply probably stalled or was resumed
const MIN_TIMED_OUT = 200; // shorter replies are too brief to time generation
const MIN_CALLS = 5;

/** Model, seconds per output token, and the request hash when the log has one. */
export type SpeedSample = [model: string, secondsPerToken: number, request: string | null];
export type SpeedTable = Map<string, number>;

export function timedMs(start: number | null | undefined, end: number | null | undefined): number | undefined {
  if (start == null || end == null) return undefined;
  const ms = end - start;
  return ms > 0 && ms <= MAX_TIMED_MS ? Math.round(ms * 10) / 10 : undefined;
}

/** Epoch milliseconds, or null when the log has no usable time. */
export function atMs(value: unknown): number | null {
  const ms = typeof value === "string" ? Date.parse(value) : NaN;
  return Number.isFinite(ms) ? ms : null;
}

function publicRate(slug: string): number | undefined {
  const rows = publicSpeeds.models as Record<string, { tps: number }>;
  const canonical = Object.hasOwn(MODEL_ALIASES, slug) ? MODEL_ALIASES[slug] : slug;
  const row = Object.hasOwn(rows, slug) ? rows[slug] : Object.hasOwn(rows, canonical) ? rows[canonical] : null;
  return row ? 1 / row.tps : undefined;
}

export function speedSamples(sessions: ParsedSession[]): SpeedSample[] {
  return sessions.flatMap(s => s.calls)
    .filter(c => !c.excluded && c.generationTimeMs && c.outputTokens >= MIN_TIMED_OUT)
    .map(c => [normalizeModelSlug(c.model, c.provider), c.generationTimeMs! / 1000 / c.outputTokens, c.request ?? null]);
}

/** The median speed of each model with enough timed replies. Other models use the public figure. */
export function speedTable(samples: Iterable<SpeedSample>): SpeedTable {
  const perModel = new Map<string, number[]>();
  const seen = new Set<string>();
  for (const [model, rate, request] of samples) {
    if (request && seen.has(request)) continue;
    if (request) seen.add(request);
    const rates = perModel.get(model);
    if (rates) rates.push(rate);
    else perModel.set(model, [rate]);
  }
  const table: SpeedTable = new Map();
  for (const [model, rates] of perModel) {
    if (rates.length < MIN_CALLS) continue;
    rates.sort((a, b) => a - b);
    const mid = rates.length >> 1;
    table.set(model, rates.length % 2 ? rates[mid] : (rates[mid - 1] + rates[mid]) / 2);
  }
  return table;
}

export function replyMs(
  call: { model: string; provider: string | null; outputTokens: number; generationTimeMs?: number },
  table: SpeedTable = new Map(),
): number | undefined {
  if (call.generationTimeMs) return call.generationTimeMs;
  const slug = normalizeModelSlug(call.model, call.provider);
  const rate = table.get(slug) ?? publicRate(slug);
  return rate && call.outputTokens > 0 ? Math.round(call.outputTokens * rate * 10000) / 10 : undefined;
}

/** Saved estimates are refreshed when a model's speed moves by more than about 5%. */
export function speedKey(table: SpeedTable): unknown[] {
  return [publicSpeeds._meta.version, ...[...table].sort(([a], [b]) => a < b ? -1 : 1)
    .map(([model, rate]) => [model, Math.round(Math.log(rate) / Math.log(1.05))])];
}
