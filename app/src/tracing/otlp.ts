import {traceUsage} from "../importers/usage.ts";
import type { AppDatabase, SpanRow } from "../db.ts";
import type { EmissionsClient } from "../emissions.ts";
import { redactSecrets } from "../security/jail.ts";

interface OtlpKeyValue {
  key: string;
  value?: {
    stringValue?: string;
    intValue?: string | number;
    doubleValue?: number;
    boolValue?: boolean;
    arrayValue?: { values?: unknown[] };
  };
}

function decodeAttrValue(v: OtlpKeyValue["value"]): unknown {
  if (!v) return null;
  if (v.stringValue !== undefined) return v.stringValue;
  if (v.intValue !== undefined) return Number(v.intValue);
  if (v.doubleValue !== undefined) return Number(v.doubleValue);
  if (v.boolValue !== undefined) return Boolean(v.boolValue);
  if (v.arrayValue?.values) return v.arrayValue.values;
  return null;
}

function attrsToRecord(attrs?: OtlpKeyValue[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const kv of attrs ?? []) {
    out[kv.key] = decodeAttrValue(kv.value);
  }
  return out;
}

function inferKind(name: string, attrs: Record<string, unknown>): string {
  const oi = String(attrs["openinference.span.kind"] ?? "").toLowerCase();
  if (oi === "llm") return "llm";
  if (oi === "tool") return "tool";
  if (oi === "agent") return "agent";
  if (oi === "chain") return "chain";
  if (attrs["security.blocked"] === true || name.toLowerCase().includes("security")) return "security";
  if (attrs["gen_ai.operation.name"] === "invoke_agent" || attrs["gen_ai.operation.name"] === "create_agent") return "agent";
  if (attrs["gen_ai.operation.name"] === "execute_tool") return "tool";
  if (traceUsage(attrs).model) return "llm";
  if (attrs["tool.name"] || name.startsWith("tool:")) return "tool";
  return "other";
}

function num(v: unknown): number {
  const n = Number(v ?? 0);
  return Number.isFinite(n) ? n : 0;
}

function str(v: unknown): string | null {
  if (v === undefined || v === null) return null;
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return redactSecrets(s);
}

/**
 * Accepts OTLP/HTTP JSON (`resourceSpans -> scopeSpans -> spans`), normalizes
 * OpenTelemetry GenAI & OpenInference attributes, enriches LLM spans with
 * grams-per-token emissions & pricing, and writes them to SQLite.
 */
export async function ingestOtlpJson(
  payload: Record<string, unknown>,
  db: AppDatabase,
  emissions: EmissionsClient,
): Promise<{ ingested: number; traceIds: string[] }> {
  const resourceSpans = Array.isArray(payload.resourceSpans) ? payload.resourceSpans : [];
  const traceIds = new Set<string>();
  let ingested = 0;

  for (const rs of resourceSpans) {
    const rObj = rs as Record<string, unknown>;
    const resource = (rObj.resource as Record<string, unknown> | undefined) ?? {};
    const resAttrs = attrsToRecord(resource.attributes as OtlpKeyValue[] | undefined);
    const service = String(resAttrs["service.name"] ?? "unknown");

    const scopeSpans = Array.isArray(rObj.scopeSpans) ? rObj.scopeSpans : [];
    for (const ss of scopeSpans) {
      const sObj = ss as Record<string, unknown>;
      const spans = Array.isArray(sObj.spans) ? sObj.spans : [];

      for (const rawSpan of spans) {
        const sp = rawSpan as Record<string, unknown>;
        const traceId = String(sp.traceId ?? crypto.randomUUID().replace(/-/g, ""));
        const spanId = String(sp.spanId ?? crypto.randomUUID().replace(/-/g, "").slice(0, 16));
        const parentId = sp.parentSpanId ? String(sp.parentSpanId) : null;
        const name = String(sp.name ?? "span");
        const startNs = Number(sp.startTimeUnixNano ?? Date.now() * 1_000_000);
        const endNs = Number(sp.endTimeUnixNano ?? startNs);
        const attrs = attrsToRecord(sp.attributes as OtlpKeyValue[] | undefined);
        const kind = inferKind(name, attrs);

        const statusObj = (sp.status as Record<string, unknown> | undefined) ?? {};
        const statusCode = statusObj.code;
        let status = "ok";
        if (attrs["security.blocked"] === true) {
          status = "blocked";
        } else if (statusCode === 2 || statusCode === "STATUS_CODE_ERROR") {
          status = "error";
        }

        const usage=traceUsage(attrs);
        const model=typeof usage.model==="string"?usage.model:null;
        const provider=typeof usage.provider==="string"?usage.provider:null;
        const cacheReadTokens=num(usage.read),cacheWriteTokens=num(usage.write),cached=cacheReadTokens+cacheWriteTokens;
        // Some exporters leave cached tokens out of the input, as in otel.py.
        const inputTokens=num(usage.input)+(cached>num(usage.input)?cached:0),outputTokens=num(usage.output);
        const reasoningTokens=num(usage.reasoning);

        const durationMs = Math.max(0, (endNs - startNs) / 1_000_000);

        let costUsd = num(attrs["llm.cost_usd"] ?? 0);
        let co2Low = 0;
        let co2Mid = 0;
        let co2High = 0;
        let embodied = 0;
        let energyWh = 0;
        let sizeKind: string | null = null;
        let locationConfidence: string | null = null;
        let notesJson: string | null = null;

        if (kind === "llm" && model && (inputTokens > 0 || outputTokens > 0)) {
          const est = await emissions.estimate({
            id: `${traceId}:${spanId}`,
            agent: service,
            model,
            provider,
            input_tokens: inputTokens,
            output_tokens: outputTokens,
            cache_read_tokens: cacheReadTokens,
            cache_write_tokens: cacheWriteTokens,
            reasoning_tokens: reasoningTokens,
            generation_time_ms: durationMs > 0 ? durationMs : null,
          });
          if (typeof est.cost_usd === "number" && est.cost_usd > 0) {
            costUsd = est.cost_usd;
          }
          if (est.ok) {
            co2Low = est.co2e_g_low;
            co2Mid = est.co2e_g_mid;
            co2High = est.co2e_g_high;
            embodied = est.embodied_g;
            energyWh = est.energy_wh;
            sizeKind = est.size_kind;
            locationConfidence = est.location_confidence;
            notesJson = JSON.stringify({
              notes: est.notes,
              energy_method: est.energy_method,
              size_tier: est.size_tier,
              zones: est.zones,
              grid: est.grid,
              pue: est.pue,
              data_quality: est.data_quality,
              hardware: est.hardware,
            });
          }
        }

        const row: SpanRow = {
          trace_id: traceId,
          span_id: spanId,
          parent_id: parentId,
          service,
          name,
          kind,
          start_ns: startNs,
          end_ns: endNs,
          status,
          model,
          provider,
          input_tokens: inputTokens,
          output_tokens: outputTokens,
          cache_read_tokens: cacheReadTokens,
          cache_write_tokens: cacheWriteTokens,
          reasoning_tokens: reasoningTokens,
          cost_usd: costUsd,
          co2e_g_low: co2Low,
          co2e_g_mid: co2Mid,
          co2e_g_high: co2High,
          embodied_g: embodied,
          energy_wh: energyWh,
          size_kind: sizeKind,
          location_confidence: locationConfidence,
          notes: notesJson,
          input: str(attrs["input.value"] ?? attrs["gen_ai.prompt"] ?? attrs["tool.input"]),
          output: str(attrs["output.value"] ?? attrs["gen_ai.completion"] ?? attrs["tool.output"]),
          attrs: redactSecrets(JSON.stringify(attrs)),
          chat_id: attrs["chat.id"] ? String(attrs["chat.id"]) : null,
        };

        db.insertSpan(row);
        traceIds.add(traceId);
        ingested += 1;
      }
    }
  }

  return { ingested, traceIds: [...traceIds] };
}
