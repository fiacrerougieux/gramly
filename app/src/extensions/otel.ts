import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { context, SpanStatusCode, trace, type Span } from "@opentelemetry/api";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { BasicTracerProvider, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { redactSecrets } from "../security/jail.ts";

export interface OtelExtensionOptions {
  chatId: string;
  otlpUrl: string;
  traceToken: string;
  phoenixUrl?: string;
  onTraceStarted?: (traceId: string) => void;
}

/**
 * Inline pi extension that turns pi's agent, turn, LLM message, and tool
 * lifecycle events into OpenTelemetry spans with both OpenInference and
 * OpenTelemetry GenAI attributes, exported over OTLP/HTTP JSON.
 */
export function createOtelExtension(options: OtelExtensionOptions) {
  const processors = [new SimpleSpanProcessor(new OTLPTraceExporter({ url: options.otlpUrl, headers: { Authorization: "Bearer " + options.traceToken } }))];
  if (options.phoenixUrl) {
    processors.push(new SimpleSpanProcessor(new OTLPTraceExporter({ url: options.phoenixUrl })));
  }

  const provider = new BasicTracerProvider({ spanProcessors: processors });
  const tracer = provider.getTracer("token-trace-pi");

  let rootSpan: Span | null = null;
  let currentLlmSpan: Span | null = null;
  const toolSpans = new Map<string, Span>();

  const emitSecuritySpan = (toolName: string, reason: string, input: unknown) => {
    const parentCtx = rootSpan ? trace.setSpan(context.active(), rootSpan) : context.active();
    const span = tracer.startSpan(
      `security:block:${toolName}`,
      {
        attributes: {
          "openinference.span.kind": "GUARDRAIL",
          "security.blocked": true,
          "tool.name": toolName,
          "tool.input": redactSecrets(JSON.stringify(input ?? {})).slice(0, 2000),
          "output.value": reason,
          "chat.id": options.chatId,
        },
      },
      parentCtx,
    );
    span.setStatus({ code: SpanStatusCode.ERROR, message: reason });
    span.end();
  };

  const extension = (pi: ExtensionAPI) => {
    pi.on("agent_start", async () => {
      rootSpan = tracer.startSpan("agent.run", {
        attributes: {
          "openinference.span.kind": "AGENT",
          "chat.id": options.chatId,
        },
      });
      options.onTraceStarted?.(rootSpan.spanContext().traceId);
    });

    pi.on("turn_start", async () => {
      const parentCtx = rootSpan ? trace.setSpan(context.active(), rootSpan) : context.active();
      currentLlmSpan = tracer.startSpan(
        "llm.call",
        {
          attributes: {
            "openinference.span.kind": "LLM",
            "chat.id": options.chatId,
          },
        },
        parentCtx,
      );
    });

    pi.on("message_end", async (event) => {
      const msg = (event as { message?: Record<string, unknown> }).message;
      if (!msg || msg.role !== "assistant" || !currentLlmSpan) return;

      const model = typeof msg.model === "string" ? msg.model : "unknown";
      const prov = typeof msg.provider === "string" ? msg.provider : "unknown";
      const usage = (msg.usage as Record<string, unknown> | undefined) ?? {};
      const baseIn = Number(usage.input ?? usage.inputTokens ?? 0) || 0;
      const cacheRead = Number(usage.cacheRead ?? 0) || 0;
      const cacheWrite = Number(usage.cacheWrite ?? 0) || 0;
      const outTok = Number(usage.output ?? usage.outputTokens ?? 0) || 0;

      currentLlmSpan.setAttributes({
        "gen_ai.request.model": model,
        "gen_ai.system": prov,
        "llm.model_name": model,
        "llm.provider": prov,
        "gen_ai.usage.input_tokens": baseIn + cacheRead + cacheWrite,
        "gen_ai.usage.output_tokens": outTok,
        "gen_ai.usage.cache_read_input_tokens": cacheRead,
        "gen_ai.usage.cache_creation_input_tokens": cacheWrite,
        "output.value": redactSecrets(JSON.stringify(msg.content ?? "")).slice(0, 4000),
      });
      currentLlmSpan.end();
      currentLlmSpan = null;
    });

    pi.on("tool_execution_start", async (event) => {
      const ev = event as { toolCallId?: string; toolName?: string; args?: unknown };
      const id = ev.toolCallId ?? crypto.randomUUID();
      const name = ev.toolName ?? "tool";
      const parentCtx = rootSpan ? trace.setSpan(context.active(), rootSpan) : context.active();
      const sp = tracer.startSpan(
        `tool:${name}`,
        {
          attributes: {
            "openinference.span.kind": "TOOL",
            "tool.name": name,
            "tool.input": redactSecrets(JSON.stringify(ev.args ?? {})).slice(0, 4000),
            "chat.id": options.chatId,
          },
        },
        parentCtx,
      );
      toolSpans.set(id, sp);
    });

    pi.on("tool_execution_end", async (event) => {
      const ev = event as { toolCallId?: string; result?: unknown; isError?: boolean };
      const id = ev.toolCallId ?? "";
      const sp = toolSpans.get(id);
      if (!sp) return;
      sp.setAttribute("output.value", redactSecrets(JSON.stringify(ev.result ?? "")).slice(0, 4000));
      if (ev.isError) {
        sp.setStatus({ code: SpanStatusCode.ERROR });
      }
      sp.end();
      toolSpans.delete(id);
    });

    pi.on("agent_end", async () => {
      if (currentLlmSpan) {
        currentLlmSpan.end();
        currentLlmSpan = null;
      }
      for (const sp of toolSpans.values()) sp.end();
      toolSpans.clear();
      if (rootSpan) {
        rootSpan.end();
        rootSpan = null;
      }
      await provider.forceFlush();
    });
  };

  return { extension, emitSecuritySpan, flush: () => provider.forceFlush() };
}
