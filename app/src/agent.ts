import {
  createAgentSession,
  DefaultResourceLoader,
  SettingsManager,
  getAgentDir,
  ModelRuntime,
  SessionManager,
  type AgentSession,
} from "@earendil-works/pi-coding-agent";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { EmissionsClient } from "./emissions.ts";
import { createOtelExtension } from "./extensions/otel.ts";
import { createJailedCodingTools, createSecurityExtension, getPiAuthPath, getPiModelsPath } from "./extensions/security.ts";
import type { ApprovalManager, PendingApproval } from "./security/approvals.ts";
import { SandboxedBashRunner } from "./security/jail.ts";

type ResourceOptions = NonNullable<ConstructorParameters<typeof DefaultResourceLoader>[0]>;

export async function safeResources(cwd: string, extensionFactories: ResourceOptions["extensionFactories"] = []) {
  const settingsManager = SettingsManager.inMemory();
  settingsManager.setProjectTrusted(false);
  const resourceLoader = new DefaultResourceLoader({
    cwd, agentDir: getAgentDir(), settingsManager, extensionFactories,
    noExtensions: true, disabledBuiltinExtensions: ["mcp"],
    noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    systemPrompt: "", appendSystemPrompt: [],
  });
  await resourceLoader.reload();
  return { settingsManager, resourceLoader };
}

export interface ProviderStatus {
  provider: string;
  configured: boolean;
  source: "auth.json" | "env" | "local" | "none";
}

export interface ModelOption {
  provider: string;
  id: string;
  name: string;
  local?: boolean;
}

const PROVIDER_ENV_VARS: Record<string, string> = {
  anthropic: "ANTHROPIC_API_KEY",
  openai: "OPENAI_API_KEY",
  google: "GEMINI_API_KEY",
  openrouter: "OPENROUTER_API_KEY",
  deepseek: "DEEPSEEK_API_KEY",
  mistral: "MISTRAL_API_KEY",
  groq: "GROQ_API_KEY",
  xai: "XAI_API_KEY",
  "azure-openai": "AZURE_OPENAI_API_KEY",
  "amazon-bedrock": "AWS_BEARER_TOKEN_BEDROCK",
};

export function readAuthJson(): Record<string, unknown> {
  const authPath = getPiAuthPath();
  if (!fs.existsSync(authPath)) return {};
  try {
    return JSON.parse(fs.readFileSync(authPath, "utf-8")) as Record<string, unknown>;
  } catch {
    return {};
  }
}

export function saveProviderKey(provider: string, apiKey: string): void {
  const authPath = getPiAuthPath();
  fs.mkdirSync(path.dirname(authPath), { recursive: true });
  const current = readAuthJson();
  if (!apiKey.trim()) {
    delete current[provider];
  } else {
    current[provider] = { type: "api_key", key: apiKey.trim() };
  }
  fs.writeFileSync(authPath, JSON.stringify(current, null, 2), { encoding: "utf-8", mode: 0o600 });
  try {
    fs.chmodSync(authPath, 0o600);
  } catch {
    // Windows chmod is a no-op
  }
}

export function listProviderStatuses(): ProviderStatus[] {
  const auth = readAuthJson();
  return Object.entries(PROVIDER_ENV_VARS).map(([provider, envVar]) => {
    if (auth[provider]) return { provider, configured: true, source: "auth.json" };
    if (process.env[envVar]) return { provider, configured: true, source: "env" };
    return { provider, configured: false, source: "none" };
  });
}

export async function discoverOllamaModels(): Promise<ModelOption[]> {
  const host = process.env.OLLAMA_HOST || "http://127.0.0.1:11434";
  try {
    const res = await fetch(`${host}/api/tags`, { signal: AbortSignal.timeout(1000) });
    if (!res.ok) return [];
    const data = (await res.json()) as { models?: Array<{ name?: string }> };
    return (data.models ?? [])
      .map((m) => m.name)
      .filter((n): n is string => Boolean(n))
      .map((id) => ({
        provider: "ollama",
        id,
        name: `${id} (local)`,
        local: true,
      }));
  } catch {
    return [];
  }
}

function ensureOllamaInPiModelsJson(ollamaModels: ModelOption[]): void {
  if (ollamaModels.length === 0) return;
  const modelsPath = getPiModelsPath();
  fs.mkdirSync(path.dirname(modelsPath), { recursive: true });
  let cfg: Record<string, unknown> = {};
  if (fs.existsSync(modelsPath)) {
    try {
      cfg = JSON.parse(fs.readFileSync(modelsPath, "utf-8")) as Record<string, unknown>;
    } catch {
      cfg = {};
    }
  }
  const providers = (cfg.providers && typeof cfg.providers === "object" ? cfg.providers : {}) as Record<string, unknown>;
  const host = process.env.OLLAMA_HOST || "http://127.0.0.1:11434";
  providers.ollama = {
    baseUrl: `${host}/v1`,
    api: "openai-completions",
    apiKey: "ollama",
    models: ollamaModels.map((m) => ({
      id: m.id,
      name: m.id,
      reasoning: false,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 32768,
      maxTokens: 4096,
    })),
  };
  cfg.providers = providers;
  fs.writeFileSync(modelsPath, JSON.stringify(cfg, null, 2), "utf-8");
}

export async function listAvailableModels(): Promise<{
  ollamaAvailable: boolean;
  models: ModelOption[];
  providers: ProviderStatus[];
}> {
  const ollama = await discoverOllamaModels();
  ensureOllamaInPiModelsJson(ollama);
  const providers = listProviderStatuses();

  const models: ModelOption[] = [...ollama];
  try {
    const runtime = await ModelRuntime.create({ refreshOnCreate: false });
    const available = await runtime.getAvailable();
    for (const m of available) {
      if (m.provider === "ollama") continue;
      models.push({
        provider: m.provider,
        id: m.id,
        name: m.name || m.id,
      });
    }
  } catch {
    // Registry unavailable when no providers configured; ollama still works
  }

  return {
    ollamaAvailable: ollama.length > 0,
    models,
    providers,
  };
}

interface ManagedChat {
  chatId: string;
  workspaceDir: string;
  session: AgentSession;
  listeners: Set<(ev: Record<string, unknown>) => void>;
  lastUsedAt: number;
  lastTraceId: string | null;
  flushOtel: () => Promise<void>;
}

export class AgentManager {
  private chats = new Map<string, ManagedChat>();
  private cleanupTimer: ReturnType<typeof setInterval>;

  constructor(
    private readonly opts: {
      otlpUrl: string;
      traceToken: string;
      phoenixUrl?: string;
      approvals: ApprovalManager;
      bashRunner: SandboxedBashRunner;
      emissions: EmissionsClient;
    },
  ) {
    process.env.PI_TELEMETRY = "0";
    // Evict idle sessions after 30 minutes so memory never leaks
    this.cleanupTimer = setInterval(() => this.evictIdle(30 * 60_000), 60_000);
  }

  disposeAll(): void {
    clearInterval(this.cleanupTimer);
    for (const [id, chat] of this.chats.entries()) {
      this.opts.approvals.cancelForChat(id);
      chat.session.dispose();
    }
    this.chats.clear();
  }

  private evictIdle(maxIdleMs: number): void {
    const now = Date.now();
    for (const [id, chat] of this.chats.entries()) {
      if (now - chat.lastUsedAt > maxIdleMs) {
        this.opts.approvals.cancelForChat(id, "Session timed out");
        chat.session.dispose();
        this.chats.delete(id);
      }
    }
  }

  getLastTraceId(chatId: string): string | null {
    return this.chats.get(chatId)?.lastTraceId ?? null;
  }

  private async getOrCreateChat(chatId: string, workspaceDir: string): Promise<ManagedChat> {
    const existing = this.chats.get(chatId);
    if (existing) {
      if (existing.workspaceDir !== path.resolve(workspaceDir)) throw new Error("Chat workspace changed");
      existing.lastUsedAt = Date.now();
      return existing;
    }

    const resolvedDir = path.resolve(workspaceDir || os.homedir());
    if (!fs.existsSync(resolvedDir)) {
      throw new Error(`Workspace directory does not exist: ${resolvedDir}`);
    }

    const listeners = new Set<(ev: Record<string, unknown>) => void>();
    const broadcast = (ev: Record<string, unknown>) => {
      for (const fn of listeners) {
        try {
          fn(ev);
        } catch {
          // ignore closed listener
        }
      }
    };

    const managedRef: { current: ManagedChat | null } = { current: null };

    const otel = createOtelExtension({
      chatId,
      otlpUrl: this.opts.otlpUrl,
      traceToken: this.opts.traceToken,
      phoenixUrl: this.opts.phoenixUrl,
      onTraceStarted: (traceId) => {
        if (managedRef.current) managedRef.current.lastTraceId = traceId;
        broadcast({ type: "trace", traceId });
      },
    });

    const securityExt = createSecurityExtension({
      chatId,
      workspaceDir: resolvedDir,
      approvals: this.opts.approvals,
      bashRunner: this.opts.bashRunner,
      onApprovalRequired: (pending: PendingApproval) => {
        broadcast({ type: "approval_required", approval: pending });
      },
      onSecurityBlocked: (toolName, reason, input) => {
        otel.emitSecuritySpan(toolName, reason, input);
        broadcast({ type: "security_blocked", toolName, reason });
      },
    });

    const resources = await safeResources(resolvedDir, [otel.extension, securityExt]);

    const jailedTools = createJailedCodingTools(resolvedDir, this.opts.bashRunner, (toolName, reason, input) => {
      otel.emitSecuritySpan(toolName, reason, input);
      broadcast({ type: "security_blocked", toolName, reason });
    });

    const { session } = await createAgentSession({
      cwd: resolvedDir,
      sessionManager: SessionManager.create(resolvedDir),
      ...resources,
      tools: jailedTools.map(tool => tool.name),
      noTools: "builtin",
      customTools: jailedTools,
    });

    const pending = new Set<Promise<unknown>>();
    session.subscribe(async (event) => {
      const ev = event as Record<string, unknown>;
      if (ev.type === "message_update") {
        const ame = ev.assistantMessageEvent as Record<string, unknown> | undefined;
        if (ame?.type === "text_delta" && typeof ame.delta === "string") {
          broadcast({ type: "text_delta", delta: ame.delta });
        }
      } else if (ev.type === "tool_execution_start") {
        broadcast({
          type: "tool_start",
          toolCallId: ev.toolCallId,
          toolName: ev.toolName,
          args: ev.args,
        });
      } else if (ev.type === "tool_execution_end") {
        broadcast({
          type: "tool_end",
          toolCallId: ev.toolCallId,
          toolName: ev.toolName,
          result: ev.result,
          isError: Boolean(ev.isError),
        });
      } else if (ev.type === "message_end") {
        const msg = ev.message as Record<string, unknown> | undefined;
        if (msg?.role === "assistant") {
          const usage = (msg.usage as Record<string, unknown> | undefined) ?? {};
          const inputTokens =
            (Number(usage.input ?? usage.inputTokens ?? 0) || 0) +
            (Number(usage.cacheRead ?? 0) || 0) +
            (Number(usage.cacheWrite ?? 0) || 0);
          const outputTokens = Number(usage.output ?? usage.outputTokens ?? 0) || 0;
          const model = String(msg.model ?? session.model?.id ?? "unknown");
          const provider = String(msg.provider ?? session.model?.provider ?? "");

          if (inputTokens > 0 || outputTokens > 0) {
            const estimate = this.opts.emissions.estimate({
              agent: "pi",
              model,
              provider,
              input_tokens: inputTokens,
              output_tokens: outputTokens,
              cache_read_tokens: Number(usage.cacheRead ?? 0) || 0,
              cache_write_tokens: Number(usage.cacheWrite ?? 0) || 0,
            });
            pending.add(estimate);
            const est = await estimate.finally(() => pending.delete(estimate));
            broadcast({
              type: "emissions",
              model,
              provider,
              inputTokens,
              outputTokens,
              estimate: est,
            });
          }
        }
      }
    });

    const managed: ManagedChat = {
      chatId,
      workspaceDir: resolvedDir,
      session,
      listeners,
      lastUsedAt: Date.now(),
      lastTraceId: null,
      flushOtel: async () => { await Promise.allSettled([...pending]); await otel.flush(); },
    };
    managedRef.current = managed;
    this.chats.set(chatId, managed);
    return managed;
  }

  async prompt(params: {
    chatId: string;
    workspaceDir: string;
    text: string;
    provider?: string;
    modelId?: string;
    onEvent: (ev: Record<string, unknown>) => void;
    signal?: AbortSignal;
  }): Promise<{ traceId: string | null }> {
    const chat = await this.getOrCreateChat(params.chatId, params.workspaceDir);
    chat.listeners.add(params.onEvent);

    const onAbort = () => {
      chat.session.abort().catch(() => {});
    };
    params.signal?.addEventListener("abort", onAbort, { once: true });

    try {
      // Mid-conversation model switching
      if (params.provider && params.modelId) {
        const model = chat.session.modelRuntime.getModel(params.provider, params.modelId);
        if (model) {
          await chat.session.setModel(model);
        }
      }
      await chat.session.prompt(params.text);
      await chat.flushOtel();
      return { traceId: chat.lastTraceId };
    } finally {
      params.signal?.removeEventListener("abort", onAbort);
      chat.listeners.delete(params.onEvent);
      chat.lastUsedAt = Date.now();
    }
  }

  async testProvider(provider: string, modelId?: string): Promise<{ ok: boolean; reply?: string; error?: string }> {
    try {
      const runtime = await ModelRuntime.create({ refreshOnCreate: false });
      const available = await runtime.getAvailable(provider);
      const chosen = (modelId ? available.find((m) => m.id === modelId) : available[0]) ?? available[0];
      if (!chosen) {
        return { ok: false, error: `No available model found for provider "${provider}". Check your API key.` };
      }
      const { session } = await createAgentSession({
        cwd: os.tmpdir(),
        model: chosen,
        sessionManager: SessionManager.inMemory(),
        ...await safeResources(os.tmpdir()),
        tools: [],
        noTools: "all",
      });
      try {
        await session.prompt("Say hi in 3 words.");
        return { ok: true, reply: session.getLastAssistantText() || "(empty reply)" };
      } finally {
        session.dispose();
      }
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  }
}
