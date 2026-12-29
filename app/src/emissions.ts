import { spawn, type ChildProcess } from "node:child_process";
import path from "node:path";
import { JsFallbackEstimator } from "./js_fallback.ts";

export interface EmissionRequest {
  id?: string;
  agent?: string;
  model: string;
  provider?: string | null;
  workload?: string;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens?: number;
  cache_write_tokens?: number;
  reasoning_tokens?: number;
  generation_time_ms?: number | null;
  created_at?: string | null;
  total_b?: number;
  active_b?: number;
}

export interface SizePairs {
  low: [number, number];
  mid: [number, number];
  high: [number, number];
}

export interface EmissionResult {
  ok: boolean;
  error?: string;
  model_slug?: string;
  cost_usd?: number | null;
  co2e_g_low: number;
  co2e_g_mid: number;
  co2e_g_high: number;
  embodied_g: number;
  energy_wh: number;
  energy_wh_low?: number;
  energy_wh_high?: number;
  size_kind: string; // "published" | "estimated" | "custom" | "none" | "unavailable"
  size_tier?: string | null;
  size_co2e_g_low?: number;
  size_co2e_g_high?: number;
  size_evidence?: string | null;
  size_class?: string | null;
  size_pairs?: SizePairs | null;
  size_basis?: string | null;
  size_floor?: number | null;
  energy_method?: string;
  location_confidence: string;
  zones?: string[];
  grid?: Record<string, [number, string | null]>;
  pue?: number[];
  data_quality?: Record<string, unknown>;
  hardware?: string | null;
  grid_weighting?: string;
  notes: string[];
}

const ZERO_UNAVAILABLE = (reason: string): EmissionResult => ({
  ok: false,
  error: reason,
  co2e_g_low: 0,
  co2e_g_mid: 0,
  co2e_g_high: 0,
  embodied_g: 0,
  energy_wh: 0,
  size_kind: "unavailable",
  location_confidence: "unknown",
  notes: [reason],
});

/**
 * Single boundary for emissions estimation so the Python sidecar can later be
 * swapped for a pure TypeScript port in this one file.
 */
export type EstimatorMode = "auto" | "python" | "js";

export class EmissionsClient {
  private baseUrl = "";
  get endpoint(): string { return this.baseUrl; }
  private proc: ChildProcess | null = null;
  private fallback: JsFallbackEstimator | null = null;
  private port: number;
  private mode: EstimatorMode;
  private pythonBin: string;
  private customSizesPath?: string;
  private token = "";

  constructor(options?: { port?: number; mode?: EstimatorMode; pythonBin?: string; customSizesPath?: string }) {
    this.port = options?.port ?? Number(process.env.EMISSIONS_PORT || 8787);
    const envMode = process.env.GRAMLY_ESTIMATOR;
    this.mode =
      options?.mode ??
      (envMode === "js" || envMode === "python" || envMode === "auto" ? envMode : "auto");
    this.pythonBin = options?.pythonBin ?? process.env.PYTHON_BIN ?? "python3";
    this.customSizesPath = options?.customSizesPath;
  }

  get backend(): "python-sidecar" | "js-fallback" | "offline" {
    if (this.proc && this.baseUrl) return "python-sidecar";
    if (this.fallback) return "js-fallback";
    return "offline";
  }

  private activateFallback(): boolean {
    try {
      this.fallback = new JsFallbackEstimator({ customSizesPath: this.customSizesPath });
      return true;
    } catch {
      this.fallback = null;
      return false;
    }
  }

  private request(url: string, options: RequestInit) {
    if (!this.proc || !this.baseUrl) throw new Error("Estimator is offline");
    const headers = new Headers(options.headers);
    headers.set("Authorization", "Bearer " + this.token);
    return fetch(url, { ...options, headers, redirect: "error" });
  }

  async start(): Promise<boolean> {
    if (this.proc) return this.isHealthy();
    if (this.mode === "js") {
      return this.activateFallback();
    }
    this.token = crypto.randomUUID();
    const scriptPath = path.resolve(import.meta.dir, "..", "sidecar", "emissions_server.py");
    let child: ChildProcess;
    try {
      child = spawn(this.pythonBin, [scriptPath], {
        env: { ...process.env, EMISSIONS_PORT: String(this.port), EMISSIONS_TOKEN: this.token },
        stdio: ["ignore", "pipe", "inherit"],
      });
    } catch {
      return this.mode === "auto" ? this.activateFallback() : false;
    }
    this.proc = child;
    const clear = () => {
      if (this.proc === child) {
        this.proc = null;
        this.baseUrl = "";
      }
    };
    child.once("error", clear);
    child.once("exit", clear);
    // Only send credentials after our child has successfully bound the socket.
    let output = "";
    child.stdout?.on("data", chunk => {
      if (this.proc !== child || this.baseUrl) return;
      output = (output + chunk).slice(-1024);
      const ready = output.match(/^GRAMLY_READY (\d+)$/m);
      if (ready) this.baseUrl = "http://127.0.0.1:" + ready[1];
    });
    const deadline = Date.now() + 8000;
    while (this.proc === child && Date.now() < deadline) {
      if (this.baseUrl && await this.isHealthy()) return true;
      await Bun.sleep(50);
    }
    if (this.proc === child) this.stop();
    if (this.mode === "auto") {
      return this.activateFallback();
    }
    return false;
  }

  stop(): void {
    if (this.proc) {
      this.proc.kill("SIGTERM");
      this.proc = null;
    }
    this.fallback = null;
    this.baseUrl = "";
  }

  async isHealthy(): Promise<boolean> {
    if (this.fallback && !this.proc) return true;
    try {
      const res = await this.request(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(800) });
      return res.ok;
    } catch {
      return false;
    }
  }

  async health(): Promise<Record<string, unknown>> {
    if (this.fallback && !this.proc) return this.fallback.health();
    try {
      const res = await this.request(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (!res.ok) return { ok: false, status: res.status };
      const data = (await res.json()) as Record<string, unknown>;
      return { backend: "python-sidecar", ...data };
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  }

  /** One call that cannot be estimated must not fail the rest of an import. */
  private estimateInProcess(fallback: JsFallbackEstimator, req: EmissionRequest): EmissionResult {
    try {
      return fallback.estimate(req);
    } catch (err) {
      return ZERO_UNAVAILABLE(`JavaScript estimator failed: ${String(err)}`);
    }
  }

  async estimate(req: EmissionRequest): Promise<EmissionResult> {
    if (this.fallback && !this.proc) return this.estimateInProcess(this.fallback, req);
    try {
      const res = await this.request(`${this.baseUrl}/estimate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) return ZERO_UNAVAILABLE(`Sidecar HTTP ${res.status}`);
      const data = (await res.json()) as Partial<EmissionResult>;
      return {
        ok: Boolean(data.ok),
        error: data.error,
        model_slug: data.model_slug,
        cost_usd: data.cost_usd ?? null,
        co2e_g_low: data.co2e_g_low ?? 0,
        co2e_g_mid: data.co2e_g_mid ?? 0,
        co2e_g_high: data.co2e_g_high ?? 0,
        embodied_g: data.embodied_g ?? 0,
        energy_wh: data.energy_wh ?? 0,
        energy_wh_low: data.energy_wh_low,
        energy_wh_high: data.energy_wh_high,
        size_kind: data.size_kind ?? "unavailable",
        energy_method: data.energy_method,
        size_tier: data.size_tier ?? null,
        size_co2e_g_low: data.size_co2e_g_low,
        size_co2e_g_high: data.size_co2e_g_high,
        size_evidence: data.size_evidence ?? null,
        size_class: data.size_class ?? null,
        size_pairs: data.size_pairs ?? null,
        size_basis: data.size_basis ?? null,
        size_floor: data.size_floor ?? null,
        location_confidence: data.location_confidence ?? "unknown",
        zones: data.zones ?? [],
        grid: data.grid ?? {},
        pue: data.pue ?? [],
        data_quality: data.data_quality ?? {},
        hardware: data.hardware ?? null,
        grid_weighting: data.grid_weighting,
        notes: data.notes ?? [],
      };
    } catch (err) {
      return ZERO_UNAVAILABLE(`Emissions sidecar unreachable: ${String(err)}`);
    }
  }

  async estimateBatch(items: EmissionRequest[]): Promise<EmissionResult[]> {
    if (items.length === 0) return [];
    const fallback = this.proc ? null : this.fallback;
    if (fallback) return items.map(item => this.estimateInProcess(fallback, item));
    try {
      const res = await this.request(`${this.baseUrl}/estimate-batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
        signal: AbortSignal.timeout(30000),
      });
      if (!res.ok) return items.map(() => ZERO_UNAVAILABLE(`Sidecar HTTP ${res.status}`));
      const data = (await res.json()) as { ok: boolean; results?: Partial<EmissionResult>[] };
      return (data.results ?? []).map((r) => ({
        ok: Boolean(r.ok),
        error: r.error,
        model_slug: r.model_slug,
        cost_usd: r.cost_usd ?? null,
        co2e_g_low: r.co2e_g_low ?? 0,
        co2e_g_mid: r.co2e_g_mid ?? 0,
        co2e_g_high: r.co2e_g_high ?? 0,
        embodied_g: r.embodied_g ?? 0,
        energy_wh: r.energy_wh ?? 0,
        energy_wh_low: r.energy_wh_low,
        energy_wh_high: r.energy_wh_high,
        size_kind: r.size_kind ?? "unavailable",
        energy_method: r.energy_method,
        size_tier: r.size_tier ?? null,
        size_co2e_g_low: r.size_co2e_g_low,
        size_co2e_g_high: r.size_co2e_g_high,
        size_evidence: r.size_evidence ?? null,
        size_class: r.size_class ?? null,
        size_pairs: r.size_pairs ?? null,
        size_basis: r.size_basis ?? null,
        size_floor: r.size_floor ?? null,
        location_confidence: r.location_confidence ?? "unknown",
        zones: r.zones ?? [],
        grid: r.grid ?? {},
        pue: r.pue ?? [],
        data_quality: r.data_quality ?? {},
        hardware: r.hardware ?? null,
        grid_weighting: r.grid_weighting,
        notes: r.notes ?? [],
      }));
    } catch (err) {
      return items.map(() => ZERO_UNAVAILABLE(`Emissions sidecar unreachable: ${String(err)}`));
    }
  }

  async getSizes(): Promise<Record<string, unknown>> {
    if (this.fallback && !this.proc) return this.fallback.getSizes();
    const res = await this.request(`${this.baseUrl}/sizes`, { signal: AbortSignal.timeout(3000) });
    return (await res.json()) as Record<string, unknown>;
  }

  async setCustomSize(payload: { model: string; total_b?: number; active_b?: number; delete?: boolean }): Promise<Record<string, unknown>> {
    if (this.fallback && !this.proc) return this.fallback.setCustomSize(payload);
    const res = await this.request(`${this.baseUrl}/sizes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(3000),
    });
    return (await res.json()) as Record<string, unknown>;
  }
}
