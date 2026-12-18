import { spawn, type ChildProcess } from "node:child_process";
import path from "node:path";

export interface EmissionRequest {
  id?: string;
  agent?: string;
  model: string;
  provider?: string | null;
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
export class EmissionsClient {
  private baseUrl: string;
  private proc: ChildProcess | null = null;
  private port: number;
  private started = false;

  constructor(options?: { baseUrl?: string; port?: number }) {
    this.port = options?.port ?? Number(process.env.EMISSIONS_PORT || 8787);
    this.baseUrl = options?.baseUrl ?? process.env.EMISSIONS_URL ?? `http://127.0.0.1:${this.port}`;
  }

  async start(): Promise<boolean> {
    if (this.started && (await this.isHealthy())) return true;
    if (await this.isHealthy()) {
      this.started = true;
      return true;
    }

    const scriptPath = path.resolve(import.meta.dir, "..", "sidecar", "emissions_server.py");
    const pythonBin = process.env.PYTHON_BIN || "python3";

    this.proc = spawn(pythonBin, [scriptPath], {
      env: { ...process.env, EMISSIONS_PORT: String(this.port) },
      stdio: ["ignore", "pipe", "pipe"],
    });

    this.proc.on("exit", () => {
      this.proc = null;
      this.started = false;
    });

    // Wait up to 4 seconds for sidecar health
    const deadline = Date.now() + 4000;
    while (Date.now() < deadline) {
      if (await this.isHealthy()) {
        this.started = true;
        return true;
      }
      await Bun.sleep(100);
    }
    return false;
  }

  stop(): void {
    if (this.proc) {
      this.proc.kill("SIGTERM");
      this.proc = null;
    }
    this.started = false;
  }

  async isHealthy(): Promise<boolean> {
    try {
      const res = await fetch(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(800) });
      return res.ok;
    } catch {
      return false;
    }
  }

  async health(): Promise<Record<string, unknown>> {
    try {
      const res = await fetch(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (!res.ok) return { ok: false, status: res.status };
      return (await res.json()) as Record<string, unknown>;
    } catch (err) {
      return { ok: false, error: String(err) };
    }
  }

  async estimate(req: EmissionRequest): Promise<EmissionResult> {
    try {
      const res = await fetch(`${this.baseUrl}/estimate`, {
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
        size_tier: data.size_tier ?? null,
        location_confidence: data.location_confidence ?? "unknown",
        zones: data.zones ?? [],
        grid: data.grid ?? {},
        pue: data.pue ?? [],
        data_quality: data.data_quality ?? {},
        hardware: data.hardware ?? null,
        notes: data.notes ?? [],
      };
    } catch (err) {
      return ZERO_UNAVAILABLE(`Emissions sidecar unreachable: ${String(err)}`);
    }
  }

  async estimateBatch(items: EmissionRequest[]): Promise<EmissionResult[]> {
    if (items.length === 0) return [];
    try {
      const res = await fetch(`${this.baseUrl}/estimate-batch`, {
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
        size_tier: r.size_tier ?? null,
        location_confidence: r.location_confidence ?? "unknown",
        zones: r.zones ?? [],
        grid: r.grid ?? {},
        pue: r.pue ?? [],
        data_quality: r.data_quality ?? {},
        hardware: r.hardware ?? null,
        notes: r.notes ?? [],
      }));
    } catch (err) {
      return items.map(() => ZERO_UNAVAILABLE(`Emissions sidecar unreachable: ${String(err)}`));
    }
  }

  async getSizes(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/sizes`, { signal: AbortSignal.timeout(3000) });
    return (await res.json()) as Record<string, unknown>;
  }

  async setCustomSize(payload: { model: string; total_b?: number; active_b?: number; delete?: boolean }): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/sizes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(3000),
    });
    return (await res.json()) as Record<string, unknown>;
  }
}
