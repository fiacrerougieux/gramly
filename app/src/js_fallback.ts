import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import usageSpec from "../../data/usage_sources.json";
import type { EmissionRequest, EmissionResult } from "./emissions.ts";
import { EXTRA_MODELS, MODEL_ALIASES, PRICE_ALIASES, PROVIDER_PROFILES } from "./estimator_profiles.ts";

const require = createRequire(import.meta.url);

// Root holds docs/estimator.js and data/*.json in both source checkouts and staged dist/npm/.
const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const DATA_DIR = path.join(REPO_ROOT, "data");

interface EstimatorITResult {
  source?: string;
  method?: string;
  tier: number;
  hw: { cls: string; src: string; nonGpu: boolean };
  itLo: number;
  itMid: number;
  itHi: number;
  emb: number;
}

type GridProfile = (typeof PROVIDER_PROFILES)[""]["defaultGrid"];
type MeterResult = {
  usageLo: number;
  usageMid: number;
  usageHi: number;
  emb: number;
  whLo: number;
  whMid: number;
  whHi: number;
};

interface EstimatorModule {
  providerKey: (provider: string | null) => string | null;
  unsupportedWorkload: (model: string, provider: string | null, workload?: string) => string | null;
  MODELS: Array<unknown[]>;
  MODEL_CAVEATS: Record<string, string>;
  powerWarning: (m: unknown[], it: EstimatorITResult) => string | null;
  sizedModel: (id: string, total: number, active: number, known?: unknown[], sweep?: boolean) => unknown[];
  combineSizeBands: (sizeLo: number, serveLo: number, mid: number, serveHi: number, sizeHi: number) => [number, number];
  meterFootprint: (it: EstimatorITResult, pue: number[], grid: GridProfile["grid"]) => MeterResult;
  estimateQuality: (it: EstimatorITResult, quality: GridProfile["quality"]) => GridProfile["quality"];
  estimateIT: (
    m: unknown[],
    p: Record<string, unknown>,
    out: number,
    u: number,
    c: number,
    gen: number,
    hwSel: string,
    reg?: string,
    batchOv?: number | null,
  ) => EstimatorITResult;
  predDur: (activeB: number, out: number, u: number, c: number, qBits: number, lStar: number) => number;
}

const LOCAL_PROVIDERS = new Set(usageSpec.local_providers);
const MODEL_SUFFIXES = new Set([":free", ":nitro", ":floor", ":exacto", ":extended", ":thinking", ":online"]);

interface ClosedSizesDb {
  _meta?: { caveat?: string };
  price_rule?: { flagship_at_or_above?: number; mid_at_or_above?: number };
  tiers: Record<string, { low: [number, number]; mid: [number, number]; high: [number, number]; class?: string; evidence?: string; basis?: string }>;
  families?: Array<{ pattern: string; before?: string; tier: string }>;
  floors?: Record<string, number>;
  models?: Record<string, string>;
}

interface ListPricesDb {
  models: Record<string, { input?: number; output?: number; cache_read?: number | null; cache_write?: number | null }>;
}

interface AnnualIntensityDb {
  _meta?: { fetched?: string };
  zones: Record<string, { intensity: number; year?: number; source?: string }>;
}

function readJson<T>(filePath: string): T {
  return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

export function normalizeModelSlug(rawModel: string, provider: string | null): string {
  let s = (rawModel || "").trim().toLowerCase();
  if (!s) return "unknown";
  s = s.replace(/\[[^\]]*\]$/, "");
  if (s.startsWith("models/")) s = s.slice("models/".length);
  for (const suf of MODEL_SUFFIXES) {
    if (s.endsWith(suf)) {
      s = s.slice(0, -suf.length);
      break;
    }
  }
  let maker = "";
  let body = s;
  if (s.includes("/")) {
    const idx = s.indexOf("/");
    maker = s.slice(0, idx);
    body = s.slice(idx + 1);
  } else if (s.includes("claude")) {
    maker = "anthropic";
  } else if (/^(gpt-|o1|o3|o4|codex)/.test(s)) {
    maker = "openai";
  } else if (s.includes("gemini")) {
    maker = "google";
  } else if (s.includes("deepseek")) {
    maker = "deepseek";
  } else if (s.includes("qwen")) {
    maker = "qwen";
  } else if (s.includes("llama")) {
    maker = "meta-llama";
  } else if (s.includes("mistral") || s.includes("devstral")) {
    maker = "mistralai";
  } else if (s.includes("minimax")) {
    maker = "minimax";
  } else if (s.includes("kimi")) {
    maker = "moonshotai";
  } else if (s.includes("glm-")) {
    maker = "z-ai";
  } else if (provider) {
    maker = provider.toLowerCase().split(/\s+/)[0] || "";
  }
  // Strip trailing YYYYMMDD / YYYY-MM-DD snapshots and convert claude-sonnet-4-6 -> claude-sonnet-4.6
  body = body.replace(/(?:-\d{8}|-\d{4}-\d{2}-\d{2}|-latest)$/, "");
  if (maker === "anthropic") {
    body = body.replace(/(\d)-(\d)(?=$|-)/g, "$1.$2");
  }
  return maker ? `${maker}/${body}` : body;
}

/**
 * Zero-Python in-process estimator backed directly by parity-tested docs/estimator.js
 * and the repository's curated JSON data tables (no forked physics or constants).
 */
export class JsFallbackEstimator {
  private est: EstimatorModule;
  private sizesDb: ClosedSizesDb;
  private pricesDb: ListPricesDb;
  private annualDb: AnnualIntensityDb;
  private modelsBySlug: Map<string, unknown[]>;
  private providerKeyByLower = new Map(
    Object.keys(PROVIDER_PROFILES).map(key => [key.toLowerCase(), key as keyof typeof PROVIDER_PROFILES]),
  );
  private customSizesPath: string;

  constructor(options?: { customSizesPath?: string }) {
    this.est = require(path.join(REPO_ROOT, "docs", "estimator.js")) as EstimatorModule;
    this.sizesDb = readJson<ClosedSizesDb>(path.join(DATA_DIR, "closed_model_sizes.json"));
    this.pricesDb = readJson<ListPricesDb>(path.join(DATA_DIR, "list_prices.json"));
    this.annualDb = readJson<AnnualIntensityDb>(path.join(DATA_DIR, "annual_intensity.json"));
    this.customSizesPath =
      options?.customSizesPath ??
      process.env.CUSTOM_SIZES_PATH ??
      path.resolve(import.meta.dirname, "..", "data", "custom_sizes.json");

    this.modelsBySlug = new Map<string, unknown[]>();
    for (const m of [...this.est.MODELS, ...EXTRA_MODELS]) {
      const slug = String(m[1] || "").toLowerCase();
      if (slug) this.modelsBySlug.set(slug, m);
    }
  }

  private loadCustomSizes(): Record<string, { total_b: number; active_b: number }> {
    if (!fs.existsSync(this.customSizesPath)) return {};
    try {
      const parsed = JSON.parse(fs.readFileSync(this.customSizesPath, "utf8"));
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
    } catch {
      return {};
    }
  }

  private saveCustomSizes(sizes: Record<string, { total_b: number; active_b: number }>): void {
    fs.mkdirSync(path.dirname(this.customSizesPath), { recursive: true });
    const sorted: Record<string, { total_b: number; active_b: number }> = {};
    for (const k of Object.keys(sizes).sort()) sorted[k] = sizes[k];
    fs.writeFileSync(this.customSizesPath, JSON.stringify(sorted, null, 2) + "\n", "utf8");
  }

  health(): Record<string, unknown> {
    return {
      ok: true,
      backend: "js-fallback",
      version: this.annualDb._meta?.fetched ? `js-${this.annualDb._meta.fetched}` : "js-fallback",
      models: this.modelsBySlug.size,
      live_grid: false,
    };
  }

  getSizes(): Record<string, unknown> {
    return {
      ok: true,
      backend: "js-fallback",
      tiers: this.sizesDb.tiers || {},
      custom: this.loadCustomSizes(),
      caveat: this.sizesDb._meta?.caveat || "",
    };
  }

  setCustomSize(payload: { model: string; total_b?: number; active_b?: number; delete?: boolean }): Record<string, unknown> {
    const model = String(payload.model || "").trim();
    if (!model) return { ok: false, error: "model is required" };
    const custom = this.loadCustomSizes();
    if (payload.delete) {
      delete custom[model];
    } else {
      const total_b = Number(payload.total_b);
      const active_b = Number(payload.active_b);
      if (!Number.isFinite(total_b) || !Number.isFinite(active_b) || total_b <= 0 || active_b <= 0 || active_b > total_b) {
        return { ok: false, error: "total_b >= active_b > 0 required" };
      }
      custom[model] = { total_b, active_b };
    }
    this.saveCustomSizes(custom);
    return { ok: true, custom };
  }

  /** Listed IDs can end in a date or "-latest". Removing it would point to another model. */
  private listedModelId(rawModel: string): string | null {
    const id = rawModel.trim().toLowerCase().replace(/\[[^\]]*\]$/, "");
    return id.includes("/") && (Object.hasOwn(this.pricesDb.models, id) || this.modelsBySlug.has(id)) ? id : null;
  }

  private listPrice(slug: string) {
    const prices = this.pricesDb.models;
    if (Object.hasOwn(prices, slug)) return prices[slug];
    const key = Object.hasOwn(PRICE_ALIASES, slug) ? PRICE_ALIASES[slug] : null;
    return key ? prices[key] : undefined;
  }

  private callCostUsd(slug: string, promptTokens: number, cachedTokens: number, cacheWriteTokens: number, outTokens: number): number | null {
    const p = this.listPrice(slug);
    if (!p) return null;
    const pIn = Number(p.input ?? 0);
    const pOut = Number(p.output ?? 0);
    const pRead = p.cache_read != null ? Number(p.cache_read) : pIn;
    const pWrite = p.cache_write != null ? Number(p.cache_write) : pIn;
    const uncached = Math.max(0, promptTokens - cachedTokens - cacheWriteTokens);
    return (uncached * pIn + cachedTokens * pRead + cacheWriteTokens * pWrite + outTokens * pOut) / 1_000_000;
  }

  private resolveProvider(providerName: string | null, createdAt: string | null, slug: string) {
    const provider = this.providerKeyByLower.get(providerName?.toLowerCase() ?? "") ?? "";
    const { defaultGrid, dated, gemini, hwMoe, hwDen, chip } = PROVIDER_PROFILES[provider];
    const day = createdAt?.slice(0, 10);
    const profile = (day?.length === 10 && dated.find(row => row.since <= day)) || defaultGrid;
    const hardware = gemini && slug.startsWith("google/gemini-")
      ? { ...gemini, hwSource: "gemini_tpu_assumption" }
      : { hwMoe, hwDen };
    return { ...profile, ...hardware, provider, tag: provider.toLowerCase(), chip };
  }

  private resolveClosedTier(slug: string, createdAt: string | null): string {
    if (this.sizesDb.models?.[slug]) return this.sizesDb.models[slug];
    const day = createdAt ? createdAt.slice(0, 10) : null;
    for (const rule of this.sizesDb.families ?? []) {
      if (rule.before && (!day || day >= rule.before)) continue;
      if (new RegExp(rule.pattern, "i").test(slug)) return rule.tier;
    }
    const pOut = this.listPrice(slug)?.output;
    if (typeof pOut === "number") {
      const fCut = this.sizesDb.price_rule?.flagship_at_or_above ?? 20.0;
      const mCut = this.sizesDb.price_rule?.mid_at_or_above ?? 5.0;
      if (pOut >= fCut) return "flagship";
      if (pOut >= mCut) return "mid";
      return "small";
    }
    return "unknown";
  }

  private tierPairs(tier: string, slug: string): { low: [number, number]; mid: [number, number]; high: [number, number] } {
    const row = this.sizesDb.tiers[tier] ?? this.sizesDb.tiers.unknown;
    const floor = this.sizesDb.floors?.[slug] ?? 0;
    const clamp = (pair: [number, number]): [number, number] => [Math.max(pair[0], floor), pair[1]];
    return { low: clamp(row.low), mid: clamp(row.mid), high: clamp(row.high) };
  }

  private runOnePair(
    modelTuple: unknown[],
    prov: ReturnType<JsFallbackEstimator["resolveProvider"]>,
    out: number,
    uncached: number,
    cached: number,
    genTimeMs: number | null,
  ) {
    const activeB = Number(modelTuple[3]);
    const qBits = Number(modelTuple[4]);
    const lStar = Number(modelTuple[6]);
    const predS = this.est.predDur(activeB, out, uncached, cached, qBits, lStar);
    const measuredS = genTimeMs && genTimeMs > 0 ? genTimeMs / 1000 : 0;
    // A fully cached call without output has no predicted duration to cap the measurement.
    const genS = measuredS && predS > 0 ? Math.min(measuredS, predS) : measuredS || predS;

    const it = this.est.estimateIT(modelTuple, prov, out, uncached, cached, genS, "auto", "single_node");

    const gridMap: Record<string, [number, string | null]> = {};
    for (const z of prov.zones) {
      // The grid map lists the original grid factors. Only the energy calculation
      // uses the blend with any behind-the-meter generation at the call date.
      const meta = this.annualDb.zones[z];
      gridMap[z] = [Math.round(meta.intensity * 10) / 10, `fallback-${meta.source}-${meta.year}`];
    }

    return {
      ...this.est.meterFootprint(it, prov.pueBand, prov.grid),
      quality: this.est.estimateQuality(it, prov.quality),
      gridMap,
      hwCls: it.hw.cls,
      energyMethod: it.method,
      powerWarning: this.est.powerWarning(modelTuple, it),
    };
  }

  estimate(req: EmissionRequest): EmissionResult {
    const rawModel = String(req.model || "unknown");
    const rawProv = req.provider ? String(req.provider).trim() : null;
    if (rawProv && LOCAL_PROVIDERS.has(rawProv.toLowerCase())) {
      return {
        ok: true,
        co2e_g_low: 0,
        co2e_g_mid: 0,
        co2e_g_high: 0,
        embodied_g: 0,
        energy_wh: 0,
        size_kind: "none",
        location_confidence: "none",
        notes: ["Local inference excluded from cloud estimates."],
      };
    }

    const reason = this.est.unsupportedWorkload(rawModel, rawProv, req.workload);
    if (reason) throw new Error(`Unsupported workload: ${reason}. The estimator covers text generation only.`);
    const normalized = this.listedModelId(rawModel) ?? normalizeModelSlug(rawModel, rawProv);
    const slug = Object.hasOwn(MODEL_ALIASES, normalized) ? MODEL_ALIASES[normalized] : normalized;
    const promptTokens = Math.max(0, Math.trunc(Number(req.input_tokens || 0)));
    const cachedTokens = Math.min(promptTokens, Math.max(0, Math.trunc(Number(req.cache_read_tokens || 0))));
    const cacheWriteTokens = Math.min(
      promptTokens - cachedTokens,
      Math.max(0, Math.trunc(Number(req.cache_write_tokens || 0))),
    );
    const outTokens = Math.max(0, Math.trunc(Number(req.output_tokens || 0)));
    const uncachedTokens = Math.max(0, promptTokens - cachedTokens);
    const genMs = req.generation_time_ms != null ? Number(req.generation_time_ms) : null;
    const createdAt = req.created_at ?? null;

    const costUsd = this.callCostUsd(slug, promptTokens, cachedTokens, cacheWriteTokens, outTokens);

    if (promptTokens === 0 && outTokens === 0) {
      return {
        ok: true,
        model_slug: slug,
        cost_usd: 0,
        co2e_g_low: 0,
        co2e_g_mid: 0,
        co2e_g_high: 0,
        embodied_g: 0,
        energy_wh: 0,
        energy_wh_low: 0,
        energy_wh_high: 0,
        size_kind: "none",
        size_tier: null,
        size_co2e_g_low: 0,
        size_co2e_g_high: 0,
        size_evidence: null,
        size_class: null,
        size_pairs: null,
        size_basis: null,
        size_floor: null,
        location_confidence: "none",
        zones: [],
        grid: {},
        pue: [],
        data_quality: {},
        hardware: null,
        notes: ["Zero tokens"],
      };
    }

    // A model maker does not identify the serving provider.
    const prov = this.resolveProvider(this.est.providerKey(rawProv), createdAt, slug);
    const custom = this.loadCustomSizes();
    const override = custom[slug] ?? custom[rawModel];
    const totalB = req.total_b ?? override?.total_b;
    const activeB = req.active_b ?? override?.active_b;

    const notes: string[] = [];
    let res: ReturnType<JsFallbackEstimator["runOnePair"]>;
    let sizeKind = "published";
    let sizeTier: string | null = null;
    let sizeCo2Low = 0;
    let sizeCo2High = 0;
    let sizeEvidence: string | null = null;
    let sizeClass: string | null = null;
    let sizePairs: { low: [number, number]; mid: [number, number]; high: [number, number] } | null = null;
    let sizeBasis: string | null = null;
    let sizeFloor: number | null = null;

    if (totalB != null && activeB != null) {
      sizeKind = "custom";
      sizeTier = `custom (${totalB}B/${activeB}B)`;
      res = this.runOnePair(this.est.sizedModel(slug, Number(totalB), Number(activeB), this.modelsBySlug.get(slug)), prov, outTokens, uncachedTokens, cachedTokens, genMs);
      sizeCo2Low = res.usageMid;
      sizeCo2High = res.usageMid;
      notes.push(`Custom model size override (${totalB}B total / ${activeB}B active).`);
    } else if (this.modelsBySlug.has(slug)) {
      const m = this.modelsBySlug.get(slug)!;
      sizeKind = "published";
      res = this.runOnePair(m, prov, outTokens, uncachedTokens, cachedTokens, genMs);
      sizeCo2Low = res.usageMid;
      sizeCo2High = res.usageMid;
      notes.push("Published open-weight model parameter counts.");
      if (Object.hasOwn(this.est.MODEL_CAVEATS, slug)) notes.push(this.est.MODEL_CAVEATS[slug]);
    } else {
      sizeKind = "estimated";
      sizeTier = this.resolveClosedTier(slug, createdAt);
      const row = this.sizesDb.tiers[sizeTier] ?? this.sizesDb.tiers.unknown;
      const pairs = this.tierPairs(sizeTier, slug);
      const run = ([total, active]: [number, number]) =>
        this.runOnePair(this.est.sizedModel(slug, total, active, undefined, true), prov,
          outTokens, uncachedTokens, cachedTokens, genMs);
      const rLo = run(pairs.low), rMid = run(pairs.mid), rHi = run(pairs.high);
      const [uLo, uHi] = this.est.combineSizeBands(rLo.usageMid, rMid.usageLo, rMid.usageMid, rMid.usageHi, rHi.usageMid);
      const [whLo, whHi] = this.est.combineSizeBands(rLo.whMid, rMid.whLo, rMid.whMid, rMid.whHi, rHi.whMid);
      res = { ...rMid, usageLo: uLo, usageHi: uHi, whLo, whHi };
      sizeCo2Low = rLo.usageMid;
      sizeCo2High = rHi.usageMid;
      sizeEvidence = row.evidence ?? (["flagship", "mid", "small"].includes(sizeTier) ? "price class" : "unclassified");
      sizeClass = row.class ?? sizeTier;
      sizePairs = pairs;
      sizeBasis = row.basis ?? "";
      sizeFloor = this.sizesDb.floors?.[slug] ?? null;
      notes.push(`Estimated closed-model size (tier: ${sizeTier}); size & serving spreads combined in quadrature.`);
    }

    if (res.powerWarning) notes.push(res.powerWarning);
    notes.push("Estimated with built-in JS fallback (docs/estimator.js, offline annual grids; install Python 3.11+ for full sidecar parity and live grid keys).");
    if ("annualSpan" in prov) {
      notes.push("Unconfirmed placement. The grid range includes all annual factors.");
    }
    if ("alternative" in prov.grid) {
      notes.push("Workspace infrastructure uncertain. Interval includes AWS and unknown facility scenarios.");
    }
    if (prov.gridWeighting === "capacity_prior") {
      notes.push("Grid midpoint weighted by operating-capacity prior (range spans full min-max candidate envelope).");
    }

    return {
      ok: true,
      model_slug: slug,
      cost_usd: costUsd,
      co2e_g_low: res.usageLo,
      co2e_g_mid: res.usageMid,
      co2e_g_high: res.usageHi,
      embodied_g: res.emb,
      energy_wh: res.whMid,
      energy_wh_low: res.whLo,
      energy_wh_high: res.whHi,
      size_kind: sizeKind,
      size_tier: sizeTier,
      size_co2e_g_low: sizeCo2Low,
      size_co2e_g_high: sizeCo2High,
      size_evidence: sizeEvidence,
      size_class: sizeClass,
      size_pairs: sizePairs,
      size_basis: sizeBasis,
      size_floor: sizeFloor,
      location_confidence: prov.conf,
      zones: prov.zones,
      grid: res.gridMap,
      pue: prov.pueBand.map((x) => Math.round(x * 1000) / 1000),
      data_quality: res.quality,
      hardware: res.hwCls,
      grid_weighting: prov.gridWeighting,
      energy_method: res.energyMethod,
      notes,
    };
  }

  estimateBatch(items: EmissionRequest[]): EmissionResult[] {
    return items.map((it) => this.estimate(it));
  }
}
