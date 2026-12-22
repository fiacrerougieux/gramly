import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import type { EmissionRequest, EmissionResult } from "./emissions.ts";

const require = createRequire(import.meta.url);

// Root holds docs/estimator.js and data/*.json in both source checkouts and staged dist/npm/.
const REPO_ROOT = path.resolve(import.meta.dir, "..", "..");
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

interface EstimatorModule {
  MODELS: Array<unknown[]>;
  PROV: Array<Record<string, unknown>>;
  HW: Record<string, Record<string, unknown>>;
  ZI: Record<string, number>;
  CLOUD: Record<string, string>;
  GR: Record<string, string[]>;
  GR_W: Record<string, Record<string, number>>;
  PUE_CLS: Record<string, [number, number, number]>;
  PUE_DEF: [number, number, number];
  MODEL_CAVEATS: Record<string, string>;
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
  blendZone: (z: string, btm: Record<string, unknown> | null) => [number, number, number];
  predDur: (activeB: number, out: number, u: number, c: number, qBits: number, lStar: number) => number;
  combineLogRss: (mid: number, factors: Array<[number, number, number]>) => [number, number];
  mean: (arr: number[]) => number;
  wMean: (vals: number[], weights: number[]) => number;
}

const LOCAL_PROVIDERS = new Set(["ollama", "lmstudio", "lm-studio", "local", "vllm", "llama.cpp", "llamacpp"]);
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

interface ProviderZonesDb {
  groups: Record<string, string[]>;
  group_weights?: Record<string, Record<string, number>>;
  providers: Record<string, Record<string, unknown>>;
}

interface ProviderHardwareDb {
  provider_defaults?: Record<string, { large_moe?: unknown; dense_or_small?: unknown }>;
  global_fallback?: { large_moe?: unknown; dense_or_small?: unknown };
}

interface AnnualIntensityDb {
  _meta?: { fetched?: string };
  zones: Record<string, { intensity: number; year?: number; source?: string }>;
}

function readJson<T>(filePath: string): T {
  return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

function normalizeHwMix(raw: unknown): Record<string, number> {
  if (!raw) return { h100: 1 };
  if (typeof raw === "string") return { [raw]: 1 };
  if (Array.isArray(raw)) {
    const out: Record<string, number> = {};
    for (const item of raw) {
      if (Array.isArray(item) && item.length === 2) {
        out[String(item[0])] = Number(item[1]);
      }
    }
    return Object.keys(out).length ? out : { h100: 1 };
  }
  if (typeof raw === "object") {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      const n = Number(v);
      if (Number.isFinite(n) && n > 0) out[k] = n;
    }
    return Object.keys(out).length ? out : { h100: 1 };
  }
  return { h100: 1 };
}

function normalizeModelSlug(rawModel: string, provider: string | null): string {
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

function combineBandsQuadrature(
  sizeLoMid: number,
  serveLo: number,
  mid: number,
  serveHi: number,
  sizeHiMid: number,
): [number, number] {
  if (mid <= 0) return [0, Math.max(serveHi, sizeHiMid, 0)];
  const loServe = serveLo > 0 && serveLo < mid ? Math.log(mid / serveLo) : 0;
  const hiServe = serveHi > mid ? Math.log(serveHi / mid) : 0;
  const loSize = sizeLoMid > 0 && sizeLoMid < mid ? Math.log(mid / sizeLoMid) : 0;
  const hiSize = sizeHiMid > mid ? Math.log(sizeHiMid / mid) : 0;
  const lo = serveLo <= 0 || sizeLoMid <= 0 ? 0 : mid * Math.exp(-Math.hypot(loServe, loSize));
  const hi = mid * Math.exp(Math.hypot(hiServe, hiSize));
  return [lo, hi];
}

/**
 * Zero-Python in-process estimator backed directly by parity-tested docs/estimator.js
 * and the repository's curated JSON data tables (no forked physics or constants).
 */
export class JsFallbackEstimator {
  private est: EstimatorModule;
  private sizesDb: ClosedSizesDb;
  private pricesDb: ListPricesDb;
  private zonesDb: ProviderZonesDb;
  private hwDb: ProviderHardwareDb;
  private annualDb: AnnualIntensityDb;
  private modelsBySlug: Map<string, unknown[]>;
  private providerKeyByLower: Map<string, string>;
  private customSizesPath: string;

  constructor(options?: { customSizesPath?: string }) {
    this.est = require(path.join(REPO_ROOT, "docs", "estimator.js")) as EstimatorModule;
    this.sizesDb = readJson<ClosedSizesDb>(path.join(DATA_DIR, "closed_model_sizes.json"));
    this.pricesDb = readJson<ListPricesDb>(path.join(DATA_DIR, "list_prices.json"));
    this.zonesDb = readJson<ProviderZonesDb>(path.join(DATA_DIR, "provider_zones.json"));
    this.hwDb = readJson<ProviderHardwareDb>(path.join(DATA_DIR, "provider_hardware.json"));
    this.annualDb = readJson<AnnualIntensityDb>(path.join(DATA_DIR, "annual_intensity.json"));
    this.customSizesPath =
      options?.customSizesPath ??
      process.env.CUSTOM_SIZES_PATH ??
      path.resolve(import.meta.dir, "..", "data", "custom_sizes.json");

    this.modelsBySlug = new Map<string, unknown[]>();
    for (const m of this.est.MODELS) {
      const slug = String(m[1] || "").toLowerCase();
      if (slug) this.modelsBySlug.set(slug, m);
    }
    this.providerKeyByLower = new Map<string, string>();
    for (const k of Object.keys(this.zonesDb.providers)) {
      this.providerKeyByLower.set(k.toLowerCase(), k);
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
      models: this.est.MODELS.length,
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

  private callCostUsd(slug: string, promptTokens: number, cachedTokens: number, cacheWriteTokens: number, outTokens: number): number | null {
    const p = this.pricesDb.models?.[slug];
    if (!p) return null;
    const pIn = Number(p.input ?? 0);
    const pOut = Number(p.output ?? 0);
    const pRead = p.cache_read != null ? Number(p.cache_read) : pIn;
    const pWrite = p.cache_write != null ? Number(p.cache_write) : pIn;
    const uncached = Math.max(0, promptTokens - cachedTokens - cacheWriteTokens);
    return (uncached * pIn + cachedTokens * pRead + cacheWriteTokens * pWrite + outTokens * pOut) / 1_000_000;
  }

  private resolveProvider(providerName: string | null, createdAt: string | null): {
    name: string;
    tag: string;
    conf: string;
    pue: number;
    pueBand: [number, number, number];
    pueSrc: string;
    puePub: boolean;
    zones: string[];
    zw: Record<string, number> | null;
    hwMoe: Record<string, number>;
    hwDen: Record<string, number>;
    chip: string | null;
    btm: Record<string, unknown> | null;
    gridWeighting: string;
  } {
    const canonicalName = providerName ? this.providerKeyByLower.get(providerName.toLowerCase()) ?? providerName : "Unknown";
    const entry = this.zonesDb.providers[canonicalName] ?? { zones: ["@GLOBAL"], confidence: "unknown" };
    const rawZones = Array.isArray(entry.zones) ? (entry.zones as string[]) : ["@GLOBAL"];
    const dateDay = createdAt ? createdAt.slice(0, 10) : null;
    const zoneDates = (entry.zone_dates as Record<string, { start_date?: string; end_date?: string }> | undefined) ?? null;

    // Expand groups and cloud region IDs
    const resolved: string[] = [];
    const seen = new Set<string>();
    for (const rz of rawZones) {
      if (dateDay && zoneDates?.[rz]) {
        const zd = zoneDates[rz];
        if (zd.start_date && dateDay < zd.start_date) continue;
        if (zd.end_date && dateDay > zd.end_date) continue;
      }
      const list = rz.startsWith("@") ? (this.zonesDb.groups[rz.slice(1)] ?? this.est.GR[rz.slice(1)] ?? []) : [rz];
      for (const z of list) {
        const mapped = z.includes(":") ? (this.est.CLOUD[z] ?? z) : z;
        if (!seen.has(mapped) && this.est.ZI[mapped] !== undefined) {
          seen.add(mapped);
          resolved.push(mapped);
        }
      }
    }
    const zones = resolved.length ? resolved : ["US-MIDA-PJM"];

    // Operating-capacity midpoint weights for macro groups or explicit zone_weights
    let zw: Record<string, number> | null = null;
    let gridWeighting = "equal";
    if (entry.zone_weights && typeof entry.zone_weights === "object") {
      zw = {};
      for (const [k, v] of Object.entries(entry.zone_weights as Record<string, unknown>)) {
        const mapped = k.includes(":") ? (this.est.CLOUD[k] ?? k) : k;
        zw[mapped] = Number(v);
      }
      gridWeighting = "capacity_prior";
    } else if (rawZones.length === 1 && rawZones[0].startsWith("@")) {
      const gname = rawZones[0].slice(1);
      const gw = this.zonesDb.group_weights?.[gname] ?? this.est.GR_W?.[gname];
      if (gw) {
        zw = { ...gw };
        gridWeighting = "capacity_prior";
      }
    }

    // PUE band
    let pueBand: [number, number, number] = this.est.PUE_DEF;
    let pueSrc = "default_band";
    let puePub = false;
    if (Array.isArray(entry.pue_band) && entry.pue_band.length === 3) {
      pueBand = [Number(entry.pue_band[0]), Number(entry.pue_band[1]), Number(entry.pue_band[2])];
      pueSrc = "published";
      puePub = true;
    } else if (typeof entry.pue === "number") {
      const p = entry.pue;
      pueBand = [Math.max(1.0, p - 0.04), p, p + 0.06];
      pueSrc = "published";
      puePub = true;
    } else if (typeof entry.pue_class === "string" && this.est.PUE_CLS[entry.pue_class]) {
      pueBand = this.est.PUE_CLS[entry.pue_class];
      pueSrc = `class:${entry.pue_class}`;
    }

    // Hardware defaults
    const pdef = this.hwDb.provider_defaults?.[canonicalName] ?? this.hwDb.global_fallback ?? {};
    const hwMoe = normalizeHwMix(pdef.large_moe);
    const hwDen = normalizeHwMix(pdef.dense_or_small);

    // Optional behind-the-meter gas blend
    let btm: Record<string, unknown> | null = null;
    if (entry.btm && typeof entry.btm === "object") {
      const b = entry.btm as Record<string, unknown>;
      btm = {
        zones: new Set(Array.isArray(b.zones) ? (b.zones as string[]) : []),
        f: Array.isArray(b.f_btm) ? b.f_btm : [0, 0],
        efLife: Array.isArray(b.ef_lifecycle) ? b.ef_lifecycle : [490, 490, 490],
        efDir: Array.isArray(b.ef_direct) ? b.ef_direct : [370, 370, 370],
      };
    }

    const chip = typeof entry.chip === "string" ? entry.chip : null;
    const tag = `${canonicalName.toLowerCase().replace(/\s+/g, "-")}/default`;
    return {
      name: canonicalName,
      tag,
      conf: String(entry.confidence ?? "unknown"),
      pue: pueBand[1],
      pueBand,
      pueSrc,
      puePub,
      zones,
      zw,
      hwMoe,
      hwDen,
      chip,
      btm,
      gridWeighting,
    };
  }

  private resolveClosedTier(slug: string, createdAt: string | null): string {
    if (this.sizesDb.models?.[slug]) return this.sizesDb.models[slug];
    const day = createdAt ? createdAt.slice(0, 10) : null;
    for (const rule of this.sizesDb.families ?? []) {
      if (rule.before && day && day >= rule.before) continue;
      if (new RegExp(rule.pattern, "i").test(slug)) return rule.tier;
    }
    const pOut = this.pricesDb.models?.[slug]?.output;
    if (typeof pOut === "number" && pOut > 0) {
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
  ): {
    usageLo: number;
    usageMid: number;
    usageHi: number;
    emb: number;
    whLo: number;
    whMid: number;
    whHi: number;
    gridMap: Record<string, [number, string | null]>;
    hwCls: string;
    tier: number;
    energyMethod?: string;
  } {
    const activeB = Number(modelTuple[3]);
    const qBits = Number(modelTuple[4]);
    const lStar = Number(modelTuple[6]);
    const predS = this.est.predDur(activeB, out, uncached, cached, qBits, lStar);
    const genS = genTimeMs && genTimeMs > 0 ? Math.min(genTimeMs / 1000, predS) : predS;

    const it = this.est.estimateIT(modelTuple, prov, out, uncached, cached, genS, "auto", "single_node");

    const gridMap: Record<string, [number, string | null]> = {};
    const zLos: number[] = [];
    const zMids: number[] = [];
    const zHis: number[] = [];
    const zWeights: number[] = [];

    for (const z of prov.zones) {
      const base = this.est.ZI[z] ?? 415;
      const [lo, md, hi] = prov.btm ? this.est.blendZone(z, prov.btm) : [base, base, base];
      zLos.push(lo);
      zMids.push(md);
      zHis.push(hi);
      zWeights.push(prov.zw?.[z] ?? 0);
      const meta = this.annualDb.zones[z];
      const src = meta ? `fallback-${meta.source ?? "annual"}-${meta.year ?? ""}` : "fallback-annual";
      gridMap[z] = [Math.round(md * 10) / 10, src];
    }

    const gLo = Math.min(...zLos);
    const gHi = Math.max(...zHis);
    const wSum = zWeights.reduce((a, b) => a + b, 0);
    const gMid = prov.zw && wSum > 0 ? this.est.wMean(zMids, zWeights) : this.est.mean(zMids);

    const uMid = ((it.itMid * prov.pueBand[1]) / 1000) * gMid;
    const [uLo, uHi] = this.est.combineLogRss(uMid, [
      [it.itLo, it.itMid, it.itHi],
      prov.pueBand,
      [gLo, gMid, gHi],
    ]);

    return {
      usageLo: uLo,
      usageMid: uMid,
      usageHi: uHi,
      emb: it.emb,
      whLo: it.itLo,
      whMid: it.itMid,
      whHi: it.itHi,
      gridMap,
      hwCls: it.hw.cls,
      tier: it.tier,
      energyMethod: it.method,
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

    const slug = normalizeModelSlug(rawModel, rawProv);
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

    // Default provider inference when omitted (mirrors usage_import.py / report.py)
    let effectiveProv = rawProv;
    if (!effectiveProv) {
      if (slug.startsWith("anthropic/")) effectiveProv = "Anthropic";
      else if (slug.startsWith("openai/")) effectiveProv = "OpenAI";
      else if (slug.startsWith("google/")) effectiveProv = "Google";
      else if (slug.startsWith("deepseek/")) effectiveProv = "DeepSeek";
      else if (slug.startsWith("mistralai/")) effectiveProv = "Mistral";
      else if (slug.startsWith("x-ai/")) effectiveProv = "xAI";
    }
    const prov = this.resolveProvider(effectiveProv, createdAt);
    const custom = this.loadCustomSizes();
    const override = custom[slug] ?? custom[rawModel];
    const totalB = req.total_b ?? override?.total_b;
    const activeB = req.active_b ?? override?.active_b;

    const syntheticTuple = (tb: number, ab: number, bits = 16): unknown[] => [
      slug,
      slug,
      tb,
      ab,
      bits,
      ab < 0.99 * tb ? "moe" : "dense",
      35000,
      128000,
      null,
      null,
    ];

    const notes: string[] = [];
    let res: {
      usageLo: number;
      usageMid: number;
      usageHi: number;
      emb: number;
      whLo: number;
      whMid: number;
      whHi: number;
      gridMap: Record<string, [number, string | null]>;
      hwCls: string;
      tier: number;
      energyMethod?: string;
    };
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
      res = this.runOnePair(syntheticTuple(Number(totalB), Number(activeB), 16), prov, outTokens, uncachedTokens, cachedTokens, genMs);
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
      if (this.est.MODEL_CAVEATS?.[slug]) notes.push(this.est.MODEL_CAVEATS[slug]);
    } else {
      sizeKind = "estimated";
      sizeTier = this.resolveClosedTier(slug, createdAt);
      const row = this.sizesDb.tiers[sizeTier] ?? this.sizesDb.tiers.unknown;
      const pairs = this.tierPairs(sizeTier, slug);
      const rLo = this.runOnePair(syntheticTuple(pairs.low[0], pairs.low[1], 16), prov, outTokens, uncachedTokens, cachedTokens, genMs);
      const rMid = this.runOnePair(syntheticTuple(pairs.mid[0], pairs.mid[1], 16), prov, outTokens, uncachedTokens, cachedTokens, genMs);
      const rHi = this.runOnePair(syntheticTuple(pairs.high[0], pairs.high[1], 16), prov, outTokens, uncachedTokens, cachedTokens, genMs);
      const [uLo, uHi] = combineBandsQuadrature(rLo.usageMid, rMid.usageLo, rMid.usageMid, rMid.usageHi, rHi.usageMid);
      const [whLo, whHi] = combineBandsQuadrature(rLo.whMid, rMid.whLo, rMid.whMid, rMid.whHi, rHi.whMid);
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

    notes.push("Estimated with built-in JS fallback (docs/estimator.js, offline annual grids; install Python 3.11+ for full sidecar parity and live grid keys).");
    if (prov.gridWeighting === "capacity_prior") {
      notes.push("Grid midpoint weighted by operating-capacity prior (range spans full min-max candidate envelope).");
    }

    const dqLoc = prov.conf === "official" ? 2 : prov.conf === "unknown" ? 5 : 3;
    const dq = {
      energy: res.tier <= 2 ? 2 : 3,
      grid: Math.max(3, dqLoc),
      location: dqLoc,
      PUE: prov.puePub ? 2 : 3,
      hardware: 3,
      model_size: sizeKind === "published" ? 1 : sizeKind === "custom" ? 2 : 4,
      embodied: 3,
    };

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
      data_quality: dq,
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
