import fs from "node:fs";
import hardwareDb from "../../../data/provider_hardware.json";
import optInHardware from "../../../data/opt_in_hardware.json";
import spec from "../../../data/usage_sources.json";
import { ESTIMATOR_REVISION } from "../estimator_profiles.ts";
import { discoverUsage, hash, native, parseUsage, usageRoots, type NativeAgent } from "./usage.ts";
import type { AppDatabase, SessionRow } from "../db.ts";
import type { EmissionRequest, EmissionResult, EmissionsClient } from "../emissions.ts";
import { antigravityRoots, discoverAntigravityFiles, parseAntigravityFile } from "./antigravity.ts";
import { claudeCodeRoots, discoverClaudeCodeFiles, parseClaudeCodeFile } from "./claude-code.ts";
import { codexRoots, discoverCodexFiles, parseCodexFile } from "./codex.ts";
import { discoverGeminiCliFiles, geminiCliRoots, parseGeminiCliFile } from "./gemini-cli.ts";
import { discoverOpenCodeFiles, opencodeRoots, parseOpenCodeFile } from "./opencode.ts";
import { discoverPiFiles, parsePiFile, piRoots } from "./pi.ts";
import { replyMs, speedKey, speedSamples, speedTable, type SpeedSample, type SpeedTable } from "./speeds.ts";
import type { AgentKind, AgentScanSummary, DiscoveredFile, ParsedSession } from "./types.ts";

const hardwareSpecs: Record<string, { rack_profile: string }> = { ...hardwareDb.hardware, ...optInHardware.hardware };

export function sessionRackProfile(hardware: Set<string>): string | null {
  const racks = new Set<string>();
  for (const cls of hardware) {
    for (const key of cls.replace(/^mix:/, "").split("+")) {
      const rack = hardwareSpecs[key]?.rack_profile;
      if (!rack) return null;
      racks.add(rack);
    }
  }
  return racks.size === 1 ? [...racks][0] : null;
}

export const ALL_AGENTS: AgentKind[] = [
  "claude-code",
  "codex",
  "pi",
  "opencode",
  "gemini-cli",
  "antigravity",
  ...native,
];

// Sources whose logs show when a reply started and finished.
const TIMED_AGENTS = new Set<AgentKind>(["claude-code", "codex", "opencode"]);

// Sources with one session in each file, whose calls are matched across files by request.
const SPLIT_AGENTS = new Set<AgentKind>(["claude-code", "codex", "gemini-cli", "pi"]);

/** The id this log already has, or a new one when another log still on disk holds the plain id. */
function sessionIdFor(db: AppDatabase, { id, calls }: ParsedSession, filePath: string): string {
  const own = `${id}:${hash(filePath).slice(0, 8)}`;
  const holder = db.getSession(id).session?.file_path;
  if (holder === filePath) return id;
  if (db.getSession(own).session) return own;
  // Gemini CLI copies an old .json chat into a .jsonl beside it, so the .jsonl takes its place.
  if (!holder || `${holder}l` === filePath) return id;
  if (fs.existsSync(holder)) return own;
  // The other log is gone. If this one repeats its calls it was moved here. If not, keep the saved calls.
  const saved = db.requestIds(id);
  return saved.length && !calls.some((c) => c.request && saved.includes(c.request)) ? own : id;
}

export interface ScanOptions {
  usageRoots?: Partial<Record<NativeAgent, string[]>>;
  claudeRoots?: string[];
  codexRoots?: string[];
  piRoots?: string[];
  opencodeRoots?: string[];
  geminiRoots?: string[];
  antigravityRoots?: string[];
}

// Explicit root sets are isolated from auto-discovery (including developer test machines).
function selectedRoots(options: ScanOptions | undefined, agent: NativeAgent) {
  if (options && Object.keys(options).some((k) => k.endsWith("Roots"))) return options.usageRoots?.[agent] ?? [];
  return usageRoots(agent);
}

export interface ImportOptions extends ScanOptions {
  upload?: { agent: "cursor" | "otel"; text: string };
  agents?: AgentKind[];
  maxFiles?: number;
  range?: { start: number; endExclusive: number };
  /** Save message text and the title taken from it. Off by default: only usage is saved. */
  saveText?: boolean;
}

export interface ImportResult {
  scanned: number;
  imported: number;
  skippedUnchanged: number;
  skippedEmpty: number;
  errors: number;
  skipped: number;
  duplicates: number;
}

function summarize(agent: AgentKind, label: string, roots: string[], files: DiscoveredFile[]): AgentScanSummary {
  let earliest: number | null = null;
  let latest: number | null = null;
  let totalBytes = 0;
  for (const f of files) {
    totalBytes += f.size;
    if (earliest === null || f.mtimeMs < earliest) earliest = f.mtimeMs;
    if (latest === null || f.mtimeMs > latest) latest = f.mtimeMs;
  }
  return {
    agent,
    label,
    roots,
    fileCount: files.length,
    earliest: earliest ? new Date(earliest).toISOString() : null,
    latest: latest ? new Date(latest).toISOString() : null,
    totalBytes,
  };
}

/**
 * Read-only discovery for the first-run screen: finds transcript files and
 * reports counts & date ranges without reading or storing message contents.
 */
export function scanLocalSessions(options?: ScanOptions): {
  agents: AgentScanSummary[];
  totalFiles: number;
  privacyNote: string;
} {
  const cRoots = options?.claudeRoots ?? claudeCodeRoots();
  const xRoots = options?.codexRoots ?? codexRoots();
  const pRoots = options?.piRoots ?? piRoots();
  const oRoots = options?.opencodeRoots ?? opencodeRoots();
  const gRoots = options?.geminiRoots ?? geminiCliRoots();
  const aRoots = options?.antigravityRoots ?? antigravityRoots();

  const cFiles = discoverClaudeCodeFiles(cRoots);
  const xFiles = discoverCodexFiles(xRoots);
  const pFiles = discoverPiFiles(pRoots);
  const oFiles = discoverOpenCodeFiles(oRoots);
  const gFiles = discoverGeminiCliFiles(gRoots);
  const aFiles = discoverAntigravityFiles(aRoots);

  const agents: AgentScanSummary[] = [
    summarize("claude-code", "Claude Code", cRoots, cFiles),
    summarize("codex", "Codex CLI", xRoots, xFiles),
    summarize("pi", "pi", pRoots, pFiles),
    summarize("opencode", "OpenCode", oRoots, oFiles),
    summarize("gemini-cli", "Gemini CLI", gRoots, gFiles),
    summarize("antigravity", "Antigravity CLI", aRoots, aFiles),
    ...native.map((agent) => {
      const dirs = selectedRoots(options, agent);
      return summarize(agent, spec.sources[agent].label, dirs, discoverUsage(agent, dirs));
    }),
  ];

  return {
    agents,
    totalFiles: agents.reduce((n, a) => n + a.fileCount, 0),
    privacyNote:
      "Everything stays on this computer. Import saves usage only, unless you choose to save the text of your conversations too.",
  };
}

function parseFile(file: DiscoveredFile, result: ImportResult, upload?: string): ParsedSession[] {
  switch (file.agent) {
    case "claude-code": {
      const s = parseClaudeCodeFile(file);
      return s ? [s] : [];
    }
    case "codex": {
      const s = parseCodexFile(file);
      return s ? [s] : [];
    }
    case "pi": {
      const s = parsePiFile(file);
      return s ? [s] : [];
    }
    case "opencode":
      return parseOpenCodeFile(file);
    case "gemini-cli": {
      const s = parseGeminiCliFile(file);
      return s ? [s] : [];
    }
    case "antigravity": {
      const s = parseAntigravityFile(file);
      return s ? [s] : [];
    }
    default:
      return parseUsage(file, result, upload);
  }
}

/** Median reply speeds across every selected log, read before any session is estimated. */
function measuredSpeeds(db: AppDatabase, files: DiscoveredFile[]): SpeedTable {
  const samples: SpeedSample[] = [];
  const ignored: ImportResult = {
    scanned: 0, imported: 0, skippedUnchanged: 0, skippedEmpty: 0, errors: 0, skipped: 0, duplicates: 0,
  };
  for (const file of files) {
    if (!TIMED_AGENTS.has(file.agent)) continue;
    // A database can change through its write-ahead log while its own size and time stay the same.
    const cacheable = !file.filePath.toLowerCase().endsWith(".db");
    const saved = cacheable ? db.getFileSpeeds(file.filePath, file.mtimeMs, file.size) : null;
    if (saved !== null) {
      for (const sample of JSON.parse(saved) as SpeedSample[]) samples.push(sample);
      continue;
    }
    try {
      const found = speedSamples(parseFile(file, ignored));
      for (const sample of found) samples.push(sample);
      if (cacheable) db.saveFileSpeeds(file.filePath, file.mtimeMs, file.size, JSON.stringify(found));
    } catch {
      // The import below reports unreadable files.
    }
  }
  return speedTable(samples);
}

export async function importLocalSessions(
  db: AppDatabase,
  emissions: EmissionsClient,
  options?: ImportOptions,
): Promise<ImportResult> {
  const enabled = new Set<AgentKind>(options?.upload ? [] : (options?.agents ?? ALL_AGENTS));
  const files: DiscoveredFile[] = [];

  if (enabled.has("claude-code")) files.push(...discoverClaudeCodeFiles(options?.claudeRoots));
  if (enabled.has("codex")) files.push(...discoverCodexFiles(options?.codexRoots));
  if (enabled.has("pi")) files.push(...discoverPiFiles(options?.piRoots));
  if (enabled.has("opencode")) files.push(...discoverOpenCodeFiles(options?.opencodeRoots));
  if (enabled.has("gemini-cli")) files.push(...discoverGeminiCliFiles(options?.geminiRoots));
  if (enabled.has("antigravity")) files.push(...discoverAntigravityFiles(options?.antigravityRoots));

  for (const agent of native)
    if (enabled.has(agent)) files.push(...discoverUsage(agent, selectedRoots(options, agent)));
  if (options?.upload)
    files.push({
      agent: options.upload.agent,
      filePath: "",
      size: options.upload.text.length,
      mtimeMs: 0,
      project: "",
    });

  // Newest first when maxFiles is specified
  files.sort((a, b) => b.mtimeMs - a.mtimeMs);

  const result: ImportResult = {
    scanned: 0,
    imported: 0,
    skippedUnchanged: 0,
    skippedEmpty: 0,
    errors: 0,
    skipped: 0,
    duplicates: 0,
  };

  // Keep earlier imports until a successful refresh. An unversioned estimate
  // or unavailable size settings cannot prove that cached numbers are current.
  const sizes = files.length ? await emissions.getSizes().catch(() => null) : null;
  const speeds = measuredSpeeds(db, options?.maxFiles ? files.slice(0, options.maxFiles) : files);
  const estimateVersion = sizes?.ok
    ? hash([ESTIMATOR_REVISION, emissions.backend, sizes.custom, speedKey(speeds)]) : null;
  const importedSessions = new Set<string>();
  for (const file of files) {
    if (options?.maxFiles && result.scanned >= options.maxFiles) break;
    // File modification order can differ from the session start date.
    const range = options?.range;
    const isMultiSessionDb = file.filePath.toLowerCase().endsWith(".db");
    const metadataOnly = Object.hasOwn(spec.sources, file.agent);
    const fingerprint = metadataOnly ? hash(file.filePath) : file.filePath;
    if (!range) result.scanned++;
    const prev = db.getImportedFile(fingerprint);
    const saveText = options?.saveText === true && !metadataOnly;
    // A file already imported as usage only is read again once the user asks for its text.
    const unchanged = prev && estimateVersion !== null && prev.estimate_version === estimateVersion &&
      prev.mtime_ms === file.mtimeMs && prev.size === file.size &&
      (!saveText || db.hasMessages(prev.session_id)) &&
      (!SPLIT_AGENTS.has(file.agent) || db.getSession(prev.session_id).session?.file_path === file.filePath);
    if (unchanged && !isMultiSessionDb && !range && !options?.upload && file.agent !== "codex") {
      result.skippedUnchanged += 1;
      continue;
    }

    let parsedList: ParsedSession[];
    try {
      parsedList = parseFile(file, result, options?.upload?.text);
    } catch {
      result.errors += 1;
      continue;
    }

    if (parsedList.length === 0) {
      result.skippedEmpty += 1;
      continue;
    }

    let matchedSessions = parsedList;
    if (range) {
      matchedSessions = parsedList.filter((s) => {
        return s.calls.some((c) => {
          const at = Date.parse(c.createdAt ?? "");
          return at >= range.start && at < range.endExclusive;
        });
      });
      if (matchedSessions.length === 0) continue;
      result.scanned++;
    }

    let fileHadError = false;
    const recordFileMeta = !isMultiSessionDb || matchedSessions.length === parsedList.length;

    for (let sIdx = 0; sIdx < matchedSessions.length; sIdx++) {
      const parsed = matchedSessions[sIdx];
      // Two logs can carry one session id. Give the second its own, or it would replace the first.
      if (SPLIT_AGENTS.has(file.agent)) parsed.id = sessionIdFor(db, parsed, file.filePath);
      if (metadataOnly && importedSessions.has(parsed.id)) {
        result.duplicates += parsed.calls.length;
        continue;
      }
      if (
        unchanged &&
        file.agent === "codex" &&
        prev?.session_id === parsed.id &&
        db.getSession(parsed.id).session?.file_path === file.filePath
      ) {
        importedSessions.add(parsed.id);
        result.skippedUnchanged++;
        continue;
      }
      const eligible = parsed.calls.filter((c) => !c.excluded);

      // Batch emissions & cost estimation for all calls in this session
      const emReqs: EmissionRequest[] = eligible.map((c, idx) => ({
        id: `${parsed.id}:${idx}`,
        agent: parsed.agent,
        model: c.model,
        provider: c.provider,
        input_tokens: c.inputTokens,
        output_tokens: c.outputTokens,
        cache_read_tokens: c.cacheReadTokens,
        cache_write_tokens: c.cacheWriteTokens,
        reasoning_tokens: c.reasoningTokens,
        created_at: c.createdAt,
        generation_time_ms: replyMs(c, speeds),
      }));

      const emResults: EmissionResult[] = [];
      // Long sessions can exceed the sidecar body or timeout limits in one batch.
      for (let offset = 0; offset < emReqs.length; offset += 256) {
        const batch = await emissions.estimateBatch(emReqs.slice(offset, offset + 256)).catch(() => []);
        emResults.push(...batch);
      }
      // Never replace an existing estimate or mark the file complete after a failed batch.
      if (emResults.length !== emReqs.length || emResults.some((item) => !item.ok)) {
        result.errors++;
        fileHadError = true;
        continue;
      }

      let inputTokens = 0;
      let outputTokens = 0;
      let cacheReadTokens = 0;
      let cacheWriteTokens = 0;
      let reasoningTokens = 0;
      let costUsd = 0;
      let co2Low = 0;
      let co2Mid = 0;
      let co2High = 0;
      let embodied = 0;
      let energyWh = 0;
      let sizeCo2Low = 0;
      let sizeCo2High = 0;
      let estimatedCo2Mid = 0;
      const sizeKinds = new Set<string>();
      const tiers = new Set<string>();
      const models = new Set<string>();
      const zones = new Set<string>();
      const hardware = new Set<string>();
      const energyMethods = new Set<string>();
      const notesSet = new Set<string>();
      const assumptionMap = new Map<
        string,
        {
          tier: string;
          models: Set<string>;
          evidence: string;
          size_class: string;
          pairs: { low: [number, number]; mid: [number, number]; high: [number, number] } | null;
          basis: string;
          floor: number | null;
          calls: number;
          co2e_g_low_tier: number;
          co2e_g_mid_tier: number;
          co2e_g_high_tier: number;
        }
      >();

      for (let i = 0; i < eligible.length; i++) {
        const c = eligible[i];
        const em = emResults[i];
        inputTokens += c.inputTokens;
        outputTokens += c.outputTokens;
        cacheReadTokens += c.cacheReadTokens;
        cacheWriteTokens += c.cacheWriteTokens;
        reasoningTokens += c.reasoningTokens;
        models.add(em?.model_slug || c.model);

        if (em) {
          if (typeof em.cost_usd === "number" && Number.isFinite(em.cost_usd)) {
            costUsd += em.cost_usd;
          }
          if (em.ok) {
            co2Low += em.co2e_g_low;
            co2Mid += em.co2e_g_mid;
            co2High += em.co2e_g_high;
            embodied += em.embodied_g;
            energyWh += em.energy_wh;
            const sLo = typeof em.size_co2e_g_low === "number" ? em.size_co2e_g_low : em.co2e_g_mid;
            const sHi = typeof em.size_co2e_g_high === "number" ? em.size_co2e_g_high : em.co2e_g_mid;
            sizeCo2Low += sLo;
            sizeCo2High += sHi;
            if (em.energy_wh > 0) hardware.add(em.hardware ?? "unknown");
            if (em.size_kind && em.size_kind !== "none") sizeKinds.add(em.size_kind);
            if (em.size_tier) tiers.add(em.size_tier);
            if (em.size_kind === "estimated") {
              estimatedCo2Mid += em.co2e_g_mid;
              const tierKey = em.size_tier || "unknown";
              let entry = assumptionMap.get(tierKey);
              if (!entry) {
                entry = {
                  tier: tierKey,
                  models: new Set<string>(),
                  evidence: em.size_evidence || "unclassified",
                  size_class: em.size_class || tierKey,
                  pairs: em.size_pairs ?? null,
                  basis: em.size_basis || "",
                  floor: em.size_floor ?? null,
                  calls: 0,
                  co2e_g_low_tier: 0,
                  co2e_g_mid_tier: 0,
                  co2e_g_high_tier: 0,
                };
                assumptionMap.set(tierKey, entry);
              }
              entry.models.add(em.model_slug || c.model);
              entry.calls += 1;
              entry.co2e_g_low_tier += sLo;
              entry.co2e_g_mid_tier += em.co2e_g_mid;
              entry.co2e_g_high_tier += sHi;
              if (em.size_floor != null && (entry.floor == null || em.size_floor > entry.floor)) {
                entry.floor = em.size_floor;
              }
            }
            for (const z of em.zones ?? []) zones.add(z);
            if (em.energy_method) energyMethods.add(em.energy_method);
            for (const n of em.notes ?? []) notesSet.add(n);
          }
        }
      }

      const sizeKind = sizeKinds.has("estimated")
        ? "estimated"
        : sizeKinds.has("custom")
          ? "custom"
          : sizeKinds.has("published")
            ? "published"
            : "none";

      const sizeAssumptions = [...assumptionMap.values()]
        .sort((a, b) => b.co2e_g_mid_tier - a.co2e_g_mid_tier)
        .map((a) => ({
          tier: a.tier,
          models: [...a.models].sort(),
          evidence: a.evidence,
          class: a.size_class,
          pairs: a.pairs,
          basis: a.basis,
          floor: a.floor,
          calls: a.calls,
          co2e_g_low_tier: a.co2e_g_low_tier,
          co2e_g_mid_tier: a.co2e_g_mid_tier,
          co2e_g_high_tier: a.co2e_g_high_tier,
        }));

      const row: SessionRow = {
        id: parsed.id,
        agent: parsed.agent,
        project: parsed.project,
        title: saveText || metadataOnly ? parsed.title : `${parsed.project} session`,
        started: parsed.started,
        ended: parsed.ended,
        messages: parsed.messages.length,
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
        explain_json: JSON.stringify({
          estimate_version: estimateVersion,
          models: [...models],
          size_kind: sizeKind,
          size_tiers: [...tiers],
          size_co2e_g_low: sizeCo2Low,
          size_co2e_g_high: sizeCo2High,
          estimated_co2e_share: co2Mid > 0 ? estimatedCo2Mid / co2Mid : 0,
          size_assumptions: sizeAssumptions,
          zones: [...zones],
          call_count: eligible.length,
          rack_profile: sessionRackProfile(hardware),
          energy_methods: [...energyMethods],
          notes: [...notesSet],
        }),
        file_path: metadataOnly ? null : file.filePath,
      };

      let next = 0;
      const usage = parsed.calls.map((c, index) => {
        const em = c.excluded ? null : emResults[next++];
        return {
          key: c.key ?? hash([parsed.id, index]),
          request: c.request,
          at: c.createdAt,
          grade: c.excluded ?? (c.cacheObserved ? "A" : "B"),
          input: c.inputTokens,
          output: c.outputTokens,
          energy: em?.energy_wh ?? 0,
          cost: em?.cost_usd ?? 0,
          low: em?.co2e_g_low ?? 0,
          carbon: em?.co2e_g_mid ?? 0,
          high: em?.co2e_g_high ?? 0,
        };
      });
      const isLast = sIdx === matchedSessions.length - 1;
      db.upsertSessionWithMessages(
        row,
        !saveText ? null : parsed.messages.map((m) => ({
          session_id: parsed.id,
          ts: m.ts,
          role: m.role,
          text: m.text,
          model: m.model ?? null,
          input_tokens: m.inputTokens ?? 0,
          output_tokens: m.outputTokens ?? 0,
        })),
        !options?.upload && recordFileMeta && isLast && !fileHadError
          ? {
              path: fingerprint,
              agent: file.agent,
              mtime_ms: file.mtimeMs,
              size: file.size,
            }
          : undefined,
        usage,
      );
      importedSessions.add(parsed.id);
      result.imported += 1;
    }
  }

  db.saveImportStats(result.skipped, result.duplicates, result.errors);
  return result;
}
