import type { AppDatabase, SessionRow } from "../db.ts";
import type { EmissionRequest, EmissionsClient } from "../emissions.ts";
import { antigravityRoots, discoverAntigravityFiles, parseAntigravityFile } from "./antigravity.ts";
import { claudeCodeRoots, discoverClaudeCodeFiles, parseClaudeCodeFile } from "./claude-code.ts";
import { codexRoots, discoverCodexFiles, parseCodexFile } from "./codex.ts";
import { discoverGeminiCliFiles, geminiCliRoots, parseGeminiCliFile } from "./gemini-cli.ts";
import { discoverOpenCodeFiles, opencodeRoots, parseOpenCodeFile } from "./opencode.ts";
import { discoverPiFiles, parsePiFile, piRoots } from "./pi.ts";
import type { AgentKind, AgentScanSummary, DiscoveredFile, ParsedSession } from "./types.ts";

export const ALL_AGENTS: AgentKind[] = [
  "claude-code",
  "codex",
  "pi",
  "opencode",
  "gemini-cli",
  "antigravity",
];

export interface ScanOptions {
  claudeRoots?: string[];
  codexRoots?: string[];
  piRoots?: string[];
  opencodeRoots?: string[];
  geminiRoots?: string[];
  antigravityRoots?: string[];
}

export interface ImportOptions extends ScanOptions {
  agents?: AgentKind[];
  maxFiles?: number;
  range?: { start: number; endExclusive: number };
}

export interface ImportResult {
  scanned: number;
  imported: number;
  skippedUnchanged: number;
  skippedEmpty: number;
  errors: number;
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
  ];

  return {
    agents,
    totalFiles: cFiles.length + xFiles.length + pFiles.length + oFiles.length + gFiles.length + aFiles.length,
    privacyNote: "Everything stays on this computer. Transcripts are indexed into a local SQLite database only after you click Import.",
  };
}

function parseFile(file: DiscoveredFile): ParsedSession[] {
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
  }
}

export async function importLocalSessions(
  db: AppDatabase,
  emissions: EmissionsClient,
  options?: ImportOptions,
): Promise<ImportResult> {
  const enabled = new Set<AgentKind>(options?.agents ?? ALL_AGENTS);
  const files: DiscoveredFile[] = [];

  if (enabled.has("claude-code")) files.push(...discoverClaudeCodeFiles(options?.claudeRoots));
  if (enabled.has("codex")) files.push(...discoverCodexFiles(options?.codexRoots));
  if (enabled.has("pi")) files.push(...discoverPiFiles(options?.piRoots));
  if (enabled.has("opencode")) files.push(...discoverOpenCodeFiles(options?.opencodeRoots));
  if (enabled.has("gemini-cli")) files.push(...discoverGeminiCliFiles(options?.geminiRoots));
  if (enabled.has("antigravity")) files.push(...discoverAntigravityFiles(options?.antigravityRoots));

  // Newest first when maxFiles is specified
  files.sort((a, b) => b.mtimeMs - a.mtimeMs);


  const result: ImportResult = {
    scanned: 0,
    imported: 0,
    skippedUnchanged: 0,
    skippedEmpty: 0,
    errors: 0,
  };

  for (const file of files) {
    if (options?.maxFiles && result.scanned >= options.maxFiles) break;
    // File modification order can differ from the session start date.
    const range = options?.range;
    const isMultiSessionDb = file.agent === "opencode" && file.filePath.toLowerCase().endsWith(".db");
    if (!range) result.scanned++;
    const prev = db.getImportedFile(file.filePath);
    const unchanged = prev && prev.mtime_ms === file.mtimeMs && prev.size === file.size;
    if (unchanged && (!isMultiSessionDb || !range)) {
      if (range) {
        const started = Date.parse(prev.started ?? "");
        if (!(started >= range.start && started < range.endExclusive)) continue;
        result.scanned++;
      }
      result.skippedUnchanged += 1;
      continue;
    }

    let parsedList: ParsedSession[];
    try {
      parsedList = parseFile(file);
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
        const started = Date.parse(s.started ?? "");
        return started >= range.start && started < range.endExclusive;
      });
      if (matchedSessions.length === 0) continue;
      result.scanned++;
    }

    let fileHadError = false;
    const recordFileMeta = !isMultiSessionDb || matchedSessions.length === parsedList.length;

    for (let sIdx = 0; sIdx < matchedSessions.length; sIdx++) {
      const parsed = matchedSessions[sIdx];

      // Batch emissions & cost estimation for all calls in this session
      const emReqs: EmissionRequest[] = parsed.calls.map((c, idx) => ({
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
      }));

      const emResults = await emissions.estimateBatch(emReqs).catch(() => []);
      // Never replace an existing estimate or mark the file complete after a failed batch.
      if (emResults.length !== emReqs.length || emResults.some(item => !item.ok)) {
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
      const sizeKinds = new Set<string>();
      const tiers = new Set<string>();
      const models = new Set<string>();
      const zones = new Set<string>();
      const energyMethods = new Set<string>();
      const notesSet = new Set<string>();

      for (let i = 0; i < parsed.calls.length; i++) {
        const c = parsed.calls[i];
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
            if (em.size_kind && em.size_kind !== "none") sizeKinds.add(em.size_kind);
            if (em.size_tier) tiers.add(em.size_tier);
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

      const row: SessionRow = {
        id: parsed.id,
        agent: parsed.agent,
        project: parsed.project,
        title: parsed.title,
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
          models: [...models],
          size_kind: sizeKind,
          size_tiers: [...tiers],
          zones: [...zones],
          call_count: parsed.calls.length,
          energy_methods: [...energyMethods],
          notes: [...notesSet],
        }),
        file_path: file.filePath,
      };

      const isLast = sIdx === matchedSessions.length - 1;
      db.upsertSessionWithMessages(
        row,
        parsed.messages.map((m) => ({
          session_id: parsed.id,
          ts: m.ts,
          role: m.role,
          text: m.text,
          model: m.model ?? null,
          input_tokens: m.inputTokens ?? 0,
          output_tokens: m.outputTokens ?? 0,
        })),
        recordFileMeta && isLast && !fileHadError
          ? {
              path: file.filePath,
              agent: file.agent,
              mtime_ms: file.mtimeMs,
              size: file.size,
            }
          : undefined,
      );
      result.imported += 1;
    }
  }

  return result;
}
