// A terminal summary that needs only Node. scripts/build_npm.py bundles it to app/dist/summary.mjs.
import type { EmissionRequest } from "./emissions.ts";
import { antigravityRoots, discoverAntigravityFiles, parseAntigravityFile } from "./importers/antigravity.ts";
import { claudeCodeRoots, discoverClaudeCodeFiles, parseClaudeCodeFile } from "./importers/claude-code.ts";
import { codexRoots, discoverCodexFiles, parseCodexFile } from "./importers/codex.ts";
import { discoverGeminiCliFiles, geminiCliRoots, parseGeminiCliFile } from "./importers/gemini-cli.ts";
import { discoverPiFiles, parsePiFile, piRoots } from "./importers/pi.ts";
import { replyMs, speedSamples, speedTable } from "./importers/speeds.ts";
import type { DiscoveredFile, ParsedCallUsage, ParsedSession } from "./importers/types.ts";
import { JsFallbackEstimator } from "./js_fallback.ts";

// Copied from LOAD_SCENARIOS in token_carbon.py; scripts/headline_results.py --check compares them.
export const LOAD_SCENARIOS: [string, number, number][] = [["Busy benchmark servers", 0.098, 0.69], ["20 users on an H100 server", 1.2, 3.7], ["Quiet H100 server", 4.1, 30]];
const IDLE_ALLOWANCE = 1.11;

const SOURCES: [string, (roots?: string[]) => DiscoveredFile[], (file: DiscoveredFile) => ParsedSession | null, () => string[]][] = [
  ["Claude Code", discoverClaudeCodeFiles, parseClaudeCodeFile, claudeCodeRoots],
  ["Codex CLI", discoverCodexFiles, parseCodexFile, codexRoots],
  ["pi", discoverPiFiles, parsePiFile, piRoots],
  ["Gemini CLI", discoverGeminiCliFiles, parseGeminiCliFile, geminiCliRoots],
  ["Antigravity CLI", discoverAntigravityFiles, parseAntigravityFile, antigravityRoots],
];

type Totals = { calls: number; tokens: number; cost: number; wh: number; low: number; mid: number; high: number };
const empty = (): Totals => ({ calls: 0, tokens: 0, cost: 0, wh: 0, low: 0, mid: 0, high: 0 });

export interface Summary extends Totals {
  days: number | null;
  first: string | null;
  last: string | null;
  failed: number;
  span: [number, number];
  scenarios: { label: string; low: number; high: number }[];
  sources: (Totals & { name: string })[];
  models: (Totals & { name: string })[];
}

/** The widest range: our estimate and the meter readings at three server loads. */
export function fullSpan(low: number, mid: number, high: number): [number, number] {
  const scaled = LOAD_SCENARIOS.flatMap(([, lo, hi]) => [mid / IDLE_ALLOWANCE * lo, mid / IDLE_ALLOWANCE * hi]);
  return [Math.min(low, ...scaled), Math.max(high, ...scaled)];
}

export function summarize(days: number | null, now = Date.now(), roots?: Record<string, string[]>): Summary {
  const estimator = new JsFallbackEstimator();
  const sessions: [string, ParsedSession][] = [];
  for (const [name, discover, parse, defaults] of SOURCES)
    for (const file of discover(roots ? roots[name] ?? [] : defaults())) {
      const session = parse(file);
      if (session) sessions.push([name, session]);
    }
  const speeds = speedTable(speedSamples(sessions.map(([, s]) => s)));
  const today = new Date(now);
  const since = days === null ? -Infinity
    : +new Date(today.getFullYear(), today.getMonth(), today.getDate() - days + 1);
  const total = empty();
  const sources = new Map<string, Totals>(), models = new Map<string, Totals>();
  const seen = new Set<string>();
  let first: number | null = null, last: number | null = null, failed = 0;

  const add = (into: Map<string, Totals>, name: string, row: Totals) => {
    const sum = into.get(name) ?? empty();
    for (const key of Object.keys(row) as (keyof Totals)[]) sum[key] += row[key];
    into.set(name, sum);
  };
  const include = (name: string, agent: string, call: ParsedCallUsage) => {
    const at = Date.parse(call.createdAt ?? "");
    if (call.excluded) return;
    if (call.request) {
      if (seen.has(call.request)) return; // resumed sessions repeat earlier replies
      seen.add(call.request);
    }
    if (days !== null && !(at >= since && at <= now)) return;
    const request: EmissionRequest = {
      agent, model: call.model, provider: call.provider, created_at: call.createdAt,
      input_tokens: call.inputTokens, output_tokens: call.outputTokens,
      cache_read_tokens: call.cacheReadTokens, cache_write_tokens: call.cacheWriteTokens,
      reasoning_tokens: call.reasoningTokens, generation_time_ms: replyMs(call, speeds),
    };
    let result;
    try { result = estimator.estimate(request); } catch { failed++; return; }
    if (!result.ok) { failed++; return; }
    if (Number.isFinite(at)) {
      first = Math.min(first ?? at, at);
      last = Math.max(last ?? at, at);
    }
    const row: Totals = { calls: 1, tokens: call.inputTokens + call.outputTokens, cost: result.cost_usd ?? 0,
      wh: result.energy_wh, low: result.co2e_g_low, mid: result.co2e_g_mid, high: result.co2e_g_high };
    for (const key of Object.keys(row) as (keyof Totals)[]) total[key] += row[key];
    add(sources, name, row);
    add(models, (result.model_slug ?? call.model).replace(/^[^/]*\//, ""), row);
  };
  // Forked sessions can restamp the calls they copy, or copy a reply that was still being written. Keep the longest
  // copy of each call, then the earliest.
  const time = (call: ParsedCallUsage) => Date.parse(call.createdAt ?? "") || Infinity;
  const all = sessions.flatMap(([name, session]) => session.calls.map((call) => ({ name, agent: session.agent, call })));
  const longest = new Map<string, number>();
  for (const { call } of all)
    if (call.request) longest.set(call.request, Math.max(longest.get(call.request) ?? 0, call.outputTokens));
  all.filter(({ call }) => !call.request || call.outputTokens === longest.get(call.request))
    .sort((a, b) => time(a.call) < time(b.call) ? -1 : time(a.call) > time(b.call) ? 1 : 0)
    .forEach(({ name, agent, call }) => include(name, agent, call));

  const sorted = (rows: Map<string, Totals>) =>
    [...rows].map(([name, row]) => ({ name, ...row })).sort((a, b) => b.mid - a.mid);
  return {
    ...total, days, failed, span: fullSpan(total.low, total.mid, total.high),
    first: first === null ? null : new Date(first).toISOString(),
    last: last === null ? null : new Date(last).toISOString(),
    scenarios: LOAD_SCENARIOS.map(([label, lo, hi]) =>
      ({ label, low: total.mid / IDLE_ALLOWANCE * lo, high: total.mid / IDLE_ALLOWANCE * hi })),
    sources: sorted(sources), models: sorted(models),
  };
}

const number = (n: number) => n.toLocaleString("en", { maximumSignificantDigits: 2 });
export const grams = (g: number) => g >= 999500 ? number(g / 1e6) + " t" : g >= 999.5 ? number(g / 1000) + " kg" : number(g) + " g";
const compact = (n: number) => new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n);

export function render(s: Summary, colour: boolean): string {
  const bold = (text: string) => colour ? `\x1b[1m${text}\x1b[0m` : text;
  const dim = (text: string) => colour ? `\x1b[2m${text}\x1b[0m` : text;
  const period = s.days === null ? "all dates" : s.days === 1 ? "today" : `last ${s.days} days`;
  if (!s.calls)
    return `No model calls found for ${period} in Claude Code, Codex, pi, Gemini CLI or Antigravity logs.\n`
      + "Try --all, or run `npx @gramly/cli dashboard` for other tools.";
  const width = Math.max(...s.sources.map(r => r.name.length), ...s.models.slice(0, 5).map(r => r.name.length), 14);
  const rows = (list: (Totals & { name: string })[]) => list.map(r => {
    const [lo, hi] = fullSpan(r.low, r.mid, r.high);
    return `  ${r.name.padEnd(width)}  ${compact(r.tokens).padStart(7)} tokens  ${grams(lo)} to ${grams(hi)}`;
  });
  return [
    bold(`Gramly, ${period}`) + dim(`  ${s.calls.toLocaleString("en")} calls, ${compact(s.tokens)} tokens, about $${s.cost.toFixed(2)} at list prices`),
    "",
    `  ${bold(`${grams(s.span[0])} to ${grams(s.span[1])} CO2e`)} from electricity`,
    dim("  The range is wide because providers do not say how busy their servers are:"),
    ...s.scenarios.map(r => `  ${(r.label + ":").padEnd(28)}${grams(r.low)} to ${grams(r.high)}`),
    "",
    ...rows(s.sources),
    "",
    ...rows(s.models.slice(0, 5)),
    ...(s.models.length > 5 ? [dim(`  and ${s.models.length - 5} more models`)] : []),
    ...(s.failed ? ["", `  ${s.failed} calls could not be estimated.`] : []),
    "",
    dim("Not for formal emissions reporting. Nothing left your computer."),
    dim("Charts and more tools: npx @gramly/cli dashboard"),
  ].join("\n");
}

export function main(args: string[]): number {
  let days: number | null = 30, json = false;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--all") days = null;
    else if (args[i] === "--json") json = true;
    else if (args[i] === "--days" && /^[1-9]\d{0,4}$/.test(args[i + 1] ?? "")) days = Number(args[++i]);
    else {
      console.error(`gramly: ${args[i] === "--days" ? "--days needs a whole number of days" : `unknown argument '${args[i]}'`}. Run 'gramly --help' for usage.`);
      return 2;
    }
  }
  const summary = summarize(days);
  console.log(json ? JSON.stringify(summary, null, 1) : render(summary, Boolean(process.stdout.isTTY) && !process.env.NO_COLOR));
  return 0;
}
