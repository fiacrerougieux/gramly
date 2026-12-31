export type AgentKind = "claude-code" | "codex" | "pi" | "opencode" | "gemini-cli" | "antigravity" | import("./usage.ts").UsageAgent;

export interface DiscoveredFile {
  agent: AgentKind;
  filePath: string;
  project: string;
  mtimeMs: number;
  size: number;
}

export interface ParsedCallUsage {
  key?: string;
  request?: string;
  excluded?: "C" | "D";
  cacheObserved?: boolean;
  model: string;
  provider: string | null;
  createdAt: string | null;
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  reasoningTokens: number;
  /** Request sent to reply finished, when the log shows both. */
  generationTimeMs?: number;
}

export interface ParsedMessage {
  ts: string | null;
  role: string;
  text: string;
  model?: string | null;
  inputTokens?: number;
  outputTokens?: number;
}

export interface ParsedSession {
  id: string;
  agent: AgentKind;
  project: string;
  title: string;
  started: string | null;
  ended: string | null;
  filePath: string;
  messages: ParsedMessage[];
  calls: ParsedCallUsage[];
}

export interface AgentScanSummary {
  agent: AgentKind;
  label: string;
  roots: string[];
  fileCount: number;
  earliest: string | null;
  latest: string | null;
  totalBytes: number;
}
