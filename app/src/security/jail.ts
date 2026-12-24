import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { SandboxManager, type SandboxRuntimeConfig } from "@anthropic-ai/sandbox-runtime";

export class WorkspaceJailError extends Error {
  readonly code = "WORKSPACE_JAIL_VIOLATION";
  constructor(
    public readonly targetPath: string,
    public readonly workspaceDir: string,
    reason?: string,
  ) {
    super(reason ?? `Path "${targetPath}" escapes workspace "${workspaceDir}"`);
  }
}

export class SandboxUnavailableError extends Error {
  readonly code = "SANDBOX_UNAVAILABLE";
  constructor(reason: string) {
    super(`OS sandbox unavailable (fail-closed): ${reason}`);
  }
}

const protectedNames = [
  ".pi", ".ssh", ".aws", ".gnupg", ".kube", ".config", ".docker", ".git",
  ".netrc", ".npmrc", ".pypirc", ".git-credentials", ".env", ".grams-per-token",
  ".claude", ".codex", ".gemini", ".opencode", ".codex-attachments", "token-trace.sqlite",
  "token-trace.sqlite-wal", "token-trace.sqlite-shm",
];

export function resolveInsideWorkspace(workspaceDir: string, requestedPath: string): string {
  return checkedPath(workspaceDir, requestedPath, false);
}

export function refinementPath(workspaceDir: string, target: string): string {
  if (![".pi/AGENTS.md", ".pi/skills/refined-notes.md", ".pi/snapshots"].includes(target)) {
    throw new WorkspaceJailError(target, workspaceDir);
  }
  return checkedPath(workspaceDir, target, true);
}

// Check every existing component, including dangling links. Only a genuinely
// missing suffix is permitted for file creation.
function checkedPath(workspaceDir: string, requestedPath: string, refinement: boolean): string {
  const root = path.resolve(workspaceDir);
  const real = fs.realpathSync(root);
  const absolute = path.resolve(root, requestedPath);
  const candidate = absolute === root || absolute.startsWith(root + path.sep)
    ? path.resolve(real, path.relative(root, absolute)) : absolute;
  const deny = () => { throw new WorkspaceJailError(requestedPath, real, "Path outside workspace or protected"); };
  if (candidate !== real && !candidate.startsWith(real + path.sep)) deny();
  if (defaultDeniedReadPaths().some(p => candidate === p || candidate.startsWith(p + path.sep))) deny();
  let current = real;
  for (const part of path.relative(real, candidate).split(path.sep).filter(Boolean)) {
    const name = part.toLowerCase();
    if (!(refinement && current === real && name === ".pi") &&
        (protectedNames.includes(name) || name.startsWith(".env.") || name.endsWith(".pem") || name.endsWith(".key"))) deny();
    current = path.join(current, part);
    const st = fs.lstatSync(current, { throwIfNoEntry: false });
    if (st && !st.isDirectory() && (!st.isFile() || st.nlink > 1)) deny();
  }
  return candidate;
}

const SENSITIVE_ENV_RE =
  /(API_KEY|ACCESS_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH|PRIVATE_KEY|COOKIE|OPENAI_|ANTHROPIC_|GEMINI_|OPENROUTER_|AWS_|GOOGLE_APPLICATION_CREDENTIALS)/i;

/**
 * Strips provider keys and credentials from child process environments so
 * secrets never enter tool subprocesses.
 */
export function cleanToolEnv(baseEnv: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(baseEnv)) {
    if (v === undefined) continue;
    if (SENSITIVE_ENV_RE.test(k)) continue;
    out[k] = v;
  }
  out.PI_TELEMETRY = "0";
  return out;
}

const SECRET_PATTERNS: RegExp[] = [
  /sk-ant-[A-Za-z0-9_-]{12,}/g,
  /sk-[A-Za-z0-9_-]{20,}/g,
  /AIza[0-9A-Za-z_-]{25,}/g,
  /gh[pousr]_[A-Za-z0-9]{20,}/g,
  /AKIA[0-9A-Z]{16}/g,
];

export function redactSecrets(text: string): string {
  let out = text;
  for (const re of SECRET_PATTERNS) {
    out = out.replace(re, "[REDACTED_SECRET]");
  }
  return out;
}

export function defaultDeniedReadPaths(): string[] {
  const db = process.env.TOKEN_TRACE_DB || path.resolve(import.meta.dir, "../../data/token-trace.sqlite");
  return [
    ...protectedNames.map(name => path.join(os.homedir(), name)),
    ...["", "-wal", "-shm"].map(suffix => path.resolve(db) + suffix),
  ];
}

export const DEFAULT_ALLOWED_DOMAINS = [
  "registry.npmjs.org",
  "pypi.org",
  "files.pythonhosted.org",
  "github.com",
  "raw.githubusercontent.com",
];

// Shell commands cannot read these. The workspace and the tools below are opened again inside them.
const PRIVATE_ROOTS = [os.homedir(), "/Users", "/home", "/Volumes", "/mnt", "/media"];

// Language tools people install in their home folder. Folders known to hold credentials
// (such as ~/.cargo or ~/.local/share as a whole) are left out on purpose.
const HOME_TOOLS = [
  ".bun/bin", ".bun/install", ".deno/bin", ".cargo/bin", ".rustup", "go/bin", ".local/bin", ".npm-global",
  ".nvm", ".volta", ".fnm", ".local/share/fnm", ".local/share/mise", ".local/share/uv", ".local/share/pnpm",
  "Library/pnpm", "Library/Python", ".asdf", ".pyenv", ".rbenv", "miniconda3", "anaconda3", "miniforge3",
];

/** Read rules for shell commands. A protected path inside the workspace stays blocked. */
export function shellReadRules(workspaceReal: string): { denyRead: string[]; allowRead: string[] } {
  const exists = (p: string) => fs.existsSync(p);
  return {
    denyRead: [
      ...new Set(PRIVATE_ROOTS.filter(exists)),
      ...defaultDeniedReadPaths(),
      ...protectedNames.map(name => path.join(workspaceReal, name)),
    ],
    allowRead: [workspaceReal, ...HOME_TOOLS.map(name => path.join(os.homedir(), name)).filter(exists)],
  };
}

const MAX_OUTPUT_BYTES = 10 * 1024 * 1024;
const running = new Set<number>();

function killTree(pid: number): void {
  try {
    if (process.platform === "win32") spawnSync("taskkill", ["/pid", String(pid), "/T", "/F"], { windowsHide: true });
    else process.kill(-pid, "SIGKILL");
  } catch {
    // Already gone.
  }
}

// Commands have their own process group, so Ctrl-C in the terminal does not reach them.
process.on("exit", () => running.forEach(killTree));

export interface ShellOptions {
  onData: (data: Buffer) => void;
  signal?: AbortSignal;
  timeout?: number;
}

/** Runs a command that is already wrapped. A timeout, an abort or too much output stops everything it started. */
export async function runShell(
  script: string,
  cwd: string,
  options: ShellOptions,
  maxOutputBytes = MAX_OUTPUT_BYTES,
): Promise<{ exitCode: number | null }> {
  if (options.signal?.aborted) throw new Error("aborted");

  return new Promise((resolve, reject) => {
    const child = spawn("sh", ["-c", script], {
      cwd,
      // The home folder is unreadable in the sandbox, and git stops if it cannot open its global config.
      env: { ...cleanToolEnv(process.env), GIT_CONFIG_GLOBAL: os.devNull },
      stdio: ["ignore", "pipe", "pipe"],
      detached: process.platform !== "win32", // own process group, so the whole tree can be stopped
    });
    const pid = child.pid;
    if (pid) running.add(pid);

    // "timeout:<seconds>" and "aborted" are the messages pi's bash tool looks for.
    let stopped: Error | undefined;
    const stop = (reason: Error) => {
      stopped ??= reason;
      if (pid) killTree(pid);
    };
    const timer = options.timeout && options.timeout > 0
      ? setTimeout(() => stop(new Error(`timeout:${options.timeout}`)), options.timeout * 1000)
      : undefined;
    const onAbort = () => stop(new Error("aborted"));
    options.signal?.addEventListener("abort", onAbort, { once: true });
    const finish = () => {
      if (timer) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      if (pid) running.delete(pid);
    };

    let bytes = 0;
    let overLimit = false;
    const onChunk = (chunk: Buffer) => {
      if (overLimit) return;
      const room = maxOutputBytes - bytes;
      bytes += chunk.length;
      if (chunk.length <= room) return options.onData(chunk);
      overLimit = true;
      options.onData(chunk.subarray(0, room));
      options.onData(Buffer.from(`\n[Stopped: output passed the ${maxOutputBytes} byte limit]\n`));
      if (pid) killTree(pid);
    };
    child.stdout?.on("data", onChunk);
    child.stderr?.on("data", onChunk);

    child.on("error", (err) => {
      finish();
      reject(err);
    });

    child.on("close", (code) => {
      finish();
      if (stopped) reject(stopped);
      else resolve({ exitCode: overLimit ? 1 : code });
    });
  });
}

export interface SandboxStatus {
  available: boolean;
  platform: NodeJS.Platform;
  mode: "sandbox-runtime" | "disabled-windows" | "unavailable";
  reason?: string;
}

export class SandboxedBashRunner {
  private config?: SandboxRuntimeConfig;
  private initializedWorkspace: string | null = null;
  private status: SandboxStatus = {
    available: false,
    platform: process.platform,
    mode: "unavailable",
  };
  private allowedDomains: string[];

  constructor(options?: { allowedDomains?: string[]; forceUnavailable?: boolean }) {
    this.allowedDomains = options?.allowedDomains ?? [...DEFAULT_ALLOWED_DOMAINS];
    if (options?.forceUnavailable) {
      this.status = {
        available: false,
        platform: process.platform,
        mode: "unavailable",
        reason: "Forced unavailable for fail-closed verification",
      };
    }
  }

  getStatus(): SandboxStatus {
    return { ...this.status };
  }

  async ensureInitialized(workspaceDir: string, extraAllowedDomains?: string[]): Promise<SandboxStatus> {
    if (this.status.reason?.includes("Forced unavailable")) {
      return this.status;
    }

    // Windows: fail closed unless user explicitly opts in to alpha Windows sandbox
    if (process.platform === "win32" && process.env.ALLOW_ALPHA_WINDOWS_SANDBOX !== "1") {
      this.status = {
        available: false,
        platform: process.platform,
        mode: "disabled-windows",
        reason: "Windows bash sandbox is alpha; bash is disabled by default. Run inside WSL2 or set ALLOW_ALPHA_WINDOWS_SANDBOX=1.",
      };
      return this.status;
    }

    const workspaceReal = fs.realpathSync(path.resolve(workspaceDir));
    if (this.initializedWorkspace === workspaceReal && this.status.available) {
      return this.status;
    }

    try {
      const deps = SandboxManager.checkDependencies();
      if (deps && deps.errors && deps.errors.length > 0) {
        this.status = {
          available: false,
          platform: process.platform,
          mode: "unavailable",
          reason: deps.errors.join("; "),
        };
        return this.status;
      }

      const { denyRead, allowRead } = shellReadRules(workspaceReal);
      const config: SandboxRuntimeConfig = {
        network: {
          allowedDomains: [...new Set([...this.allowedDomains, ...(extraAllowedDomains ?? [])])],
          deniedDomains: [],
        },
        filesystem: {
          denyRead,
          allowRead,
          allowWrite: [workspaceReal],
          denyWrite: [...defaultDeniedReadPaths(), ...protectedNames.map(name => path.join(workspaceReal, name))],
        },
      };

      await SandboxManager.initialize(config);
      this.config = config;
      this.initializedWorkspace = workspaceReal;
      this.status = {
        available: true,
        platform: process.platform,
        mode: "sandbox-runtime",
      };
      return this.status;
    } catch (err) {
      this.status = {
        available: false,
        platform: process.platform,
        mode: "unavailable",
        reason: err instanceof Error ? err.message : String(err),
      };
      return this.status;
    }
  }

  async exec(
    command: string,
    workspaceDir: string,
    options: ShellOptions,
  ): Promise<{ exitCode: number | null; blocked?: boolean; blockReason?: string }> {
    const st = await this.ensureInitialized(workspaceDir);
    if (!st.available) {
      throw new SandboxUnavailableError(st.reason ?? "Sandbox not initialized");
    }

    const workspaceReal = fs.realpathSync(path.resolve(workspaceDir));
    if (!this.config || workspaceReal !== this.initializedWorkspace) {
      throw new SandboxUnavailableError("Workspace changed");
    }
    const commandId = crypto.randomUUID();
    const wrapped = await SandboxManager.wrapWithSandbox(command, undefined, this.config, options.signal, {
      commandId,
      commandText: command,
    });

    return runShell(wrapped, workspaceReal, options);
  }
}
