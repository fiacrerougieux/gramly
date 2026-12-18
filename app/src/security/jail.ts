import { spawn } from "node:child_process";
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

      const denied = [...defaultDeniedReadPaths(), ...protectedNames.map(name => path.join(workspaceReal, name))];
      const config: SandboxRuntimeConfig = {
        network: {
          allowedDomains: [...new Set([...this.allowedDomains, ...(extraAllowedDomains ?? [])])],
          deniedDomains: [],
        },
        filesystem: {
          denyRead: denied,
          allowWrite: [workspaceReal],
          denyWrite: denied,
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
    options: {
      onData: (data: Buffer) => void;
      signal?: AbortSignal;
      timeout?: number;
    },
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

    return new Promise((resolve, reject) => {
      const child = spawn("sh", ["-c", wrapped], {
        cwd: workspaceReal,
        env: cleanToolEnv(process.env),
        stdio: ["ignore", "pipe", "pipe"],
      });

      let timer: ReturnType<typeof setTimeout> | undefined;
      if (options.timeout && options.timeout > 0) {
        timer = setTimeout(() => {
          child.kill("SIGKILL");
        }, options.timeout * 1000);
      }

      const onAbort = () => {
        child.kill("SIGKILL");
      };
      options.signal?.addEventListener("abort", onAbort, { once: true });

      child.stdout?.on("data", (chunk: Buffer) => options.onData(chunk));
      child.stderr?.on("data", (chunk: Buffer) => options.onData(chunk));

      child.on("error", (err) => {
        if (timer) clearTimeout(timer);
        options.signal?.removeEventListener("abort", onAbort);
        reject(err);
      });

      child.on("close", (code) => {
        if (timer) clearTimeout(timer);
        options.signal?.removeEventListener("abort", onAbort);
        resolve({ exitCode: code });
      });
    });
  }
}
