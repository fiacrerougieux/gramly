import {
  createBashToolDefinition,
  createEditToolDefinition,
  createReadToolDefinition,
  createWriteToolDefinition,
  type ExtensionAPI,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ApprovalManager, PendingApproval } from "../security/approvals.ts";
import {
  resolveInsideWorkspace,
  resolveWritable,
  SandboxedBashRunner,
  SandboxUnavailableError,
  WorkspaceJailError,
} from "../security/jail.ts";

export interface SecurityExtensionOptions {
  chatId: string;
  workspaceDir: string;
  approvals: ApprovalManager;
  bashRunner: SandboxedBashRunner;
  onApprovalRequired?: (pending: PendingApproval) => void;
  onSecurityBlocked?: (toolName: string, reason: string, input: unknown) => void;
}

const FILE_TOOLS = new Set(["read", "write", "edit", "ls", "find", "grep"]);

/** Control, zero-width and text-direction characters, which can hide or reorder what the reader sees. */
const HIDDEN = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]/g;

/** Everything the user is about to allow. Never shortened: people can only approve what they can read. */
export function approvalText(toolName: string, input: Record<string, unknown>): string {
  const lines = (s: string) => `${s.split("\n").length} line${s.includes("\n") ? "s" : ""}`;
  let text: string;
  if (toolName === "bash" && typeof input.command === "string") {
    text = `Run bash (${lines(input.command)}):\n${input.command}`;
  } else if (toolName === "write" && typeof input.content === "string") {
    text = `Write ${String(input.path ?? "")} (${lines(input.content)}):\n${input.content}`;
  } else if (toolName === "edit" && Array.isArray(input.edits)) {
    const edits = input.edits as { oldText?: unknown; newText?: unknown }[];
    text = [
      `Edit ${String(input.path ?? "")} (${edits.length} change${edits.length === 1 ? "" : "s"}):`,
      ...edits.map((e, i) => `Change ${i + 1}, replace:\n${String(e?.oldText ?? "")}\nwith:\n${String(e?.newText ?? "")}`),
    ].join("\n");
  } else {
    text = `${toolName}:\n${JSON.stringify(input, null, 2)}`;
  }
  return text.replace(HIDDEN, (c) => `\\u{${c.charCodeAt(0).toString(16)}}`);
}

/**
 * Layer 1 + 2 + 4 pi extension:
 * - Enforces workspace jail on all file tools (symlink-safe)
 * - Fail-closed check for bash sandbox
 * - Requests user approval for bash, write, and edit calls
 */
export function createSecurityExtension(options: SecurityExtensionOptions) {
  return (pi: ExtensionAPI) => {
    pi.on("tool_call", async (event) => {
      const ev = event as { toolName?: string; input?: Record<string, unknown> };
      const toolName = ev.toolName ?? "";
      const input = (ev.input ?? {}) as Record<string, unknown>;

      // Layer 1: Workspace jail on any path-bearing file tool
      if (FILE_TOOLS.has(toolName)) {
        const rawPath = String(input.path ?? input.file_path ?? ".");
        try {
          const check = toolName === "write" || toolName === "edit" ? resolveWritable : resolveInsideWorkspace;
          check(options.workspaceDir, rawPath);
        } catch (err) {
          const reason = err instanceof WorkspaceJailError ? err.message : String(err);
          options.onSecurityBlocked?.(toolName, reason, input);
          return { block: true, reason };
        }
      }

      // Layer 2: Fail-closed sandbox check for bash
      if (toolName === "bash") {
        const st = await options.bashRunner.ensureInitialized(options.workspaceDir);
        if (!st.available) {
          const reason = new SandboxUnavailableError(st.reason ?? "OS sandbox not available").message;
          options.onSecurityBlocked?.("bash", reason, input);
          return { block: true, reason };
        }
      }

      // Layer 4: Approval prompt for bash, write, edit
      if (toolName === "bash" || toolName === "write" || toolName === "edit") {
        const summary = approvalText(toolName, input);
        const decision = await options.approvals.request(
          {
            chatId: options.chatId,
            toolName,
            summary,
            input,
          },
          options.onApprovalRequired,
        );
        if (!decision.allowed) {
          const reason = decision.reason || `User denied ${toolName}`;
          options.onSecurityBlocked?.(toolName, reason, input);
          return { block: true, reason };
        }
      }

      return undefined;
    });
  };
}

/**
 * Defense-in-depth: constructs pi's built-in tools with custom jailed operations
 * so even direct tool execution cannot escape workspaceDir or bypass the OS sandbox.
 */
export function createJailedCodingTools(
  workspaceDir: string,
  bashRunner: SandboxedBashRunner,
  onSecurityBlocked?: (toolName: string, reason: string, input: unknown) => void,
): ToolDefinition[] {
  const writeOptions = {
    mode: 0o600,
    flag: fs.constants.O_NOFOLLOW | fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_TRUNC,
  };
  const safePath = (tool: string, p: string): string => {
    try {
      return tool === "write" || tool === "edit" ? resolveWritable(workspaceDir, p) : resolveInsideWorkspace(workspaceDir, p);
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      onSecurityBlocked?.(tool, reason, { path: p });
      throw err;
    }
  };

  const read = async (tool: string, p: string) => {
    const handle = await fs.promises.open(safePath(tool, p), fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW);
    try { return await handle.readFile(); } finally { await handle.close(); }
  };

  const readTool = createReadToolDefinition(workspaceDir, {
    operations: {
      readFile: async (p) => read("read", p),
      access: async (p) => fs.promises.access(safePath("read", p), fs.constants.R_OK),
    },
  });

  const writeTool = createWriteToolDefinition(workspaceDir, {
    operations: {
      writeFile: async (p, content) => fs.promises.writeFile(safePath("write", p), content, writeOptions),
      mkdir: async (dir) => {
        await fs.promises.mkdir(safePath("write", dir), { recursive: true });
      },
    },
  });

  const editTool = createEditToolDefinition(workspaceDir, {
    operations: {
      readFile: async (p) => read("edit", p),
      writeFile: async (p, content) => fs.promises.writeFile(safePath("edit", p), content, writeOptions),
      access: async (p) => fs.promises.access(safePath("edit", p), fs.constants.R_OK | fs.constants.W_OK),
    },
  });

  const bashTool = createBashToolDefinition(workspaceDir, {
    operations: {
      exec: async (command, cwd, opts) => {
        const targetCwd = safePath("bash", cwd || workspaceDir);
        try {
          return await bashRunner.exec(command, targetCwd, opts);
        } catch (err) {
          if (err instanceof SandboxUnavailableError) {
            onSecurityBlocked?.("bash", err.message, { command });
          }
          throw err;
        }
      },
    },
  });

  return [readTool, writeTool, editTool, bashTool] as ToolDefinition[];
}

export function getPiAuthPath(): string {
  return path.join(os.homedir(), ".pi", "agent", "auth.json");
}

export function getPiModelsPath(): string {
  return path.join(os.homedir(), ".pi", "agent", "models.json");
}
