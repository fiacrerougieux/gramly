#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = dirname(fileURLToPath(import.meta.url));
const data = join(homedir(), ".grams-per-token");
const args = process.argv.slice(2);
const subcommand = args[0];

function readVersion() {
  for (const candidate of [join(root, "package.json"), join(root, "..", "package.json")]) {
    if (existsSync(candidate)) {
      try {
        const parsed = JSON.parse(readFileSync(candidate, "utf8"));
        if (parsed && typeof parsed.version === "string") return parsed.version;
      } catch {}
    }
  }
  return "0.0.0";
}

const HELP_TEXT = [
  "Usage: gramly [command] [options]",
  "",
  "Start the local Gramly dashboard, or run a companion CLI subcommand.",
  "",
  "Commands:",
  "  (default)    Start the local localhost-only dashboard (Ctrl+C to stop)",
  "  statusline   Run the offline Claude Code statusLine CO2e estimator",
  "  mcp          Run the offline read-only stdio MCP server",
  "  label        Generate AI Endpoint Carbon Labels (SVG/JSON/Markdown) and RFP comparisons",
  "",
  "Options:",
  "  -h, --help     Show this help message and exit",
  "  -V, --version  Show the version and exit",
  "",
  "Environment:",
  "  PORT, EMISSIONS_PORT  Override dashboard or sidecar localhost ports",
  "  PYTHON_BIN            Override the Python 3.11+ executable path",
  "  NO_COLOR              Disable terminal colour output",
].join("\n");

const SUBCOMMAND_SCRIPTS = {
  statusline: "statusline.py",
  mcp: "mcp_server.py",
  label: "label.py",
};
const isSubcommand = Object.prototype.hasOwnProperty.call(SUBCOMMAND_SCRIPTS, subcommand);
if (!isSubcommand) {
  if (args.includes("-h") || args.includes("--help")) {
    console.log(HELP_TEXT);
    process.exit(0);
  }
  if (args.includes("-V") || args.includes("--version")) {
    console.log(`gramly ${readVersion()}`);
    process.exit(0);
  }
  if (args.length > 0) {
    console.error(`gramly: unknown argument '${args[0]}'. Run 'gramly --help' for usage.`);
    process.exit(2);
  }
}
const python = (process.env.PYTHON_BIN ? [process.env.PYTHON_BIN] :
  ["python3", "python3.14", "python3.13", "python3.12", "python3.11"]).find(bin =>
    spawnSync(bin, ["-c", "import sys; sys.exit(sys.version_info < (3,11))"]).status === 0);
if (!python) {
  console.error("Install Python 3.11+ or set PYTHON_BIN to its executable path.");
  process.exit(1);
}
if (isSubcommand) {
  const scriptName = SUBCOMMAND_SCRIPTS[subcommand];
  const res = spawnSync(python, [join(root, "..", scriptName), ...args.slice(1)], {
    stdio: "inherit",
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
  });
  process.exit(res.status ?? 1);
}

async function port(requested, preferred, exclude) {
  for (let n = Number(requested || preferred); n <= 65535 && n > 0; n++) {
    if (n !== exclude) {
      const server = createServer();
      try {
        await new Promise((resolve, reject) => server.once("error", reject).listen(n, "127.0.0.1", resolve));
        await new Promise(resolve => server.close(resolve));
        return n;
      } catch (error) {
        if (error.code !== "EADDRINUSE") throw error;
      }
    }
    if (requested) break;
  }
  throw Error("Choose a different port. The requested port is invalid or in use.");
}

const web = await port(process.env.PORT, 3187);
const estimator = await port(process.env.EMISSIONS_PORT, 8797, web);
mkdirSync(data, { recursive: true, mode: 0o700 });
let bun = "bun";
try {
  const runtime = require.resolve("bun/package.json");
  bun = join(dirname(runtime), require(runtime).bin.bun);
} catch {
  if (spawnSync(bun, ["--version"]).status !== 0) {
    console.error("Reinstall gramlyai or install Bun on your PATH.");
    process.exit(1);
  }
}
const child = spawn(bun, [join(root, "src/server.ts")], {
  stdio: "inherit",
  env: {
    ...process.env, PYTHON_BIN: python, PORT: String(web), EMISSIONS_PORT: String(estimator),
    TOKEN_TRACE_DB: process.env.TOKEN_TRACE_DB || join(data, "token-trace.sqlite"),
    CUSTOM_SIZES_PATH: process.env.CUSTOM_SIZES_PATH || join(data, "custom_sizes.json"),
    PYTHONDONTWRITEBYTECODE: "1",
  },
});
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
child.on("exit", code => process.exit(code ?? 1));
