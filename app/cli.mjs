#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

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
  "Print the estimated emissions of your AI coding tools, or run another command.",
  "",
  "Commands:",
  "  (default)    Summarise the logs on this computer, offline",
  "  dashboard    Start the local dashboard (downloads about 300 MB once, Ctrl+C to stop)",
  "  statusline   Run the offline Claude Code statusLine CO2e estimator",
  "  mcp          Run the offline read-only stdio MCP server",
  "  bench        Measure your own LLM server at four loads with a power meter",
  "  label        Generate AI Endpoint Carbon Labels (SVG/JSON/Markdown) and RFP comparisons",
  "",
  "Summary options:",
  "  --days N       Count the last N days (default 30)",
  "  --all          Count every date",
  "  --json         Print the summary as JSON",
  "",
  "Options:",
  "  --js           Start the dashboard with the built-in JS estimator (no Python required)",
  "  -h, --help     Show this help message and exit",
  "  -V, --version  Show the version and exit",
  "",
  "Environment:",
  "  GRAMLY_WORKSPACE      Project folder for chat (chat is off without it)",
  "  PORT, EMISSIONS_PORT  Override dashboard or sidecar localhost ports",
  "  GRAMLY_ESTIMATOR      Force 'auto' (default), 'python', or 'js' estimator backend",
  "  PYTHON_BIN            Override the Python 3.11+ executable path",
  "  NO_COLOR              Disable terminal colour output",
].join("\n");

const SUBCOMMAND_SCRIPTS = {
  statusline: "statusline.py",
  mcp: "mcp_server.py",
  label: "label.py",
  bench: "bench.py",
};
const isSubcommand = Object.prototype.hasOwnProperty.call(SUBCOMMAND_SCRIPTS, subcommand);
let forceJs = process.env.GRAMLY_ESTIMATOR === "js";
if (!isSubcommand) {
  if (args.includes("-h") || args.includes("--help")) {
    console.log(HELP_TEXT);
    process.exit(0);
  }
  if (args.includes("-V") || args.includes("--version")) {
    console.log(`gramly ${readVersion()}`);
    process.exit(0);
  }
  // `gramly --js` started the dashboard before it became a separate command.
  const dashboard = subcommand === "dashboard" || args.includes("--js");
  if (!dashboard) {
    const bundle = join(root, "dist", "summary.mjs");
    if (!existsSync(bundle)) {
      console.error("gramly: the summary is not built. In a source checkout, run `bun run build` in app/ first.");
      process.exit(1);
    }
    const { main } = await import(pathToFileURL(bundle).href);
    const code = main(args);
    await new Promise(resolve => process.stdout.write("", resolve));
    process.exit(code);
  }
  const unknown = args.filter((a, i) => a !== "--js" && !(i === 0 && a === "dashboard"));
  if (args.includes("--js")) forceJs = true;
  if (unknown.length > 0) {
    console.error(`gramly: unknown argument '${unknown[0]}'. Run 'gramly --help' for usage.`);
    process.exit(2);
  }
}
const python = (process.env.PYTHON_BIN ? [process.env.PYTHON_BIN] :
  ["python3", "python3.14", "python3.13", "python3.12", "python3.11"]).find(bin =>
    spawnSync(bin, ["-c", "import sys; sys.exit(sys.version_info < (3,11))"]).status === 0);
if (isSubcommand) {
  if (!python) {
    console.error(`gramly ${subcommand} requires Python 3.11+. Install Python 3.11+ or set PYTHON_BIN.`);
    process.exit(1);
  }
  const scriptName = SUBCOMMAND_SCRIPTS[subcommand];
  const res = spawnSync(python, [join(root, "..", scriptName), ...args.slice(1)], {
    stdio: "inherit",
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
  });
  process.exit(res.status ?? 1);
}
const useJsFallback = forceJs || !python;
if (!python && !forceJs) {
  console.error("Python 3.11+ not found; starting Gramly dashboard with built-in JS estimator fallback (offline annual grids).");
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

/** The folder to run the dashboard from. Its packages are large, so they are fetched on first use. */
function dashboardRoot() {
  const manifest = join(root, "dashboard.json");
  if (!existsSync(manifest)) return root; // a source checkout has its own node_modules
  const runtimes = join(data, "runtime");
  const target = join(runtimes, readVersion());
  if (existsSync(join(target, "app", "src", "server.ts"))) return join(target, "app");
  console.error(`Downloading the dashboard's packages (about 300 MB on disk, once per version) to ${target}`);
  mkdirSync(runtimes, { recursive: true, mode: 0o700 });
  const staging = mkdtempSync(join(runtimes, "installing-"));
  try {
    cpSync(join(root, ".."), staging, {
      recursive: true, filter: source => !source.slice(join(root, "..").length).split(/[\\/]/).includes("node_modules"),
    });
    cpSync(manifest, join(staging, "package.json"));
    const npm = process.env.npm_execpath;
    const install = ["install", "--omit=dev", "--no-audit", "--no-fund", "--loglevel=error"];
    const result = npm?.endsWith("npm-cli.js") || npm?.endsWith("npx-cli.js")
      ? spawnSync(process.execPath, [npm.replace(/npx-cli\.js$/, "npm-cli.js"), ...install], { cwd: staging, stdio: "inherit" })
      : spawnSync("npm", install, { cwd: staging, stdio: "inherit" });
    if (result.status !== 0) throw Error("npm could not install the dashboard's packages. Check your connection and try again.");
    for (const name of readdirSync(runtimes))
      if (join(runtimes, name) !== staging) rmSync(join(runtimes, name), { recursive: true, force: true });
    renameSync(staging, target);
  } catch (error) {
    rmSync(staging, { recursive: true, force: true });
    console.error(`gramly: ${error.message}`);
    process.exit(1);
  }
  return join(target, "app");
}

const app = dashboardRoot();
const web = await port(process.env.PORT, 3187);
const estimator = await port(process.env.EMISSIONS_PORT, 8797, web);
mkdirSync(data, { recursive: true, mode: 0o700 });
let bun = "bun";
try {
  const runtime = require.resolve("bun/package.json", { paths: [app] });
  bun = join(dirname(runtime), require(runtime).bin.bun);
} catch {
  if (spawnSync(bun, ["--version"]).status !== 0) {
    console.error("Reinstall @gramly/cli or install Bun on your PATH.");
    process.exit(1);
  }
}
const child = spawn(bun, [join(app, "src/server.ts")], {
  stdio: "inherit",
  env: {
    ...process.env,
    ...(python ? { PYTHON_BIN: python } : {}),
    GRAMLY_ESTIMATOR: useJsFallback ? "js" : (process.env.GRAMLY_ESTIMATOR || "auto"),
    PORT: String(web), EMISSIONS_PORT: String(estimator),
    TOKEN_TRACE_DB: process.env.TOKEN_TRACE_DB || join(data, "token-trace.sqlite"),
    CUSTOM_SIZES_PATH: process.env.CUSTOM_SIZES_PATH || join(data, "custom_sizes.json"),
    PYTHONDONTWRITEBYTECODE: "1",
  },
});
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
child.on("exit", code => process.exit(code ?? 1));
