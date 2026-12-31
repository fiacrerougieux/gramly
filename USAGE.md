# Gramly usage guide

[Dashboard](#local-dashboard) · [Status line](#claude-code-status-line) · [Report inputs](#offline-usage-report) · [Python](#python-library-and-sdk-adapters) · [Integrations](#opentelemetry-genai-and-mcp-server)

## Local dashboard

On macOS or Linux, install [Node.js 22 or later](https://nodejs.org/) and run:

```sh
npx @gramly/cli            # a summary in the terminal
npx @gramly/cli dashboard  # charts, sessions and imports
```

The summary reads Claude Code, Codex, pi, Gemini CLI and Antigravity logs for the last 30 days. Use `--days 7`, `--all` or `--json` to change it. It works offline, needs no Python and saves nothing. Other tools appear in the dashboard, which downloads about 300 MB to `~/.grams-per-token/runtime` the first time you open each version.

The dashboard uses the Python estimator when Python 3.11+ is available. Without Python, or with `npx @gramly/cli dashboard --js`, it uses the built-in JavaScript estimator and annual grid averages. Only Python can use live grid API keys. Approve installation of [@gramly/cli](https://www.npmjs.com/package/@gramly/cli) if prompted and open the private URL printed in the terminal (port `3187` by default). Press Ctrl+C to stop, and run the same command to reopen Gramly.

**Updating earlier estimates.** If you used the JavaScript dashboard before the corrections to units, facility overhead and grid weighting, import those sessions again. Choose **All time** to include your whole archive. Gramly checks the estimator version and your custom model sizes even when the log file is unchanged. Previously saved sessions remain available if reimport fails.

<details>
<summary>Run from source with Bun</summary>

Install [Git](https://git-scm.com/downloads), [Bun](https://bun.sh/) and [Python 3.11 or later](https://www.python.org/downloads/). Keep the full checkout because the app uses the Python estimator in the repository root.

```bash
git clone https://github.com/fiacrerougieux/gramly
cd gramly/app
bun install --frozen-lockfile
PORT=3187 EMISSIONS_PORT=8797 bun start
```

Open the **full private link** printed by Gramly, including the part after `#`. A new link is generated on every start. Keep it private. Set `GRAMLY_WORKSPACE=/path/to/project` before starting to choose a workspace for optional chat tools (home directory and filesystem root are disabled for chat; dashboard and imports still work there).

</details>

**Privacy.** The dashboard needs no API key. Imports keep usage metadata by default. Choose **Also save the text of my conversations** to keep searchable message text for supported sources. A usage-only reimport leaves previously saved text in place. Keep the local database private (`~/.grams-per-token/token-trace.sqlite` for npm installs or `app/data/token-trace.sqlite` from source). If you use optional chat with a hosted model, chat requests go to that provider.

1. Open **Import** and click **Scan for local sessions**.
2. Choose your sources and a date range (7, 30, 90 days, **All time**, or **Custom dates**).
3. Click **Import selected sessions** to open **Overview** with period comparisons, projects and model rankings.
4. Switch between **CO₂e**, **Tokens** and **Estimated cost** (API list prices).

![Import screen with local sources and a custom date range](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/import.png)

## Claude Code status line

Add live offline CO₂e figures to Claude Code's terminal status bar in `~/.claude/settings.json` (run `grams-statusline --print-config` to print this snippet):

```json
{
  "statusLine": {
    "type": "command",
    "command": "grams-statusline"
  }
}
```

Use `"command": "npx -y @gramly/cli statusline"` if you installed the npm package instead of the Python package. For a segment in another status bar, such as a custom command in [ccstatusline](https://github.com/sirmalloc/ccstatusline), use `grams-statusline --short`. It prints only the range, for example `CO2e 0.10 g-15.0 g`. Supported flags include `--verbose` (tokens and cache share), `--with-cost`, `--provider "Amazon Bedrock"` or `--provider Google`, and `--json`. It shows electricity CO₂e if the servers were busy and if they were quiet, because providers do not publish the load. Use `--no-range` for the default scenario only. It reads only the active local transcript and caches numeric aggregates keyed by hashed path (no prompts or raw paths stored).

## Offline usage report

`grams-report` (or `python3 report.py` from a checkout) scans local agent logs and writes a self-contained `report.html` and `report.json` with your carbon range, API-equivalent cost and top three counterfactual reduction levers.

```bash
grams-report
```

| Source | Default location | Flags |
| :--- | :--- | :--- |
| Claude Code | `$CLAUDE_CONFIG_DIR/projects`, `~/.claude/projects`, `~/.config/claude/projects` | `--claude-dir`, `--no-claude` |
| Codex CLI | `sessions` and `archived_sessions` under `$CODEX_HOME` or `~/.codex` | `--codex-dir`, `--no-codex` |
| pi | `$PI_AGENT_DIR/sessions`, `~/.pi/agent/sessions` | `--pi-dir`, `--no-pi` |
| OpenCode | `$OPENCODE_DATA_DIR`, `${XDG_DATA_HOME:-~/.local/share}/opencode` (`opencode.db` and JSON exports) | `--opencode-dir`, `--no-opencode` |
| Gemini CLI | `$GEMINI_CLI_HOME/.gemini/tmp`, `~/.gemini/tmp` | `--gemini-dir`, `--no-gemini` |
| Antigravity CLI | `~/.gemini/antigravity-cli/brain` | `--antigravity-dir`, `--no-antigravity` |
| GitHub Copilot CLI | `~/.copilot/session-state/*/events.jsonl` | `--copilot-dir`, `--no-copilot` |
| OpenClaw | `~/.openclaw/agents/*/sessions/` JSONL including reset archives | `--openclaw-dir`, `--no-openclaw` |
| Qwen Code | `~/.qwen/projects/*/chats/` including archives | `--qwen-dir`, `--no-qwen` |
| Kimi | `~/.kimi` and `~/.kimi-code` session wire JSONL | `--kimi-dir`, `--no-kimi` |
| Cline | VS Code storage and `~/.cline` task or CLI messages | `--cline-dir`, `--no-cline` |
| Roo Code | VS Code storage, task `ui_messages.json` | `--roo-dir`, `--no-roo` |
| Kilo Code | VS Code storage or `~/.local/share/kilo/kilo.db` | `--kilo-dir`, `--no-kilo` |
| Factory Droid | `~/.factory/sessions/**/*.settings.json` (totals) | `--droid-dir`, `--no-droid` |
| Hermes Agent | `~/.hermes/state.db` and profile databases (totals) | `--hermes-dir`, `--no-hermes` |
| Goose | `~/.local/share/goose/sessions/sessions.db` and platform data folders (totals) | `--goose-dir`, `--no-goose` |
| Cursor | Dashboard usage CSV with input, cache, output and total columns | `--cursor-csv FILE` |
| OpenTelemetry / OpenInference | OTLP JSON or JSONL spans including Phoenix-style attributes | `--otel-file FILE` |
| OpenRouter | Exported Activity CSV or generation JSON/JSONL | `--openrouter-csv FILE` |

**Read an export on its own** with `grams-report --no-discovery --cursor-csv usage.csv` or `grams-report --no-discovery --otel-file traces.json`. In the dashboard, open **Import** and select the export format and file (up to 32 MiB). OpenRouter exports remain report-only. No Phoenix installation or account login is required.

**Supplier screening.** Add `--procurement` for `procurement_summary.json` (v1.4), `procurement_providers.csv`, `procurement_coverage.csv` and `procurement_review.html`. Open the last file in a browser with JavaScript enabled. It runs offline. Use a single account and billing month without `--share`. Prompt tokens already include cache reads and writes. Missing cache counts stay flagged. A provider's modelled total is a cross-check against a supplier allocation. Never add both for the same use. See [how to reconcile the bill and save the review](REPORTING.md).

The coverage CSV has a report row and one row per source. Keep their counts separate. Duplicate and skipped records describe whole input files, even with a date filter. Source calls include attempts the estimator could not estimate. Check estimation failures and excluded tokens before using provider totals. Invoice coverage stays unknown until you compare with supplier records. Spreadsheet exports quote formula-like text with a leading apostrophe. JSON retains the original labels.

**Usage coverage** lists calls, missing cache counts, excluded tokens and skipped records. Grade A calls have cache counters. Grade B calls use the uncached assumption where cache reads are missing. Grade C totals (including Copilot shutdown deltas and Kimi Code turn totals) and grade D records without a usable model stay outside emissions, costs, reduction advice and procurement totals. The observed dates describe the available records. They cannot establish how much activity is missing.

Both tools filter calls by local calendar date. The dashboard keeps full matching sessions for browsing. Reimport older sessions to enable daily accounting. Undated usage appears only in all-time views. Aggregate records are dated by their recorded session or snapshot timestamp when available.

New sources import usage metadata only. The original six dashboard importers still save conversations for local search. Live trace inspection is separate from file import and may retain content. Export model-call spans with stable trace and span IDs. Do not combine exports and logs covering the same activity unless they share request IDs. Gramly cannot reliably reconcile unidentified overlaps.

<details>
<summary>Report privacy, caching and accounting details</summary>

- **Private by default:** Lists discovered logs and asks before importing (`--yes` skips the prompt). Only model names, token counts, timestamps and hashed project/session IDs are kept; message text passes through the parser in memory and is never stored, shown or sent. Uses annual grid averages offline unless `--online` is passed. Use `--share` for anonymised output or `--project-names` to display local folder names.
- **Deduplication and closed models:** Claude Code lines are deduplicated by message and request ID (with cache reads and writes included in prompt tokens); Codex uses per-response usage records. Closed models (Claude, GPT, Gemini) are evaluated across stated tier size pairs in [`data/closed_model_sizes.json`](https://github.com/fiacrerougieux/gramly/blob/main/data/closed_model_sizes.json), with size spread and serving uncertainty combined in log space.
- **Totals and counterfactual advice:** Totals add low, mid and high across calls separately (never from summed tokens), with embodied hardware on its own line and API list prices from [`data/list_prices.json`](https://github.com/fiacrerougieux/gramly/blob/main/data/list_prices.json). Advice reruns your own calls to quantify compacting contexts over 100k tokens, routing subagents to a mid-tier model and preserving prompt cache across short breaks.
- Use `--no-discovery` to limit any run to named sources. Supplying a Cursor or telemetry file or a new adapter directory also limits discovery to explicitly named inputs. For compatibility, original source flags retain their existing discovery behaviour for the original six tools. The additional ten adapters scan defaults only when no input paths are given. See [directory overrides and supported file patterns](data/usage_sources.json).
- **Fast re-runs:** The original parsers cache normalised calls. Additional sources are read afresh. Estimates are cached in `~/.cache/grams-per-token/usage_report.sqlite` keyed by hashed IDs (no raw paths or session IDs). Set `GPT_OFFLINE=1` for offline mode across all tools.

</details>

## Python library and SDK adapters

Install from PyPI (Python 3.11+, zero runtime dependencies):

```bash
uv tool install grams-per-token
# or: pip install grams-per-token
```

This installs the `grams_per_token` package and eight commands. Run `--help` on `grams-per-token`, `grams-report`, `grams-statusline`, `grams-advisor`, `grams-router`, `grams-label`, `grams-bench` or `grams-mcp` for options. From a local checkout, use `pip install .` or `uv tool install .`. The calculator and [endpoint labels](https://fiacrerougieux.github.io/gramly/lab/label.html) run a tested JavaScript copy of the estimator.

See the [offline example](README.md#one-request) for the Python API.

### What stays stable

| Supported | Change policy |
|---|---|
| Names that `grams_per_token` exports, and the same names in its `token_carbon` module | Kept, or marked as deprecated in the changelog for at least one minor version before removal |
| The commands above and their documented options | Same |
| JSON output with a `schema_version` or spec version | The version changes when a field is removed or changes meaning. New fields can appear at any time |

Everything else can change without notice, including other modules, names that start with `_`, scripts, text output and the dashboard's own API.

**Estimates can change in any release**, because prices, grid data and methods improve. Record the version and provenance with any figure you publish, and pin the version if you need the same number again.

### Reproduce an endpoint label

Choose the same model, provider, chip and load on the label page. The command under the label includes the region tag when you select one. From this checkout, run

```bash
python3 label.py openai/gpt-oss-120b --provider Azure --endpoint-tag azure/global --regime single_node --json
```

An endpoint tag uses the provider’s documented candidate regions and preserves the uncertainty about which one served the request. Use `--zone` instead when you know the actual zone. You can repeat it to model several possible zones. The offline presets use the region map shipped with Gramly.

The 40-call session uses 20,000 prompt tokens per call, of which 18,000 are cached, and 300 output tokens. The other comparison uses 1,000 calls with 1,000 fresh input and 1,000 output tokens each. Both totals add operational and embodied emissions in grams. Energy at the facility meter is in kWh. Check the catalogue date and whether the endpoint lists the model before comparing scenarios.

## Measure your own server

`grams-bench` finds out what your LLM server uses at idle, with one user, with 20 users and at full load. It takes about 15 minutes and works with any OpenAI-compatible server, such as vLLM, SGLang, llama.cpp or Ollama.

```sh
# A local model on a Mac laptop, using its own sensor. Keep it plugged in.
grams-bench --home --url http://localhost:11434/v1 --meter server

# NVIDIA GPUs, using nvidia-smi
grams-bench --meter gpu --hardware h100 --gpus 8 --precision fp8

# A Shelly smart plug. For Tasmota, use /cm?cmnd=Status%208 and StatusSNS.ENERGY.Power
grams-bench --meter wall --power-url "http://192.168.1.50/rpc/Switch.GetStatus?id=0" --power-field apower --price 0.30

# The server's own sensor
grams-bench --meter server --power-command "sudo ipmitool dcmi power reading"
```

For a rack meter, give any command that prints watts, with one line for each power feed. Use a server nobody else is using. For a model on your own computer, add `--home` to test idle, one user and four users.

The result shows idle cost a month and Wh per 1,000 output tokens. If you give the chip and precision and we know the model, it also shows what Gramly predicted. The prediction is saved before the first request. Wall, server and GPU readings cover different equipment, so do not compare them with each other.

Nothing is sent. At the end you get a link that fills in a public form, and the exact text it contains. For longer or live tests, see [how to share a reading](studies/server_meter/SHARE_A_READING.md).

## Energy factors for other tools

If your tool already counts tokens, use [`factors/v1.json`](https://fiacrerougieux.github.io/gramly/factors/v1.json). It gives electricity per request in Wh, including cooling:

```python
# p, c, o: prompt, cached prompt and output tokens of one request, in thousands
wh = f["fresh"]*(p-c) + f["fresh_context"]*(p*p-c*c) + f["cached"]*c + f["output"]*o + f["output_context"]*o*p
```

Work out each request on its own, then add them up. Show the range as well: multiply by the model's `range`, and by `any_load` if you don't know how busy the server was. `fit_error_pct` is the largest gap between this formula and Gramly. `size: assumed` means the company has not published the model's size.

The file keeps its address and meaning. A change that would break a tool gets a new file, `v2.json`. Rebuild it with `python3 scripts/build_factors.py`.

## OpenTelemetry GenAI and MCP server

### OpenTelemetry GenAI / OpenInference spans

Attach offline modelled `gramly.*` CO₂e and energy attributes to spans emitted by `opentelemetry-sdk`, Arize Phoenix, Langfuse, OpenLLMetry or Grafana without adding any third-party runtime dependencies:

```python
from grams_per_token.otel import CarbonSpanExporter, CarbonSpanProcessor, enrich_span

# Works on all opentelemetry-sdk versions by wrapping any SpanExporter:
# provider.add_span_processor(BatchSpanProcessor(CarbonSpanExporter(otlp_exporter)))

# Or use CarbonSpanProcessor directly (OTel SDK >= 1.29 on_ending + local summary):
processor = CarbonSpanProcessor()  # offline=True, closed-model assumptions opt-in
processor.summary()                # totals, plus spans_skipped and skipped_models
```

Closed models such as Claude and GPT are skipped by default, because their makers do not publish a size. Check `spans_skipped` before reading a low total as low emissions. To include them with an assumed size, pass `allow_closed_size_assumptions=True`.

Both OTel GenAI (`gen_ai.provider.name` / `gen_ai.system`, `gen_ai.usage.*`) and OpenInference (`llm.model_name`, `llm.token_count.*`) span attributes are normalised automatically (and also accepted by the Gramly dashboard's `/v1/traces` OTLP receiver).

### Local read-only MCP server

Run `grams-mcp --print-config` (or `grams-mcp --print-config --npx`) to configure Gramly as a read-only, strictly offline MCP server in Claude Code, Cursor, Codex or Antigravity:

```json
{
  "mcpServers": {
    "gramly": {
      "command": "grams-mcp"
    }
  }
}
```

Use `"command": "npx", "args": ["-y", "@gramly/cli", "mcp"]` with the npm package. Exposed read-only tools: `estimate_footprint`, `estimate_response`, `compare_configurations`, `lookup_model_and_provider` and `analyze_usage_records` (plus `gramly://methodology/limits` and `gramly://catalog/summary` resources).

<details>
<summary>Reduction advisor, experimental carbon-aware router and optional API keys</summary>

### Reduction advisor

Ranks energy-saving levers (smaller model, capped reasoning, prompt caching, shorter contexts, dropped repeats) separately from grid-shifting levers on OpenRouter logs. Savings are your calls' share of a server. [Skipping one call saves less](https://github.com/fiacrerougieux/gramly/blob/main/reports/Shared%20batch%20check.md) at first.

```bash
python3 advisor.py --demo
python3 advisor.py local/openrouter_activity.csv --task coding --min-quality 0.70
```

### Carbon-aware router (experimental)

The router ranks OpenRouter providers by estimated operational CO₂e (`IT energy x PUE x lifecycle grid intensity`). The leader needs a paired score of at least 0.85 against each alternative, and a lead that moderate server load alone could not reverse (more than 2.23 times). In the [router baseline audit](https://github.com/fiacrerougieux/gramly/blob/main/reports/Router%20baseline%20audit.md) the router abstained for all 17 models. The score has no measured success rate.

```bash
python3 router.py openai/gpt-oss-120b
python3 router.py --models deepseek/deepseek-r1,minimax/minimax-m2.5,moonshotai/kimi-k2.5 \
  --task coding --min-quality 0.70

# Log decisions and settle against executed responses
python3 router.py openai/gpt-oss-120b --log-decision local/decisions.jsonl --task-id t1 --arm carbon
python3 router.py record-execution local/decisions.jsonl --from-response local/response.json --accepted
python3 router.py settle local/decisions.jsonl
```

Because average-grid routing reallocates Scope 2 attribution rather than guaranteeing physical abatement, `router.py` reports attributed CO₂e differences rather than "CO₂e saved".

### Optional API keys

Nothing needs a key except live OpenRouter calls (`token_carbon.py`, `router.py --dispatch`) and maintainer refresh scripts. Adding free grid keys replaces annual averages with live operator data for `--online` runs:

| Key | Needed for | Where to get it | Env var (or macOS Keychain item) |
| :--- | :--- | :--- | :--- |
| **OpenRouter** | Live calls: `token_carbon.py`, `router.py --dispatch` | [openrouter.ai/keys](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` (`openrouter-api-key`) |
| **EIA Open Data** | Live hourly US grids (free, instant) | [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) | `EIA_API_KEY` (`eia-api-key`) |
| **ENTSO-E** | Live 15-min EU grids (free) | [transparency.entsoe.eu](https://transparency.entsoe.eu/) | `ENTSOE_API_KEY` (`entsoe-api-key`) |
| **Open Electricity** | Live 5-min Australian grids (free, CC BY-NC 4.0) | [platform.openelectricity.org.au](https://platform.openelectricity.org.au/) | `OPENELECTRICITY_API_KEY` (`openelectricity-api-key`) |
| **Electricity Maps** | Global 15-min consumption mix (paid) | [portal.electricitymaps.com](https://portal.electricitymaps.com/) | `ELECTRICITYMAPS_API_KEY` (`electricitymaps-api-key`) |

On macOS you can store keys in Keychain (environment variables always take precedence; omit the secret after `-w` to prompt interactively):

```bash
security add-generic-password -s openrouter-api-key -a "$USER" -w
security add-generic-password -s eia-api-key -a "$USER" -w
```

</details>

### Estimate a loaded server offline

From this checkout, try one representative Mixtral request with an example French grid and facility PUE of 1.2.

```bash
python3 token_carbon.py --server-profile h200-mixtral-8x7b-server --zones FR --pue 1.2
```

For the installed CLI use `grams-per-token` in place of `python3 token_carbon.py`. Python users can call `server_footprint("h200-mixtral-8x7b-server", zones=["FR"], pue=1.2)`. Use `--help` or `SERVER_PROFILES` to see supported workloads.

The profile fixes all eight GPUs, precision, prompt and output lengths, batch assumption, benchmark mode and any power limit. Gramly forecasts throughput unless you supply the whole server’s measured output rate with `--aggregate-tps`. Add `--ac-w` for measured AC input power averaged over the same window. A single stream’s speed cannot substitute for aggregate throughput. See the [method and limitations](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#loaded-server-profiles).
