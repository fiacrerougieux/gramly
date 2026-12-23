# Gramly

[![CI](https://github.com/fiacrerougieux/gramly/actions/workflows/ci.yml/badge.svg)](https://github.com/fiacrerougieux/gramly/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/grams-per-token.svg)](https://pypi.org/project/grams-per-token/)
[![npm](https://img.shields.io/npm/v/gramlyai.svg)](https://www.npmjs.com/package/gramlyai)
[![Calculator](https://img.shields.io/badge/calculator-online-2e7d32)](https://fiacrerougieux.github.io/gramly/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/fiacrerougieux/gramly/blob/main/LICENSE)

**Your AI footprint, in grams.**

[Gramly Research](research/README.md) · [Scientific scorecard](https://fiacrerougieux.github.io/gramly/research.html)

Gramly (`grams-per-token`) is an open scenario, sensitivity and disclosure tool that models the climate impact of cloud LLM calls and AI coding agents in grams of CO₂e (with conditional low, mid and high bands) and rough scale anchors (1 kg CO₂e ≈ 4 km tailpipe driving in an average US petrol vehicle, using the [US EPA conversion](https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator-calculations-and-references)). It scans [16 local coding tools](#offline-usage-report) without an API key and accepts usage exports. Some tools record only session totals, which Gramly shows separately.

[Quick start](#quick-start) · [Ways to use Gramly](#ways-to-use-gramly) · [Try the calculator online](https://fiacrerougieux.github.io/gramly/) · [Methodology](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md)

![Gramly overview with estimated emissions over time, top projects and recent sessions](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/overview.png)

*Based on 99 real sessions with identifying labels replaced and dates shifted. Usage totals and estimates are unchanged.*

## Ways to use Gramly

| Interface | Command or link | Best for |
| :--- | :--- | :--- |
| **Local dashboard** | `npx gramlyai` | Visualising emissions, costs, projects and searchable session history across 6 coding agents |
| **Claude Code status line** | `grams-statusline` (or `npx -y gramlyai statusline`) | Seeing a live offline CO₂e range in Claude Code's terminal status bar |
| **Offline usage report** | `grams-report` (or `grams-report --procurement`) | Generating a private, self-contained HTML/JSON report, top 3 reduction levers, and optional Scope 3 / ISO 14064-1 modelled supplier rollup CSV/JSON (never stores prompts) |
| **Endpoint Carbon Label & RFP** | `grams-label` (or [online generator](https://fiacrerougieux.github.io/gramly/label.html)) | Producing appliance-style SVG/JSON/Markdown Endpoint Carbon Labels and RFP multi-endpoint comparison sheets with band-separation checks |
| **Python library, OTel & SDK adapters** | `pip install grams-per-token` | Estimating OpenAI, Anthropic, Google GenAI, OpenRouter or OpenTelemetry GenAI spans with zero runtime dependencies |
| **Local MCP server** | `grams-mcp` (or `npx -y gramlyai mcp`) | Letting coding agents (Claude Code, Cursor, Codex, Antigravity) query footprints, comparisons and reduction levers offline |
| **Browser calculator, gallery & power map** | [fiacrerougieux.github.io/gramly](https://fiacrerougieux.github.io/gramly/) ([Energy gallery](https://fiacrerougieux.github.io/gramly/gallery.html), [Power map](https://fiacrerougieux.github.io/gramly/datacenter.html), [`llms.txt`](https://fiacrerougieux.github.io/gramly/llms.txt)) | Exploring open-weight serving scenarios interactively, comparing 49 models in the LLM Energy Anatomy Gallery, tracing 1,000 W from utility substation to Tensor Cores in D3, and viewing the [AI Inference Disclosure Index](https://fiacrerougieux.github.io/gramly/disclosure-index.html) and [Calibration Leaderboard](https://fiacrerougieux.github.io/gramly/calibration.html) (nothing to install) |

## Quick start

On macOS or Linux, install [Node.js 22 or later](https://nodejs.org/) and run:

```sh
npx gramlyai
```

Python 3.11+ is optional for the local dashboard: when `python3` is available, Gramly uses the Python estimator sidecar (including live grid API keys); when Python is absent (or with `npx gramlyai --js`), it falls back automatically to the built-in offline JS estimator (`docs/estimator.js`). Approve installation of [gramlyai](https://www.npmjs.com/package/gramlyai) if prompted and open the local URL printed in the terminal (port `3187` by default). Press Ctrl+C to stop, and run the same command to reopen Gramly.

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

**Privacy:** The dashboard needs no API key. It saves imported message text locally for search (`~/.grams-per-token/token-trace.sqlite` for npm installs; `app/data/token-trace.sqlite` from source). Keep these files private. If you use optional chat with a hosted model, chat requests go to that provider.

1. Open **Import** and click **Scan for local sessions**.
2. Choose your sources and a date range (7, 30, 90 days, **All time**, or **Custom dates**).
3. Click **Import selected sessions** to open **Overview** with period comparisons, projects and model rankings.
4. Switch between **CO₂e**, **Tokens** and **Estimated cost** (API list prices).

![Import screen with local sources and a custom date range](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/import.png)

> [!WARNING]
> **Emissions are modelled scenarios assuming single-node shared API concurrency (`B=16-256`, default `B=64`), not wall-plug measurements.** Ranges are conditional sensitivity envelopes (not calibrated confidence intervals) built from public benchmarks, facility PUEs and grid data that can be incomplete or out of date, and closed models (Claude, GPT, Gemini, Grok) have no published size. Against [six power-limited 8-GPU AC wall-power benchmarks](https://github.com/fiacrerougieux/gramly/blob/main/reports/Wall%20validation.md), default estimates ran 3.05 to 7.14 times high with 0/6 measurements inside the reported energy band (3.90× typical error, 10.17× worst across 18 runs in [Candidate validation](https://github.com/fiacrerougieux/gramly/blob/main/reports/Candidate%20validation.md)). See the standing [Observed vs Predicted table and metered ground-truth roadmap](https://fiacrerougieux.github.io/gramly/calibration.html#sec-roadmap) to track or contribute paired operator meter exports (`data/metered_exports.json`). Do not use these figures for formal greenhouse-gas reporting. See [Limitations](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#limitations).

The 1.33× experimental throughput forecast in [Candidate validation](https://github.com/fiacrerougieux/gramly/blob/main/reports/Candidate%20validation.md) is available for [18 loaded eight-GPU profiles](https://fiacrerougieux.github.io/gramly/#server-lab). It underestimated 15 of 18 historical runs. Chat logs and endpoint listings lack whole-server telemetry and retain their existing estimate. Look for the energy method in the results.

[Explore Copilot workloads](https://fiacrerougieux.github.io/gramly/copilot.html) to compare the calculator’s 40-call example with observed coding sessions. The [study](https://github.com/fiacrerougieux/gramly/blob/main/reports/Copilot%20workloads.md) measures token use and cache reuse. Server electricity was unavailable.

| Projects by token usage | Model combinations by estimated cost |
| --- | --- |
| ![Projects ranked by token count](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/projects.png) | ![Models grouped by session and ranked by estimated cost](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/models.png) |

<details>
<summary>View session history and carbon footprint screenshots</summary>

![June sessions sorted by token count](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/sessions.png)

![June footprint with a custom 30-day range and daily estimates](https://raw.githubusercontent.com/fiacrerougieux/gramly/main/app/screenshots/footprint.png)

</details>

## Claude Code status line

Add a live offline CO₂e range to Claude Code's terminal status bar in `~/.claude/settings.json` (run `grams-statusline --print-config` to print this snippet):

```json
{
  "statusLine": {
    "type": "command",
    "command": "grams-statusline"
  }
}
```

Use `"command": "npx -y gramlyai statusline"` if you installed the npm package instead of the Python package. Supported flags include `--verbose` (tokens and cache share), `--with-cost`, `--provider "Amazon Bedrock"` or `--provider Google`, and `--json`. It reads only the active local transcript and caches numeric aggregates keyed by hashed path (no prompts or raw paths stored).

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

This installs the `grams_per_token` package and six CLI commands (`grams-per-token`, `grams-report`, `grams-statusline`, `grams-advisor`, `grams-router` and `grams-mcp`), all supporting `--help`, `--version`, `--json` and `--quiet` (plus `NO_COLOR`). From a local checkout, `pip install .` or `uv tool install .` installs the same package; the browser calculator runs a tested JavaScript copy ([`docs/estimator.js`](https://github.com/fiacrerougieux/gramly/blob/main/docs/estimator.js)).

To estimate a request offline, with no key and no network, pass `footprint()` an OpenRouter generation record (or pass a raw OpenAI, Anthropic or Google GenAI SDK response object/dict directly to `footprint_from_response()` or `report.estimate_response()`):

```python
import token_carbon as tc   # from a checkout; installed: from grams_per_token import token_carbon as tc
import report               # installed: from grams_per_token import report

gen = {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "created_at": "2026-12-01T12:00:00Z",
       "native_tokens_prompt": 1200, "native_tokens_completion": 400}
f = tc.footprint(gen, offline=True)
print(f"{f.usage_g_low:.3f} to {f.usage_g_high:.3f} g CO2e, mid {f.usage_g_mid:.3f}")
# 0.035 to 1.033 g CO2e, mid 0.233

# Standard OpenAI, Anthropic or Google GenAI SDK response object or dict:
# est = report.estimate_response(anthropic_or_openai_or_gemini_response, offline=True)
```

Grams are gCO2e for the one request: `usage_g_low`, `usage_g_mid` and `usage_g_high` are operational emissions, `embodied_g` is the hardware's manufacturing share (a separate line), `energy_wh` (with `energy_wh_low` and `energy_wh_high`) is facility energy in watt-hours, `zones` lists the candidate grid zones and their intensities, and `provenance`, `grid_factor` and `data_quality` record the data behind the figure. A model with no published size (a closed model) raises `ValueError` until you pass `total_b=` and `active_b=` (billions of parameters), as does a physically impossible input such as `active_b` above `total_b`, a PUE below 1 or a malformed `created_at`. Offline, grid intensity is each zone's annual average, so the figures above change only when the data files do.

## OpenTelemetry GenAI and MCP server

### OpenTelemetry GenAI / OpenInference spans

Attach offline modelled `gramly.*` CO₂e and energy attributes to spans emitted by `opentelemetry-sdk`, Arize Phoenix, Langfuse, OpenLLMetry or Grafana without adding any third-party runtime dependencies:

```python
from grams_per_token.otel import CarbonSpanExporter, CarbonSpanProcessor, enrich_span

# Works on all opentelemetry-sdk versions by wrapping any SpanExporter:
# provider.add_span_processor(BatchSpanProcessor(CarbonSpanExporter(otlp_exporter)))

# Or use CarbonSpanProcessor directly (OTel SDK >= 1.29 on_ending + local summary):
processor = CarbonSpanProcessor()  # offline=True, closed-model assumptions opt-in
```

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

Use `"command": "npx", "args": ["-y", "gramlyai", "mcp"]` with the npm package. Exposed read-only tools: `estimate_footprint`, `estimate_response`, `compare_configurations`, `lookup_model_and_provider` and `analyze_usage_records` (plus `gramly://methodology/limits` and `gramly://catalog/summary` resources).

<details>
<summary>Reduction advisor, experimental carbon-aware router and optional API keys</summary>

### Reduction advisor

Ranks energy-saving levers (smaller model, capped reasoning, prompt caching, shorter contexts, dropped repeats) separately from grid-shifting levers on OpenRouter logs:

```bash
python3 advisor.py --demo
python3 advisor.py local/openrouter_activity.csv --task coding --min-quality 0.70
```

### Carbon-aware router (experimental)

Ranks OpenRouter providers for a model by attributed operational CO₂e (`IT energy x PUE x lifecycle grid intensity`), abstaining when disclosure bands overlap (15 of 17 models in the [router baseline audit](https://github.com/fiacrerougieux/gramly/blob/main/reports/Router%20baseline%20audit.md)):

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

## How Gramly compares

| Tool | Primary focus | Strengths | Where Gramly differs |
| :--- | :--- | :--- | :--- |
| **Gramly (`grams-per-token`)** | Cloud APIs and coding agents (Claude Code, Codex CLI, pi, OpenCode, Gemini CLI, Antigravity CLI, OpenRouter) | Zero-dependency Python core, local dashboard, live Claude Code status line, prefill + KV cache + reasoning + embodied hardware, low/mid/high uncertainty bands, counterfactual reduction advice, 45-company disclosure scorecard | Models cloud/API inference rather than metering your own laptop or local GPU |
| **[EcoLogits](https://github.com/genai-impact/ecologits)** | Programmatic Python/JS SDK instrumentation for cloud APIs | Mature monkey-patching wrappers for OpenAI, Anthropic, Mistral, Google, Cohere and Hugging Face | Gramly adds prompt/prefill and KV-cache energy, empirical InferenceX/ML.ENERGY hardware tiers, explicit closed-model size bands, coding-agent log importers and counterfactual reduction advice |
| **[CodeCarbon](https://github.com/mlco2/codecarbon)** / `codecarbon-gui` / `carbon-proxy` | Local hardware and self-hosted models (Ollama, vLLM) | Measures real local CPU/GPU/RAM power draw (RAPL, NVML, powermetrics) | Use CodeCarbon or `carbon-proxy` to meter local hardware; use Gramly for hosted cloud API and coding-agent footprints |
| **[claude-carbon](https://github.com/gwittebolle/claude-carbon)** | Claude Code terminal/desktop plugin | Live Claude Code counter, SQLite history, shareable cards and PR comments | Gramly scans 16 local coding tools via `grams-report` (6 in the local dashboard) plus OpenRouter, ships `grams-statusline` for Claude Code, reports full uncertainty ranges instead of a single point number and ranks what-if reductions |
| **[green-ai](https://github.com/georgiostsokas/green-ai)** | Multi-format log analytics and Streamlit dashboard | CSV/Excel/Parquet log explorer, prompt caching, reasoning and water estimates | Gramly has no Python runtime dependencies, pairs a static web calculator with a local dashboard, excludes unverified site-level WUE water guesses and publishes CI-checked empirical validation reports |

## Methodology, data and limitations

Every estimate multiplies empirical GPU energy sweeps (InferenceX, ML.ENERGY v3, MLPerf Power) by server, idle and data-centre PUE overhead and location-based lifecycle grid carbon intensity, plus amortised cradle-to-gate hardware embodied emissions (`embodied_g`). Provider PPAs and renewable certificates are never subtracted from the headline figure, and amortised model training is shown only as a separate line where makers publish training figures. The physical model is aligned with GSF SCI (ISO/IEC 21031) and partially compliant with ITU-T L.1801, but does **not** claim formal GHG conformance or certification.

- **[METHODOLOGY.md](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md):** Full scope, [boundary and exclusion gap table](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#boundary-and-exclusion-gap-table) (what is not counted, rough magnitude, and direction of bias; [`data/boundary_gaps.json`](https://github.com/fiacrerougieux/gramly/blob/main/data/boundary_gaps.json)), closed-model sizing, grid backend hierarchy, dataset inventory, ISO/GHG Protocol standards alignment and academic references.
- **[LLM Energy Anatomy Gallery](https://fiacrerougieux.github.io/gramly/gallery.html):** Offline-reproducible visual reference ([`data/energy_gallery.json`](https://github.com/fiacrerougieux/gramly/blob/main/data/energy_gallery.json), CSV export) comparing 49 open-weight and closed models with shared log-scale uncertainty whiskers, electricity anatomy stacks, A/B Footprint Diff and silicon generation efficiency.
- **[AI Inference Disclosure Index](https://fiacrerougieux.github.io/gramly/disclosure-index.html):** Versioned, schema-validated open dataset ([`data/disclosure_index.json`](https://github.com/fiacrerougieux/gramly/blob/main/data/disclosure_index.json), CSV exports and [longitudinal disclosure changelog](https://github.com/fiacrerougieux/gramly/blob/main/reports/Disclosure%20changelog.md)) covering 45 graded companies, 78 mapped inference providers and 51 lifecycle grid zones.
- **[Endpoint Carbon Label & RFP Generator](https://fiacrerougieux.github.io/gramly/label.html):** Interactive SVG/JSON/Markdown endpoint label and RFP comparison tool (`grams-label` / `npx gramlyai label`), paired with `grams-report --procurement` for team Scope 3 Category 1 / ISO 14064-1 modelled screening exports.
- **[Gramly Compare](https://fiacrerougieux.github.io/gramly/compare.html)** scores native Gramly, EcoLogits and green-ai against 18 MLPerf wall measurements and replays 50 synthetic requests. Inspect pairwise differences, change cache assumptions and see separate Token-Energy Law decode estimates. [Reproduce the results or swap estimators in your own proxy](studies/comparison/README.md).
- **[Calibration Leaderboard](https://fiacrerougieux.github.io/gramly/calibration.html):** Reproducible offline head-to-head benchmark ([`reports/Calibration leaderboard.md`](https://github.com/fiacrerougieux/gramly/blob/main/reports/Calibration%20leaderboard.md)) scoring Gramly, EcoLogits, `green-ai` and Token-Energy Law across 470 pinned AC wall-power and ML.ENERGY v3 GPU runs.
- **[reports/README.md](https://github.com/fiacrerougieux/gramly/blob/main/reports/README.md):** Index of CI-verified validation reports (`Model`, `Wall`, `Serving`, `Candidate`, `Router baseline audit`, `Disclosure changelog`, `Calibration leaderboard`), SWE-bench Pareto and disclosure studies, and research notes.
- **[DATA_LICENSES.md](https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md):** Open licences, citations and refresh commands for every vendored dataset.
- **Provider data corrections:** Open a [Provider Data Correction](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml) issue to update hardware, regions, PUE or on-site power sources.

[Help close a data gap](https://github.com/fiacrerougieux/gramly/labels/data-gap), [contribute a paired meter export](https://github.com/fiacrerougieux/gramly/issues/36) or read [how changes are reviewed](https://github.com/fiacrerougieux/gramly/blob/main/GOVERNANCE.md).

## Citation

To cite the exact **v0.8.0** archive, use [10.5281/zenodo.25550644](https://doi.org/10.5281/zenodo.25550644). To cite Gramly across all versions, use [10.5281/zenodo.25550643](https://doi.org/10.5281/zenodo.25550643).

If you use Gramly (`grams-per-token`), its datasets or its validation reports in research or engineering work, use GitHub's **Cite this repository** button (backed by [CITATION.cff](https://github.com/fiacrerougieux/gramly/blob/main/CITATION.cff)) or cite the release directly:

```bibtex
@software{rougieux_gramly_2026,
  author  = {Rougieux, Fiacre},
  title   = {Gramly (grams-per-token)},
  version = {0.8.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/fiacrerougieux/gramly}
}
```

See [METHODOLOGY.md](https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md#how-to-cite) for citing pinned release tags, provenance hashes and Zenodo archival DOIs.

## Development, security and licence

This repository is developed with AI agents assisting across literature synthesis, planning, coding and adversarial audits, under human direction, review and accountability. Core estimates, browser calculator constants, the provider scorecard and validation reports are guarded by deterministic offline CI checks across Python 3.11–3.13, Bun/TypeScript, macOS and Windows.

```bash
python3 scripts/no_network.py -- python3 -m unittest discover -v
ruff check .
cd app && bunx tsc --noEmit && python3 ../scripts/no_network.py -- bun test
```

Keep personal exports and decision ledgers in `local/` (git-ignored). Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`python3 scripts/release.py --lint`).

- **Contributing & repo map:** [CONTRIBUTING.md](https://github.com/fiacrerougieux/gramly/blob/main/CONTRIBUTING.md) · [AGENTS.md](https://github.com/fiacrerougieux/gramly/blob/main/AGENTS.md) · [app/AGENTS.md](https://github.com/fiacrerougieux/gramly/blob/main/app/AGENTS.md)
- **Security & community:** [SECURITY.md](https://github.com/fiacrerougieux/gramly/blob/main/SECURITY.md) · [CODE_OF_CONDUCT.md](https://github.com/fiacrerougieux/gramly/blob/main/CODE_OF_CONDUCT.md) · [CHANGELOG.md](https://github.com/fiacrerougieux/gramly/blob/main/CHANGELOG.md)
- **Licence:** Code under the [MIT License](https://github.com/fiacrerougieux/gramly/blob/main/LICENSE); third-party datasets documented in [DATA_LICENSES.md](https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md).
