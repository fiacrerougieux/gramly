# Gramly

**Your AI footprint, in grams.**

Gramly is a local dashboard for Claude Code, Codex CLI, pi, OpenCode, Gemini CLI and Antigravity CLI. Import your sessions to see which projects account for the most emissions, compare estimated costs and search past conversations. Chat and request tracing are optional.

The dashboard shows your estimated climate impact in carbon dioxide equivalent (CO₂e) and as a driving distance. For example, 1 kg CO₂e is roughly the emissions from driving 4 km in an average US petrol vehicle, using the [US EPA conversion](https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator-calculations-and-references).

[Install the app](#quick-start) · [Explore the dashboard](#explore-the-dashboard) · [Try the calculator online](https://fiacrerougieux.github.io/grams-per-token/)

![Gramly overview with estimated emissions over time, top projects and recent sessions](app/screenshots/overview.png)

*Based on 99 real sessions with identifying labels replaced and dates shifted. Usage totals and estimates are unchanged.*

## Quick start

On macOS or Linux, install [Node.js 22 or later](https://nodejs.org/) and [Python 3.11 or later](https://www.python.org/downloads/). With `python3` available in your terminal, run

```sh
npx gramlyai
```

Approve installation of [gramlyai](https://www.npmjs.com/package/gramlyai) if prompted. Open the local address printed in the terminal. Gramly tries port 3187 first and picks another if needed. Leave the terminal running and press Ctrl+C to stop. Run the same command to reopen Gramly.

<details>
<summary>Run from source with Bun</summary>

Install [Git](https://git-scm.com/downloads), [Bun](https://bun.sh/) and [Python 3.11 or later](https://www.python.org/downloads/). Run these commands in a macOS or Linux terminal. Keep the full checkout because the app uses the Python estimator in the repository root.

```bash
git clone https://github.com/fiacrerougieux/grams-per-token
cd grams-per-token/app
bun install --frozen-lockfile
PORT=3187 EMISSIONS_PORT=8797 bun start
```

Open the **full private link** printed by Gramly, including the part after `#`. A new link is generated on every start. Keep it private. If a port is busy, change its number above. Press Ctrl+C to stop.

Chat tools use the directory where you started Gramly. Set `GRAMLY_WORKSPACE=/path/to/project` before starting to choose a different folder. The home directory and filesystem root are disabled for chat. The dashboard and imports still work there. Review proposed edits and shell commands carefully before approving them.

</details>

**Privacy:** The dashboard needs no API key. The app saves imported message text locally for search. The npm version uses `~/.grams-per-token/token-trace.sqlite`. Source installs use `app/data/token-trace.sqlite` by default. Keep these files private. If you use chat with a hosted model, your chat requests go to that provider.

1. Open **Import** and click **Scan for local sessions**.
2. Select your sources and choose the last 7, 30 (default) or 90 days, **All time**, or **Custom dates**. Both calendar dates are included. The app imports whole sessions by local start date and keeps earlier imports. The optional 100-file limit applies to the most recently modified matching files.
3. Click **Import selected sessions**. Overview opens with the same date filter. **All time** shows the span from your first to last dated session. Active days count distinct dates when sessions started.
4. Select **Tokens** or **Estimated cost** to change the chart and rankings.

![Import screen with local sources and a custom date range](app/screenshots/import.png)

## Explore the dashboard

Choose 7, 30 or 90 days on **Overview** to compare with the previous period. Import both periods for a meaningful comparison. A token is a small piece of text processed by a model. Emissions per million tokens help you compare periods with different amounts of usage.

The dashboard estimates emissions from GPU benchmarks, data-centre efficiency and the likely electricity grid. The **Footprint** view shows the low, mid and high estimates. These ranges can miss actual electricity use. In [six optimized server benchmarks](reports/Wall%20validation.md), Gramly estimated 3.05 to 7.14 times the electricity measured at the wall. All six readings fell below the range. Interactive chat can run under different conditions. Costs use API list prices and may differ from your bill.

> [!WARNING]
> **Emissions are estimates.** Each emissions range is built from public sources that can be incomplete or out of date, and closed models (Claude, GPT, Gemini, Grok) have no published size. Do not use these figures for formal greenhouse-gas reporting. See [Limitations](#limitations).

| Projects by token usage | Model combinations by estimated cost |
| --- | --- |
| ![Projects ranked by token count](app/screenshots/projects.png) | ![Models grouped by session and ranked by estimated cost](app/screenshots/models.png) |

<details>
<summary>View session history and the carbon footprint estimate</summary>

![June sessions sorted by token count](app/screenshots/sessions.png)

![June footprint with a custom 30-day range and daily estimates](app/screenshots/footprint.png)

</details>

## Additional tools

- **[Explainer and calculator](https://fiacrerougieux.github.io/grams-per-token/)**: a web page that follows one coding-agent task from prompt to grams of CO₂e, then estimates the CO₂e of any model, provider and token count. It also ranks 21 AI companies in a tier list, S to F, by how much they disclose about where and how your requests run. Nothing to install.
- **Your usage report**: `python3 report.py` (or `grams-report`) reads the logs your AI coding tools already keep (Claude Code, Codex CLI, pi, OpenCode, Gemini CLI, Antigravity CLI) or an OpenRouter export, and writes a private page on your machine showing your carbon, what the same usage would cost at API prices, and the three changes that would cut it most.
- **Claude Code status line**: `grams-statusline` (or `npx -y gramlyai statusline`) plugs into Claude Code's `statusLine` setting to show the active session's running CO₂e range offline in your terminal.
- **Carbon-aware router** (experimental): `python3 router.py openai/gpt-oss-120b` ranks the providers that serve a model on [OpenRouter](https://openrouter.ai) (one API in front of many model hosts) by estimated CO₂e per request. With what providers publish today the estimates usually overlap too much to call, and it says so: in the latest audit it declined to choose for 15 of 17 models.

Under the hood, the report and router share one estimator, [`token_carbon.py`](#python-library), which you can also call from Python, and the web page runs a tested JavaScript copy of it; the report's advice is also available on its own as the [reduction advisor](#reduction-advisor).

Run the standalone tools from the repository root with Python 3.11 or later. They require no additional packages.

```bash
# Your usage report: lists the logs it found and asks before reading them,
# then writes ./grams-per-token-report/report.html. Message text is never kept, shown or sent.
python3 report.py

# Router: rank providers for one model (no key; reads OpenRouter's public endpoint list)
python3 router.py openai/gpt-oss-120b
```

The router uses each grid's average carbon intensity, not the effect of one extra request, so a lower number means a cleaner share of the grid on paper, which may not mean less carbon actually emitted. See [Router details](#router-details) and the [router baseline audit](./reports/Router%20baseline%20audit.md).

## Usage report details

`python3 report.py` reads the logs AI coding tools already keep and writes `report.html` (one self-contained page) and `report.json` (the same numbers).

| Source | Where it looks | Flag |
| :--- | :--- | :--- |
| Claude Code | `$CLAUDE_CONFIG_DIR/projects`, `~/.claude/projects`, `~/.config/claude/projects` | `--claude-dir`, `--no-claude` |
| Codex CLI | `$CODEX_HOME/sessions`, `~/.codex/sessions` | `--codex-dir`, `--no-codex` |
| pi | `$PI_AGENT_DIR/sessions`, `~/.pi/agent/sessions` | `--pi-dir`, `--no-pi` |
| OpenCode | `$OPENCODE_DATA_DIR`, `${XDG_DATA_HOME:-~/.local/share}/opencode` (`opencode.db` and JSON exports) | `--opencode-dir`, `--no-opencode` |
| Gemini CLI | `$GEMINI_CLI_HOME/.gemini/tmp`, `~/.gemini/tmp` | `--gemini-dir`, `--no-gemini` |
| Antigravity CLI | `~/.gemini/antigravity-cli/brain` | `--antigravity-dir`, `--no-antigravity` |
| OpenRouter | Activity CSV exported from the website (or generation JSON/JSONL) | `--openrouter-csv FILE` |

- **Private by default.** The first screen lists what was found and asks before importing (`--yes` skips the question). Only model names, token counts, timestamps and hashed project and session ids are kept. Log lines are parsed in memory, so message text passes through the parser, but it is never stored, shown or sent; where an OpenRouter export includes prompts, they are hashed locally to spot repeated calls and the text is discarded. Nothing is sent anywhere: grid intensity is each zone's annual average (offline mode), unless you pass `--online`. The page has a strict Content-Security-Policy and renders every logged value as text. `--share` writes a version for posting or coursework, with projects as letters and dates to the week; `--project-names` shows folder names instead of hashes on your own copy.
- **One record per call.** Claude Code lines are deduplicated on message and request id, and cache reads and writes are added back to the prompt; Codex uses its per-response usage records (or the per-call counts, never the running totals). Unknown lines are skipped and counted in the report.
- **Closed models** (Claude, GPT, Gemini) are run through `footprint()` three times, at the low, mid and high size pairs of their tier in [`data/closed_model_sizes.json`](./data/closed_model_sizes.json); the size spread (low and high runs against the mid) and the mid run's serving band are combined as independent factors on a log scale, so the range is narrower than the low run's low to the high run's high (the report gives that envelope too, as the range with every extreme at once). The pairs are stated assumptions anchored to published open-weight sizes, and the report says how much of the total rests on them. Open-weight models use their published sizes.
- **Totals** add low, mid and high across calls separately, never root-sum-square across calls, and never from summed tokens. Embodied hardware is its own line. Cost uses list prices pinned from OpenRouter ([`data/list_prices.json`](./data/list_prices.json), refreshed by `scripts/update_list_prices.py`), shown as API-equivalent for subscription use.
- **Advice** reruns your own calls as what-ifs: compacting contexts above 100k tokens, running subagents on a mid-tier model, and keeping the prompt cache through short breaks; open-weight OpenRouter calls also get the Reduction Advisor's levers.
- **Fast re-runs.** Normalised calls and estimates are cached in `~/.cache/grams-per-token/usage_report.sqlite`; only new or changed log files are read again. The cache keeps each call's key only as a hash (agent name plus 24 hex digits), never the raw session, conversation or response id, nor a log file's path. A cache written by an older version is emptied and compacted on first use, so its old rows do not stay in the file.
- `GPT_OFFLINE=1` (or `footprint(..., offline=True)`) gives the same offline behaviour to any other use of the estimator.

## Claude Code status line

Add a live offline CO₂e range to Claude Code's terminal status bar in `~/.claude/settings.json` (run `grams-statusline --print-config` to print the snippet):

```json
{
  "statusLine": {
    "type": "command",
    "command": "grams-statusline"
  }
}
```

Or use `npx -y gramlyai statusline` if you installed the npm package instead of the Python package. Pass `--verbose` for token counts and cache share, `--with-cost` to show Claude Code's session cost beside the CO₂e range, `--provider "Amazon Bedrock"` or `--provider Google` when using Bedrock or Vertex, or `--json` for scripting. The command reads only the active session transcript locally and caches numeric aggregates by hashed path (no prompts or paths are stored).

## Python library

[`token_carbon.py`](./token_carbon.py) holds the estimator the report and router use; the web page runs a JavaScript copy in [`docs/estimator.js`](./docs/estimator.js), kept in step by [`tests/test_calculator_parity.py`](./tests/test_calculator_parity.py). Install from PyPI with `uv tool install grams-per-token` or `pip install grams-per-token` (Python 3.11+, zero runtime dependencies), which provides the `grams_per_token` package and five commands: `grams-per-token`, `grams-report`, `grams-statusline`, `grams-advisor` and `grams-router`.

Estimate a request without sending it with `footprint()`, pass any OpenAI, Anthropic, Google GenAI or OpenRouter response directly to `footprint_from_response()` (open-weight models or explicit `total_b=`/`active_b=`) or `report.estimate_response()` (closed models with stated tier bands and API list cost), or send a live OpenRouter call (needs `OPENROUTER_API_KEY`):

```bash
python3 token_carbon.py "Explain PUE in one line" --model deepseek/deepseek-r1 --provider deepinfra
```

To estimate a request offline, with no key and no network, pass `footprint()` an OpenRouter generation record (or pass a raw OpenAI / Anthropic / Gemini SDK response to `footprint_from_response()` / `report.estimate_response()`):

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

Energy is measured GPU benchmark energy for the model and tokens, times host and facility overhead (PUE), times the carbon intensity of the grid where the request probably ran, plus a share of the hardware's manufacturing footprint. Accuracy against external measurements is checked in [`tests/test_calibration.py`](./tests/test_calibration.py) and [`scripts/validate_model.py`](./scripts/validate_model.py).

From a local checkout, `uv tool install .` or `pip install .` installs the same package and commands.

When a provider may serve a request from several grid zones, the range always spans the lowest to highest candidate zone intensity. Providers without a published traffic split use the unweighted mean as the midpoint, while broad regional pools (`@US`, `@EU`, `@GLOBAL`) and `Azure` EU weight the midpoint by open operating-capacity / metered-electricity priors (`group_weights` / `zone_weights` in `data/provider_zones.json`).

Every entry point (`footprint()`, the router, the advisor and the usage report) finds those zones with one function, `candidate_zones()`: the endpoint tag first (`mistral/eu`), then a `data_region` of `us` or `europe`, then the provider's listed sites that were serving on the call's date. `CarbonOpenRouter.chat()` checks the PUE, model sizes, batch and speculative-decoding mode before it sends the paid request. With `--json`, the estimate's own record stays under `provenance` and the run's code and input hashes go under `run_provenance`.

## Reduction advisor

`report.py` already applies these levers to OpenRouter calls; use [`advisor.py`](./advisor.py) (also on the web page) on its own for OpenRouter logs, or `--demo` to see it. It reads OpenRouter generation logs (JSONL, JSON or Activity CSV) and ranks changes that cut the energy used, such as a smaller model, capped reasoning, better prompt caching, shorter contexts or dropped repeat calls, separately from changes that only move the load to a cleaner grid. A record with no session ID or no cached-token count is treated as unknown, in the advisor and the usage report alike, so it is never evidence for caching advice.

```bash
python3 advisor.py --demo
python3 advisor.py local/openrouter_activity.csv --task coding --min-quality 0.70
```

## Router details

```bash
# Choose across models whose coding benchmark score is at least 0.70 (0–1 scale)
python3 router.py --models deepseek/deepseek-r1,minimax/minimax-m2.5,moonshotai/kimi-k2.5 \
  --task coding --min-quality 0.70

python3 router.py openai/gpt-oss-120b --log-decision local/decisions.jsonl --task-id t1 --arm carbon
python3 router.py record-execution local/decisions.jsonl --from-response local/response.json --accepted
python3 router.py settle local/decisions.jsonl
```

`router.py` ranks endpoints by full per-request **attributed** operational CO2e (`IT energy x PUE x harmonised lifecycle grid intensity`) and, with `--models ... --task coding --min-quality 0.70`, optimises **gCO2e per resolved task**. `--log-decision` writes a settleable record; `router.py settle` replays logged decisions against historical grid data, labelled a forecast replay unless an execution record shows the routed call ran. With observed tokens, the serving provider and a task ID in that record, settlement re-estimates energy for what ran and reports energy and CO2e per accepted result, per trial arm and per week, each figure labelled metered or modelled. The baseline is always modelled, because a meter reading covers only the request that ran, so a metered call is reported as metered against a modelled baseline, never as a measured saving. The baseline per accepted result covers the same checked tasks as the chosen side, the same request recorded twice counts once, and replay uses the batch, speculative decoding and model size that were scored. `router.py record-execution` attaches what ran to a logged decision (from flags or an OpenRouter response file), and `--dispatch` sends a prompt to the chosen endpoint and logs it. Every decision records the estimator version, code revision and input-file hashes.


## Development

**How this repository is built.** This project is developed with AI agents assisting across literature synthesis, planning, coding and adversarial audits, under human direction, review and accountability. Because AI-generated code and prose can drift or miss edge cases, core estimator outputs, web calculator constants, the provider scorecard and the CI-verified validation reports are guarded by deterministic offline checks (`scripts/no_network.py`, `scripts/validate_model.py --check`, `scripts/audit_router_baselines.py --verify`, `scripts/sync_web_constants.py --check`, plus `tests/test_scorecard.py` and `tests/test_wall_validation.py` / `tests/test_serving_validation.py` / `tests/test_serving_candidate.py`), while scripted studies and research memos are point-in-time snapshots. Primary sources are tracked in [`DATA_LICENSES.md`](./DATA_LICENSES.md), [`reports/README.md`](./reports/README.md) labels the verification status of every tracked report, agent instructions live in [`AGENTS.md`](./AGENTS.md) and [`app/AGENTS.md`](./app/AGENTS.md), vulnerability reporting is in [`SECURITY.md`](./SECURITY.md), and community standards are in [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md).

Keep your own exports, response files and decision ledgers in `local/`, which git ignores, as the examples above do. [`CONTRIBUTING.md`](./CONTRIBUTING.md) maps which files are sourced data, which are generated and which are notes, states the AI-assisted contribution policy, and says what a pull request should include.

Run the offline test suite with `python3 -m unittest discover -v`. CI runs it across Python 3.11 to 3.13 as `python3 scripts/no_network.py -- python3 -m unittest discover -v`, which blocks every non-loopback connection (in the processes the tests start too), gives the run an empty cache and fails if anything tried to connect; `ruff check .` lints with pyflakes rules. When changing the Gramly local dashboard in `app/`, run `cd app && bunx tsc --noEmit && bun test` and `python3 scripts/build_npm.py` (also checked in CI).

Commit subjects follow [Conventional Commits](https://www.conventionalcommits.org/), with the area as the scope: `feat(usage-report): read Cursor logs`, `fix(router): pass the call date`, `data(provider-zones): add Memphis (TVA)`. `feat` bumps the minor version; `fix`, `perf` and `data` (sourced data that changes estimates) bump the patch; `!` or a `BREAKING CHANGE:` footer bumps the major (the minor while the version is 0.x); `docs`, `test`, `ci`, `build`, `refactor`, `style`, `revert` and `chore` do not release on their own. CI checks every commit since the last tag; `git config core.hooksPath .githooks` checks each message as you commit. To release, `python3 scripts/release.py` shows the next version, and `--write` moves the Unreleased notes in `CHANGELOG.md` under it, adds the commits by type, updates `__version__` (recorded with every estimate as `estimator_version`), commits and tags. Then `git push --follow-tags`.

## Public data refreshes

- Run `python3 scripts/refresh_openrouter_volumes.py --days 30` with `OPENROUTER_API_KEY` to write an attributed token-volume summary. Add `--dry-run` to print it. The weekly GitHub Actions workflow checks the refresh and attribution when the repository secret is configured.
- Run `python3 scripts/refresh_epoch_priors.py` to build the fleet-vintage prior from Epoch's public CSVs. The campus export lists addresses. Supply verified coordinates before using it for a spatial check.
- Run `python3 scripts/check_eia860_btm.py --eia generators.csv --sites campuses.json --json` to find nearby generators. Join the EIA generator export to the plant coordinates by plant ID first. A nearby generator is a candidate for follow-up on behind-the-meter supply.

## API keys

Nothing needs a key except live calls (`token_carbon.py`, `router.py --dispatch`) and the maintainer refresh scripts. Adding free grid keys (used by the router, the library and `report.py --online`) replaces annual averages with live operator data.

| Key | Needed for | Where to get it | Env var (or macOS keychain item) |
|---|---|---|---|
| **OpenRouter** | Live calls: `token_carbon.py`, `router.py --dispatch` | [openrouter.ai/keys](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` (`openrouter-api-key`) |
| **EIA Open Data** | Live hourly US grids (free, instant) | [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) | `EIA_API_KEY` (`eia-api-key`) |
| **ENTSO-E** | Live 15-min EU grids (free) | Register at [transparency.entsoe.eu](https://transparency.entsoe.eu/), email `transparency@entsoe.eu` (`Restful API access`), then create a token in settings | `ENTSOE_API_KEY` (`entsoe-api-key`) |
| **Open Electricity** | Live 5-min Australian grids (NEM regions + WA), free, CC BY-NC 4.0 | [platform.openelectricity.org.au](https://platform.openelectricity.org.au/) | `OPENELECTRICITY_API_KEY` (`openelectricity-api-key`) |
| **Electricity Maps** | Global 15-min consumption mix (paid) | [portal.electricitymaps.com](https://portal.electricitymaps.com/) | `ELECTRICITYMAPS_API_KEY` (`electricitymaps-api-key`) |

On macOS you can store keys in Keychain instead of environment variables (environment variables always take precedence over Keychain; omit the secret value after `-w` so it is prompted interactively and not saved in shell history):

```bash
security add-generic-password -s openrouter-api-key -a "$USER" -w
security add-generic-password -s eia-api-key -a "$USER" -w
```

## How Gramly compares

| Tool | Primary focus | Strengths | Where Gramly differs |
| :--- | :--- | :--- | :--- |
| **Gramly (`grams-per-token`)** | Cloud APIs and coding agents (Claude Code, Codex CLI, pi, OpenCode, Gemini CLI, Antigravity CLI, OpenRouter) | Zero-dependency Python core, local dashboard, live Claude Code status line, prefill + KV cache + reasoning + embodied hardware, low/mid/high uncertainty bands, counterfactual reduction advice, 21-company disclosure scorecard | Models cloud/API inference rather than metering your own laptop or local GPU |
| **[EcoLogits](https://github.com/genai-impact/ecologits)** | Programmatic Python/JS SDK instrumentation for cloud APIs | Mature monkey-patching wrappers for OpenAI, Anthropic, Mistral, Google, Cohere and Hugging Face | Gramly adds prompt/prefill and KV-cache energy, empirical InferenceX/ML.ENERGY hardware tiers, explicit closed-model size bands, coding-agent log importers and counterfactual reduction advice |
| **[CodeCarbon](https://github.com/mlco2/codecarbon)** / `codecarbon-gui` / `carbon-proxy` | Local hardware and self-hosted models (Ollama, vLLM) | Measures real local CPU/GPU/RAM power draw (RAPL, NVML, powermetrics) | Use CodeCarbon or `carbon-proxy` to meter local hardware; use Gramly for hosted cloud API and coding-agent footprints |
| **[claude-carbon](https://github.com/gwittebolle/claude-carbon)** | Claude Code terminal/desktop plugin | Live Claude Code counter, SQLite history, shareable cards and PR comments | Gramly supports six coding agents plus OpenRouter, ships `grams-statusline` for Claude Code, reports full uncertainty ranges instead of a single point number and ranks what-if reductions |
| **[green-ai](https://github.com/georgiostsokas/green-ai)** | Multi-format log analytics and Streamlit dashboard | CSV/Excel/Parquet log explorer, prompt caching, reasoning and water estimates | Gramly has no Python runtime dependencies, pairs a static web calculator with a local dashboard, excludes unverified site-level WUE water guesses and publishes CI-checked empirical validation reports |

## Scope

| Item | Included | Notes |
|---|---|---|
| Operational electricity (GPU, host, idle, PUE) | Yes | Measured InferenceX sweeps where available; ML.ENERGY v3 two-term decode + additive model-config KV decode law (`KV_BETA_J_PER_GB * K_KV * L_bar`) + routing-aware MoE coverage + FLOP prefill otherwise; optional `--speculative {mtp,eagle}` and `--regime {single_node,interactive,single_stream,agentic_single_stream,large_ep}`; independent factors combined via log-space RSS |
| Hardware embodied emissions | Yes | Hardware-specific GPU (NVIDIA ISO 14067 PCFs) + host chassis manufacturing, plus 25–40% for racks, networking and the data-centre building (`INFRA_EMBODIED_UPLIFT_BAND`, arXiv:2608.06733; not added where a hardware LCA already includes them, as for Google TPUs), amortized over 5 years (4-6 yr band) with fleet idle allocation (`embodied_g`) |
| Reasoning / chain-of-thought tokens | Yes | Included in OpenRouter's `native_tokens_completion` count; noted when `native_tokens_reasoning` is reported |
| Model training amortization | Separate line | `Footprint.training`: maker's location-based tCO2e ÷ assumed lifetime tokens × request tokens, low/mid/high; only for models whose maker publishes training compute or emissions ([`data/training.json`](./data/training.json)) |
| Datacenter cooling water (WUE) | No | Rarely disclosed at site level |
| Marginal grid intensity (MOER / SRMER) | No | Routing and accounting use average grid carbon intensity |

## Closed models

`MODELS` only lists open-weight models with published total and active parameter counts. Proprietary model families are excluded:

- OpenAI (`openai/gpt-*`, `openai/o1*`, `openai/o3*`, `openai/o4*`), except open-weight `openai/gpt-oss-120b` and `openai/gpt-oss-20b`
- Anthropic (`anthropic/claude-*`)
- Google (`google/gemini-*`), except open-weight `google/gemma-*`
- xAI (`x-ai/grok-*`)

The usage report sizes closed models automatically from [`data/closed_model_sizes.json`](./data/closed_model_sizes.json) (see [Usage report details](#usage-report-details)). In the library, to estimate a closed model, pass explicit `total_b=` and `active_b=` values to `footprint()`. Any model outside `MODELS` gets `provenance["model_size_source"] = "user_estimated"`, an extra `-35%/+55%` (`0.65x-1.55x`) size-uncertainty factor, and an `[estimated size]` tag in `Footprint.summary()`.

## Grid backends (tried in order)

| Priority | Source | Coverage | Resolution | Key (macOS keychain / env) |
|---|---|---|---|---|
| 1 | Electricity Maps API | All zones | 15 min | `electricitymaps-api-key` / `ELECTRICITYMAPS_API_KEY` |
| 2 | UK NESO Carbon Intensity | `GB` | 30 min | none |
| 3 | ENTSO-E Transparency | 74 EU zones | 15–60 min | `entsoe-api-key` / `ENTSOE_API_KEY` |
| 4 | EIA Open Data | US balancing areas | Hourly (~1 day lag) | `eia-api-key` / `EIA_API_KEY` |
| 5 | Open Electricity | Australia: `AU-NSW`, `AU-VIC`, `AU-QLD`, `AU-SA`, `AU-TAS`, `AU-WA` | 5 min (newest slot with rooftop solar reported) | `openelectricity-api-key` / `OPENELECTRICITY_API_KEY` |
| 6 | [`data/annual_intensity.json`](./data/annual_intensity.json) | 51 zones | Annual | none (offline fallback) |

Cloud regions (`aws:eu-west-1`, `azure:swedencentral`, `gcp:europe-west1`) resolve via Electricity Maps' data centre map, downloaded at runtime and cached in `~/.cache/grams-per-token/`.

`router.py` uses average carbon intensity (ACI) rather than marginal emission rates. Electricity Maps discontinued its marginal endpoints, WattTime's free tier only exposes `co2_moer` for `CAISO_NORTH`, and no free live marginal feed covers Europe or the UK. Average intensity aligns with location-based GHG Protocol Scope 2 attribution (Sukprasert et al. 2024), while Wiesner & Kao (2025) note that short-run marginal signals are neither reliable nor actionable for standard customer routing. Because average-grid routing reallocates Scope 2 attribution rather than guaranteeing physical system-wide abatement, `router.py` reports attributed CO2e differences rather than "CO2e saved".

**Renewable contracts.** Every estimate is location-based: the physical grid where the load runs, plus any reported on-site generation. Providers' PPAs and renewable certificates are not subtracted, because under the GHG Protocol only the company that buys and retires them can count them, and the Software Carbon Intensity spec excludes them. `token_carbon.py --claims` and the calculator's "Provider contracts" panel show them separately: an hourly-matched band for Google Cloud regions (from Google's published carbon-free energy share, [`data/google_cfe.json`](./data/google_cfe.json), refreshed with `python3 scripts/refresh_google_cfe.py`) and the provider's own annual claim as text for everyone else. The headline grams never change. See [`reports/Provider PPAs and renewable accounting.md`](./reports/Provider%20PPAs%20and%20renewable%20accounting.md).

## Data and reports

See [`reports/README.md`](./reports/README.md) for the full index of git-tracked reports and their verification status (CI-verified generated reports, scripted studies and protocols, and point-in-time research memos).

- [`data/disclosure.json`](./data/disclosure.json): the provider disclosure scorecard. 21 model makers, clouds and inference hosts graded 0 to 3 on eight disclosures (where requests run, PUE, chips, model size, energy per request, emissions accounting, water and embodied impacts, and, for model makers only, training emissions of the current flagship), each grade with its source, a verbatim quote and the date checked. `python3 scripts/scorecard.py` turns it into [`data/scorecard.json`](./data/scorecard.json) and [`data/scorecard.csv`](./data/scorecard.csv): the grades plus one reference request (gpt-oss-120b, 500 tokens in and out) estimated from each company's name alone, from what it publishes, and as if location, PUE and chip were published. The web page turns the grades into a tier list: each company's share of the points available to it (model makers are graded on eight items, clouds and hosts on six), with S at 75% and up, A at 40%, B at 30%, C at 20%, D at 10% and F below. No company reaches S. A monthly GitHub Action ([`disclosure-watch.yml`](./.github/workflows/disclosure-watch.yml), [`scripts/watch_disclosure.py`](./scripts/watch_disclosure.py)) re-reads every cited page and OpenRouter's declared data centres and opens a pull request when disclosure wording changes; it never changes a grade. With an `ANTHROPIC_API_KEY` repository secret it adds a short model reading of the changes. The job that fetches pages and holds the key has read-only access; a second job, which runs no repository code, opens the pull request. Actions are pinned to commit SHAs and the SDK to the hash-locked [`scripts/requirements-watch.txt`](./scripts/requirements-watch.txt).
- [`data/inferencex_power.json`](./data/inferencex_power.json): single-GPU, single-precision `J/out-tok` sweeps (`1k/1k` and `8k/1k`) and binned speed-vs-energy curves from SemiAnalysis InferenceX (Apache-2.0), plus TDP-provisioned `Llama-3.3-70B-Instruct-FP8` bridge rows. Refresh quarterly with `python3 scripts/refresh_inferencex.py`.
- [`data/mlenergy_v3.json`](./data/mlenergy_v3.json): 453 steady-state GPU energy sweeps (`H100` and `B200`) across 10 dense models (`8B` to `405B`) and 8 MoE models from the ML.ENERGY Benchmark v3 dataset (Apache-2.0), as compiled into `ml-energy/leaderboard@2bdd007`. Refresh with `python3 scripts/refresh_mlenergy.py` (or `--with-hf-prompts` with `HF_TOKEN`).
- [`data/mlperf_power.json`](./data/mlperf_power.json): 12 deduplicated audited whole-node AC wall-power rows (`Llama-3.1-8B`, `Mixtral-8x7B`, `Llama-2-70B`, `Llama-2-70B-interactive`, `Llama-3.1-405B`; distinguishing `H100-NVL` from 700W SXM) from MLCommons MLPerf Inference Power v5.0 and v5.1 (Apache-2.0). Refresh with `python3 scripts/refresh_mlperf.py`.
- [`data/provider_hardware.json`](./data/provider_hardware.json): H100-relative GPU multipliers (`H200`, `B200`, `B300`, `GB200`, `GB300`, `MI355X`, `MI300X/325X`), known `(provider, model)` deployments, evidenced non-GPU proxy profiles (`Groq`, `Cerebras`, `SambaNova`, `Tenstorrent`), and default fleet mixes. Override any call with `--hardware` or `--regime large_ep`.
- [`data/provider_zones.json`](./data/provider_zones.json): 73 OpenRouter providers mapped to grid zones with confidence tags, operating-capacity midpoint priors (`group_weights` for `@US`, `@EU`, `@GLOBAL`, plus Microsoft FY25 metered MWh weights on `Azure` EU; `[min, max]` always spans the full candidate set; see [`capacity_priors_2026.md`](./research_notes/Operating%20capacity%20zone%20priors/capacity_priors_2026.md)), published fleet PUEs (Google `1.09`, AWS `1.14`, Azure `1.17`, Nebius `1.25`), facility-class PUE bands, zone-scoped on-site gas blends (xAI TVA + BTM, OpenAI ERCOT, MARA ERCOT), and the renewable-contract claims each provider publishes (`procurement`).
- [`data/annual_intensity.json`](./data/annual_intensity.json): annual grid averages for 51 zones harmonised to IPCC 2014 lifecycle basis (Ember 2024/2025, plus lifecycle-harmonised US EPA eGRID2023 Rev 2, ECCC NIR, and Australian DCCEEW NGA Factors 2025 for all seven state and territory grids).
- [`reports/Model validation.md`](./reports/Model%20validation.md): offline empirical **accuracy** suite (distinct from Python-to-JS **fidelity** in [`tests/test_calculator_parity.py`](./tests/test_calculator_parity.py)): LOMO cross-validation for dense H100 models (`0.73x-1.23x`, log-SD `0.18`), MoE LOMO (`1.02x`, log-SD `0.31`), unseen Tier-3 MoE checks (`10/10` band coverage with `kappa = 3.5`), GPQA/chat additive KV scaling (`1.00x`, log-SD `0.055`), Berget node-draw conservation, 2026 external benchmarks (Token-Energy Law, SIMPLE Table 7, Vellaisamy et al., speculative decoding), component shares against Google Aug 2025 (accelerator / host / idle / facility `52% / 31% / 9% / 8%` for a 70B model on GPUs, against Google's `58% / 25% / 10% / 8%` on TPUs, whose trays carry less host per chip), literature Wh+CO2e anchors, and variance attribution (reproducible via `python3 scripts/validate_model.py`; CI fails when `--check` finds the published report differs from a fresh run).
- [`reports/Wall validation.md`](./reports/Wall%20validation.md), [`reports/Serving validation.md`](./reports/Serving%20validation.md) and [`reports/Candidate validation.md`](./reports/Candidate%20validation.md): CI-verified offline validation reports checking default estimates against six power-limited 8-GPU AC wall runs (`tests/test_wall_validation.py`), sequence-cap / concurrency effects (`tests/test_serving_validation.py`), and an experimental serving-aware candidate forecast (`tests/test_serving_candidate.py`).
- [`scripts/validate_stepsplit.py`](./scripts/validate_stepsplit.py): external check of how a measured batch's GPU energy is split among its requests, against the exact Shapley split of StepSplit's H100 subset measurements (Qwen2.5-7B, 16 groups of 8, static and continuous batching). At batch 8 the dense formula needs about `21%` / `19%` of batch energy moved to match, against `28%` / `26%` for the input + 5 × output token rule; gated in [`tests/test_stepsplit.py`](./tests/test_stepsplit.py). A single-model stress test, not a calibration.
- [`scripts/replay_mooncake.py`](./scripts/replay_mooncake.py): replays Mooncake's real conversation and tool/agent traces offline to measure how much input a prefix cache could serve when staying with one provider versus switching each turn, across cache lifetimes (conversation: `37.3%` vs `27.6%` with no expiry, `10.5%` vs `7.5%` at 60 s); gated in [`tests/test_mooncake.py`](./tests/test_mooncake.py). Reuse available, not energy.
- [`scripts/stay_or_switch.py`](./scripts/stay_or_switch.py): runs the router's stay-or-switch decision with those reuse shares on the 97 (model, incumbent) pairs of the pinned snapshot. Charging a cold start on every request keeps 9 of 69 contested tool/agent sessions with a dirtier incumbent with no cache expiry, and 5 at a 10 s cache lifetime; with trace-measured reuse after a switch, 1 stays.
- [`reports/Router baseline audit.md`](./reports/Router%20baseline%20audit.md): comparison of full attributed task-carbon routing against grid-only (`PUE x I`), cheapest (`:floor`), speed, static annual, and carbon-blind baselines across 17 live OpenRouter multi-endpoint open models, showing that **15/17 models abstain** under today's provider disclosure and unshared serving-load uncertainty. `python3 scripts/audit_router_baselines.py --verify` rebuilds it offline from repository files only and checks the result digest, the input hashes and the source-file hashes in its manifest separately; it says "reproduced" only when the inputs are the recorded ones and the digest matches, and CI fails otherwise.
- [`reports/Minimum provider disclosure.md`](./reports/Minimum%20provider%20disclosure.md): estimator sensitivity analysis (information-hiding ablation across InferenceX and ML.ENERGY v3 deployments) measuring ranking accuracy, carbon regret, abstention precision, and asymmetric disclosure bias (`2026-12-05` `v0.3.0` snapshot, not auto-checked by CI; refresh offline via `GPT_OFFLINE=1 python3 scripts/disclosure_study.py --write-report`).
- [`reports/Performance vs CO2e Pareto.md`](./reports/Performance%20vs%20CO2e%20Pareto.md): zero-dollar SWE-bench Verified (`mini-SWE-agent`, `N = 500` shared tasks) Performance vs. CO2e Pareto frontier across 10 open-weight models and 5 closed anchors, with 95% paired bootstrap CIs, exact McNemar p-values, oracle 2-stage cascade upper bounds, noisy-verifier sensitivity, and a dedicated single-stream agent sensitivity panel (`agentic_single_stream` vs. batched API; `2026-12-07` source snapshot, checked by CI; refresh offline via `GPT_OFFLINE=1 python3 scripts/pareto_study.py --write-report` followed by `python3 scripts/sync_web_constants.py`).
- [`reports/Benchmark and estimator comparison.md`](./reports/Benchmark%20and%20estimator%20comparison.md): consistency checks against ML.ENERGY v3, MLPerf Power, InferenceX, Google Gemini (`0.24 Wh` energy), Epoch AI, OpenAI, TokenPowerBench, Mistral LCA, and `llm-carbon-index`.
- [`reports/Non-GPU accelerators.md`](./reports/Non-GPU%20accelerators.md): power, idle floor, and `J/token` analysis of Groq (LPU v1 / Groq 3 LPX), Cerebras (CS-3 / WSE-3), SambaNova (SN40L / SN50), and Tenstorrent (Wormhole / Blackhole Galaxy) against batched H100/B200 baselines, backing the Tier-5 non-GPU proxy bands.
- [`reports/Accuracy deep research.md`](./reports/Accuracy%20deep%20research.md): notes on provider infrastructure, post-H100 GPU fleets, long-context prefill/KV scaling, and marginal grid APIs.
- [`reports/OpenRouter provider data centre locations.md`](./reports/OpenRouter%20provider%20data%20centre%20locations.md): source notes for the 73 provider location mappings.
- [`LICENSE`](./LICENSE) & [`DATA_LICENSES.md`](./DATA_LICENSES.md): MIT code license and third-party dataset/AGPL boundary provenance.

`tests/test_calibration.py` warns if any reference JSON file is more than 180 days old. If you run an OpenRouter endpoint and want to correct its hardware, regions, PUE, or power source, open a [Provider Data Correction](https://github.com/fiacrerougieux/grams-per-token/issues/new?template=provider-data-correction.yml) issue.

## Limitations

- **Provider locations:** OpenRouter names the provider, not the facility. Unpinned providers (OpenAI, Anthropic, Google AI Studio, untagged Mistral/Fireworks, brokers, and decentralised pools) produce wide ranges. Macro pools (`@US`, `@EU`, `@GLOBAL`) and `Azure` EU weight the central midpoint by open operating-capacity / metered-electricity priors (`group_weights` / `zone_weights`) while keeping `[min, max]` over all candidate zones.
- **Non-GPU accelerators:** Groq, Cerebras, SambaNova, and Tenstorrent lack audited MLPerf Power or InferenceX batched `J/tok` curves and use vendor-specific evidenced H100 proxy bands (`0.8-10x` Groq, `0.9-8x` Cerebras, `0.6-5x` SambaNova, `1.2-3.8x` Tenstorrent; see [`reports/Non-GPU accelerators.md`](./reports/Non-GPU%20accelerators.md)).
- **Unobserved serving batch and large-EP production fleets:** Production per-replica batch sizes and live expert-routing skew are not disclosed by API providers. Default estimates model single-node serving (`B = 16-256` / InferenceX `p50`), which sits ~3-7x above disaggregated large-EP frontier fleets such as DeepSeek's Day-6 EP144 disclosure (`~1.0-1.7 Wh` for 2k/4k R1). Pass `serving_regime="large_ep"` (CLI `--regime large_ep`) to evaluate a `B = 4096` (`1024-16384`) disaggregated fleet regime.
- **Unseen MoE out-of-sample accuracy:** Joint calibration (`KAPPA_MOE_GPU = 3.5`, band `0.70-1.45x`) and removing the unmeasured FP4-on-Hopper cliff maintain `10/10` (`100%`) band coverage on 5 unseen ML.ENERGY MoEs with InferenceX `p50` LOMO `log-SD = 0.310` (see [`reports/Model validation.md`](./reports/Model%20validation.md)), though metered provider telemetry remains the only way to narrow production MoE bands further.
- **Grid accounting scope and lag:** ENTSO-E, EIA and Open Electricity report production-based local generation (EIA lags by ~15-18 hours; Open Electricity ignores interstate flows, which matters for SA and TAS), while Electricity Maps and UK NESO are consumption-based (including imports). Annual fallbacks in `data/annual_intensity.json` are harmonised to a single lifecycle basis (converting direct-only eGRID, NIR, and NGA values with documented fuel-mix uplifts), and `grid.py` passes `emissionFactorType` to Electricity Maps and converts UK NESO operational values when `basis="lifecycle"`.

## Standards alignment

No standard yet defines how to calculate grams CO2e per token of LLM inference, so nothing plays the role IEC TS 63019 plays for PV. These standards each cover one part of the calculation, and this section states how far the estimate follows each one. Background: [`reports/AI inference carbon standards.md`](./reports/AI%20inference%20carbon%20standards.md).

**Software Carbon Intensity (ISO/IEC 21031:2024; GSF SCI for AI, Consumer boundary).** The physical estimate is *SCI-aligned*. It is **not a conformant SCI score**, for two reasons. SCI is a consequential method and requires the location-based *marginal* emission rate (ISO/IEC 21031, 6.2.3); this estimate uses the grid *average*, as ISO 14064 location-based accounting does (ISO/TS 14064-4, 6.5.2.1.3). And SCI's boundary must include everything that contributes significantly, its list naming training, storage, networking and end-user devices (clause 7); this estimate excludes those. Modelled energy is not itself a gap: SCI allows modelled data where real-world data is unavailable (Introduction; 9.3). The result is attributional: a share of average grid emissions, not the effect of one extra request.

| SCI term | In this project |
|---|---|
| **E** energy | GPU energy (`estimate_it_energy()`, `energy()`) × whole-server overhead: a host base of 150 W per GPU plus 1.35 × GPU power (`SERVER_BASE_W_PER_GPU_BAND`, `SERVER_GPU_SLOPE_BAND`), which on measured GPU energy is a ratio of 1.60 for an H100 at batched load (band 1.35–1.86, `it_to_gpu_band()`; 1.52 for B200; Google TPUs keep their measured 1.43) × idle and reserved capacity `IDLE_OVERHEAD_MID` (1.11; SCI counts provisioned, not only busy, hardware) × facility PUE (`provider_pue_band()`) |
| **I** intensity | Location-based, average, lifecycle grid intensity (`grid.intensity()`), blended with reported on-site gas (`blend_zone_intensity()`) |
| **M** embodied | NVIDIA ISO 14067 GPU footprints (`GPU_EMBODIED_KG`) plus host chassis (`SERVER_EMBODIED_KG`), times 1.25–1.40 for racks, networking and building (`INFRA_EMBODIED_UPLIFT_BAND`), amortised over 4–6 years by generation time (`embodied_g`) |
| **R** functional unit | Per request, per output token (`g_per_out_token_*`), per million input and output tokens (`g_per_mtok`), and per task. Per-token and per-MTok figures are the per-request result divided by token counts, which is the unit conversion SCI asks to be disclosed (6.4) |

As SCI requires, PPAs, renewable certificates and offsets never enter the estimate; they appear only in the separate provider-contracts view.

**ITU-T L.1801 (02/2026), identical to ETSI ES 204 135.** The estimate claims *partial compliance*. Compliance statement:

- *Functional unit:* one request (prompt tokens, cached prompt tokens, generated tokens including reasoning), also reported per output token and per task.
- *System boundary:* use stage (inference electricity, host, idle capacity, facility overhead) plus cradle-to-gate manufacturing of GPUs, servers, racks, networking and the building.
- *Allocation:* each request's grams are split across prompt, cached prompt, visible output and reasoning tokens in proportion to modelled energy (`token_split_g`): prefill to prompt tokens, cache reads to cached tokens, decode to generated tokens, divided between output and reasoning by token count. The same split gives grams per million input and output tokens (`g_per_mtok`), the unit company AI-use reports use. On the ML.ENERGY dense tier some prompt work is folded into decode, so there the split leans toward output.
- *Data:* secondary and modelled data (ML.ENERGY, InferenceX and MLPerf measurements; provider-published PUE; public grid data), listed in [Data and reports](#data-and-reports). No operator-measured kWh.
- *Emission factors:* location-based average lifecycle factors (attributional). Each footprint records the basis, source and year of the factors it used (`grid_factor`); full lists are in [Grid backends](#grid-backends-tried-in-order) and `data/annual_intensity.json`.
- *Data quality:* each input is scored from 1 (measured for this case) to 5 (rough default) in `data_quality`: energy (by tier), grid (live or annual, location known or not), PUE, hardware, model size and embodied. The scores are judgements, loosely after the ecoinvent pedigree matrix, and do not change the range.
- *Uncertainty and sensitivity:* low/mid/high bands combine independent factor ranges in log space. Across three in-sample groups, energy ranges contained 78–97% of measurements (`RANGE_COVERAGE`). This describes the calibration data. The dense compute term uses a fixed coefficient across precisions, which can overstate energy on highly optimized systems. See [`reports/Model validation.md`](./reports/Model%20validation.md) §5 (coverage) and §6 (component shares and sensitivity).
- *Justified exceptions:*
  - Energy is modelled, not measured, because providers do not publish per-request energy.
  - Factors are location-based rather than market-based. A user holds no certificates for their own load, and under the GHG Protocol a provider's certificates count only for the provider.
  - Training is reported separately and never added to the score, as SCI for AI (Consumer boundary) and ITU-T L.1801 require. `Footprint.training` (CLI `--training`, calculator "Model training") gives T / N × request tokens. T is the maker's final-run, location-based training tCO2e, disclosed (Meta) or derived from published GPU-hours (OpenAI gpt-oss, DeepSeek V3/R1). The mid bound multiplies it by 3 and the high by 7 for experiments and failed runs, and adds training hardware at 0.013 kg per GPU-hour. N is an assumed lifetime of 10^14–10^15 tokens (10^13–10^15 for niche models), because no lab publishes it. The line is the same for every host of a model. Closed models and open models without a published figure get none. For gpt-oss-120b it is about 4 mg per 1,000 tokens (band 0.7–73 mg), against about 46 mg for inference. See [`reports/Amortised model training per token.md`](./reports/Amortised%20model%20training%20per%20token.md).
  - Not included: end-of-life, network transmission, end-user devices, cooling water, and grid transmission and distribution losses (`grid_factor["td_losses"] == "excluded"`).

**Data-centre and electricity accounting.**
- PUE uses ISO/IEC 30134-2's definition, total facility energy over IT energy for a continuous 12 months (5.1, 6.1.3). Provider figures are used as published; most do not state the measurement category or period that 30134-2 requires in a report (8.1.1). Where a provider publishes nothing, the class-default band (`pue_source` `class:…` or `default_band`) is an estimated PUE, not a 30134-2 PUE.
- IT energy here is modelled at the server, which is the PUE category 3 measurement point (30134-2 Table 1). Providers' published PUEs are usually category 1 or 2, measured at the UPS or distribution output, so multiplying the two leaves out the distribution losses between those points and the servers: a small undercount, typically a few percent, not corrected.
- PUE × grid intensity is comparable to a category 2 CUE (CO2e; ISO/IEC 30134-8, 6.2.2.3), but it is not a CUE: CUE is an annual, metered facility figure (6.2.1), while this is modelled per request.
- The headline is location-based in the sense of the GHG Protocol Scope 2 Guidance (2015). The contracts view shows the provider's market-based claim beside it, never subtracted.
- Lifecycle factors include upstream fuel emissions. In GHG Protocol terms these belong in Scope 3 Category 3 rather than Scope 2. `grid.py` also supports `basis="direct"`.
- For a company buying inference, the whole figure is an indirect emission from a service it uses: Scope 3 Category 1 under the GHG Protocol, Category 4 under ISO 14064-1 (ISO/TS 14064-4, 5.2.3.4; subcategory 4.5, other services). For the provider's own inventory, ISO/TS 14064-4 keeps upstream fuel and grid-loss emissions out of Category 2 and reports them separately in subcategory 4.1 (5.2.3.2.2).
- Clause references are to ISO/IEC 21031:2024, ISO/IEC 30134-2:2026, ISO/IEC 30134-8:2022, ISO/TS 14064-4:2025 and ISO/IEC TR 20226:2025, checked against the full texts on 9 Dec 2026. TR 20226 is informative; it treats physical energy supply as the most accurate basis for AI emissions (6.2.3) and asks that estimates say where they are estimates (6.6.3), both of which this method does.

**Claims not made:** a conformant SCI score, a CUE or a 30134-2 PUE, full L.1801 compliance, ISO 14067 conformance, or any certification. The disclaimer above still applies.

## References

- Dense & MoE empirical sweeps: Chung, J.-W. et al. (2025), *The ML.ENERGY Benchmark*, NeurIPS 2025 D&B (`arXiv:2505.06371`, Apache-2.0) and `arXiv:2601.22076`.
- Frontier MoE & TDP sweeps: SemiAnalysis InferenceX (`inferencex.semianalysis.com`, Apache-2.0).
- Audited node wall power: MLCommons MLPerf Inference Power v5.0 & v5.1 (Apache-2.0).
- Tier-5 fallback decode curve: Rincé, S. & Banse, A. (2025), *EcoLogits: Evaluating the Environmental Impacts of Generative AI*, JOSS 10(111), 7471.
- Long-context & routing scaling. The prefill crossover comes from the Mistral-Small fit in Krupp et al. The expert-coverage curve is a repository fit to Lee et al.'s Qwen3-30B-A3B ShareGPT data. [Krupp et al.](https://arxiv.org/abs/2610.39621) · [Lee et al.](https://arxiv.org/abs/2510.08055) · [TokenPowerBench](https://arxiv.org/abs/2512.03024) · [Token-Energy Law](https://arxiv.org/abs/2610.28576)
- Zone codes and fuel emission factors: `electricitymaps-contrib`.
