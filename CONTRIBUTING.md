# Contributing

Thanks for helping. This project publishes estimates that other people quote, so a change is judged first by whether its evidence holds up and second by its code.

## Your first change

You need Python 3.11 or later and git. The estimator has no dependencies. The checks need three tools:

```bash
git clone https://github.com/fiacrerougieux/gramly.git && cd gramly
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install coverage==7.13.4 ruff==0.15.2 mypy==1.15.0
git config core.hooksPath .githooks
python3 scripts/no_network.py     # the tests, about half a minute
```

Make your change on a branch and add a line to `CHANGELOG.md` under Unreleased. Then run:

```bash
python3 scripts/regenerate.py     # rebuilds generated pages and reports that your change affects
python3 scripts/no_network.py
ruff check .
```

Open a pull request. Good first changes are a source for an [open data gap](https://github.com/fiacrerougieux/gramly/labels/data-gap) or a correction to a disclosure grade ([how to](#updating-a-disclosure-review)). The [repository map](#repository-map) at the end says how each file changes.

Have a question? [Ask it here](https://github.com/fiacrerougieux/gramly/issues/new?template=question.yml), or email [gramly.research@gmail.com](mailto:gramly.research@gmail.com).

## Before you start

For research changes follow the [study lifecycle](research/METHODOLOGY.md) and [reproduction checks](research/experiments/README.md).

For estimator changes, run the [comparative review](studies/validation/README.md#review-a-candidate-for-reporting-or-routing). Report unsupported pairs and abstentions alongside error and regret.

- **A data correction** (a provider's regions, PUE, hardware, a scorecard grade, training figures): open the [Provider data correction](./.github/ISSUE_TEMPLATE/provider-data-correction.yml) issue with a primary source. Press coverage alone is not enough to change a figure.
- **A bug** (a crash, a wrong number, a mismatch between the web page and Python): open a [Bug report](./.github/ISSUE_TEMPLATE/bug-report.yml) issue with the command or input that shows it.
- **A method change** (a new energy model, band or factor): open an issue first. Say which outputs move, by how much, and what measurement supports it.

Never attach your own usage logs, exports or reports to an issue. A few lines from `fixtures/usage/` with the numbers changed are enough to show a parser problem.

## Making a change

1. Enable the commit hook once per clone: `git config core.hooksPath .githooks`. Commit subjects follow [Conventional Commits](https://www.conventionalcommits.org/) with the area as the scope (see the README's Development section); `python3 scripts/release.py --lint` checks a branch.
2. Run `python3 scripts/no_network.py -- python3 -m coverage run -m unittest discover -v` followed by `python3 -m coverage report --fail-under=100`. The wrapper blocks non-loopback Python connections, isolates the cache and runs explicit commands in your current directory. A test that needs a non-loopback connection is a bug in the test.
3. Lint with `ruff check .`, type-check the packaged library with `python3 scripts/typecheck.py`, check `python3 scripts/sync_web_constants.py --check` and `python3 scripts/no_network.py -- python3 scripts/validate_model.py --check`, and ensure `README.md`, `docs/index.html`, `docs/calculator.html` and `docs/estimator.js` contain no em-dashes (`\u2014`). Then run `python3 scripts/regenerate.py` and commit what it rebuilds.
4. Run `python3 scripts/no_network.py -- python3 scripts/validate_model.py --json` to inspect the `grouped_cv` training fits. Keep publisher groups aligned across ML.ENERGY and InferenceX in both outer and inner folds. Keep Model validation GPU scores independent of host and facility conversions. Use the Wall measurements snapshot for server AC comparisons and refresh the GPU coverage summary in `token_carbon.py` when the measured groups change.
5. Changes to rack profiles affect GPU-only benchmark conversions and browser constants. After a method or data change, `regenerate.py` moves digests, input hashes and report figures. Commit them in the same pull request and say why they moved.
6. If you changed `app/`, run `(cd app && bunx tsc --noEmit && python3 ../scripts/no_network.py -- bun test)` and `python3 scripts/build_npm.py` locally. The tests start an authenticated Python estimator on a temporary loopback port.
7. If you changed the site, `python3 scripts/check_site_browser.py` tests it in a browser. CI runs it with an accessibility scan. The script says what it needs.
8. Add a line to `CHANGELOG.md` under Unreleased.

Don't add a dependency to the estimator, report or router: they run on the Python standard library. Scripts that need a package pin it and say so.

### Updating a disclosure review

When adding a host, record its own `checked` date in `data/host_facts.json`. The metadata date applies to older entries without a date. Keep direct deployment controls separate from routing labels. Check regional gaps against `data/annual_intensity.json` and test the calculator, dashboard and router with and without the restriction. The [December review](reports/OpenRouter%20provider%20data%20centre%20locations.md#december-30-review) gives a worked example.

Edit `data/disclosure.json`. For a positive request energy grade, set `evidence_kind` using `ENERGY_KINDS` in `scripts/scorecard.py`. For an API energy field, add `api_evidence` with the documentation URL (`source`), response `field` and unit, `boundary`, `method`, `fallback` and ISO date `checked`. State when the fallback is unknown. Grade 3 requires this record and an allocated reading. A response field alone never raises a modelled estimate above 1. Identify the reported quantity, denominator, measurement boundary and fallback in the note. Keep token rates and CO2e separate from request electricity. A human reviewer should resolve ambiguous cases before changing a grade. Check the generated [sensitivity report](reports/Scientific%20checks.md) after changing an assumption. For validation, freeze the predictor and test set before examining residuals, hold out operators and time periods, publish the independent group count, and compare against simple baselines at the same meter boundary.

Record the last successful check in `checked`. A positive grade needs a source URL and quotation. Use `source_label` for a short description of the source. For a zero, explain the gap in `note`. A company's `reviews` list can link several zero grades in `criteria` to the same labelled `sources` map.

If a page is unavailable, keep the previous grade and check date. Record the attempted date in `recheck_failed` on each affected grade and the unavailable URL in the review’s `unreadable` field. Remove those flags after a successful check. Move a criterion out of its zero-grade review if it earns points.

Before you ask for a review, check that each new quote is on its page. A person then reads the sources and records a decision:

```bash
python3 scripts/source_review.py check --base origin/main
python3 scripts/source_review.py serve --base origin/main --reviewer YOUR_NAME
python3 scripts/source_review.py list --base origin/main
```

`serve` opens a page on your computer with each grade, its quote and a link to the passage. Decisions go in `data/source_reviews.json` with your name, so commit that file. A decision goes out of date when the grade, quote or link changes. Paste the output of `list` into the pull request description. AI tools can run `check` and `list` but must never record a decision.

Run these commands from the repository root in order.

```bash
python3 scripts/regenerate.py
```

It rebuilds only what is stale, in the right order. Add `--check` to list stale files without changing them.

The index checks the scorecard before writing. Its schema records the weights and distinguishes a provider’s explicit weights from a midpoint weighted using a regional pool. To preserve a new review in the history, run the index builder with `--record-snapshot --commit <review-commit> --note "<what changed>"` after the review commit exists. A normal build shows changes since the latest recorded review without appending a snapshot.

A generator that still fails after the rebuild names text to edit by hand, such as a headline figure quoted in a page. Changes to `token_carbon.py` also refresh source hashes in several reports. Review numerical changes separately from changed hashes.

## AI-assisted contributions

This repository itself is developed with AI agents assisting on research, planning, coding and audits. AI-assisted contributions are welcome under three rules:

1. **Human comprehension and accountability.** You remain legally and technically responsible for every line of code, every test and every cited primary source you submit under the MIT License. You must understand the change and be able to defend edge cases and source figures in review; do not open pull requests containing unreviewed agent output or unverified citations.
2. **Explicit disclosure.** Note substantive AI assistance (code generation, refactoring, literature synthesis or audit drafting) in the pull request template and add an `Assisted-by: <tool/model>` trailer to the commit message (not `Co-Authored-By:`, which implies copyright authorship for a tool). Routine autocomplete or typo fixes do not need disclosure.
3. **Follow the harness.** Point coding agents at [`AGENTS.md`](./AGENTS.md) so they run the offline test suite, constant sync, linter and verification checks before you open a pull request.

## Data and licences

For the [independent transfer audit](reports/Independent%20transfer.md), keep the pinned Alpha Romer Coma archive outside version control. Run the four study modules listed in the report. The inventory reads existing inputs and prints JSON.


| Study input | Source and reproduction |
| --- | --- |
| `studies/technical/2026-12-30.json` | [Technical evidence](reports/Technical%20evidence.md). Original summaries of dated public sources and the Gramly host index. Run `python3 -m studies.technical.ledger --index data/disclosure_index.json` with the matching index. |
| `research_notes/Evidence depth/observations.txt` | Derived ML.ENERGY and TechFuelHQ observations. Follow [Evidence depth](reports/Evidence%20depth.md) to fetch pinned measurements outside the package and compare hashes. |

For Qwen3 Coder, keep parameter counts, expert routing, KV bytes and precision together in `token_carbon.py`. The [source configurations](./DATA_LICENSES.md) supply the dimensions. The synthetic cases in `data/calculator_parity_cases.json` exercise the two browser presets.

Every vendored dataset is listed in [`DATA_LICENSES.md`](./DATA_LICENSES.md) with its source, licence and refresh command. A new dataset needs a row there before it is merged, and a licence that allows redistribution. Cite figures from reports by URL and copy only the short derived fields, not report text or tables.

### Reproduce the H100 scheduler study

Use the [pinned StepSplit data](https://github.com/rocky-lq/LLM-Energy-Attribution/tree/70cf9043bd57daef76b59c47148a5e8fd584e09b/stepsplit/data) outside the checkout. Keep the original paths for `calibration/h100_qwen2.5-7b.jsonl` and `groups/h100_qwen2.5-7b/continuous/*.json`. The reduced repository snapshot omits step logs.

```sh
python3 scripts/no_network.py -- python3 scripts/validate_scheduler.py /path/to/stepsplit/data
```

Add `--json` for coefficients, per-group predictions, error factors and signed bias. The script checks SHA-256 before reading each input. It follows the [study's busy-time rule](https://github.com/rocky-lq/LLM-Energy-Attribution/blob/70cf9043bd57daef76b59c47148a5e8fd584e09b/stepsplit/src/stepsplit/core/busy.py), retaining idle draw during active steps and removing it during gaps and host stalls.

The fit uses static batches of 1, 2, 4 and 8 sequences. A first-token run estimates prompt cost. Subtracting it from longer runs isolates the cost per decode step and per additional token. All controls share these coefficients. Fixed concurrency divides decode tokens by 1, 2 or 8 to approximate step count. The pooled control estimates concurrency from the other three trace families. The scheduler uses the observed number of steps with at least one decoder. Each of the 16 continuous groups gets equal weight in the exponential of mean absolute log error. A factor of 1 is exact. This retrospective check covers one GPU and model, with no server or cooling measurements.

## Review

See [Governance](GOVERNANCE.md) for review, disputes and maintainer nominations. The `ai-assistance` check reads one line in the PR description, for example `AI assistance: Codex drafted tests` or `AI assistance: none`. Editing the description, such as ticking a box, reruns only that check. Dependabot PRs are exempt from this field. Reviewers check accuracy and commit trailers.

## Releases

The maintainer cuts releases with `python3 scripts/release.py --write`. It computes the version from the commits since the last tag, updates the version everywhere, rebuilds the generated files, runs the tests, commits, runs `scripts/release_check.py` on that commit, and only then tags. It stops at the first failure. For a release pull request, add `--no-tag` and tag the merge commit afterwards. `release_check.py` clones the commit into a temporary folder and, with the network blocked, runs the web estimator, an offline usage report on the fixtures and the published audit's replay, and checks that each says which data it used and what its evidence basis is. Build release sdists (`python3 -m build`) from a clean checkout because hatchling reads the working tree and will pack untracked non-ignored drafts (for example under `reports/`).

### If a release is bad

Published versions cannot be replaced. Fix the problem in a new patch release, and steer people away from the bad one:

1. **PyPI:** in the project's release settings, [yank](https://docs.pypi.org/project-management/yanking/) the version with a reason. New installs then skip it, and exact pins still work.
2. **npm:** `npm deprecate @gramly/cli@X.Y.Z "Use X.Y.Z+1: <reason>"`. Unpublishing is [limited](https://docs.npmjs.com/policies/unpublish) and breaks people who pinned it. If the bad version is `latest`, run `npm dist-tag add @gramly/cli@<last good> latest` until the fix is out.
3. **Site:** the site is `docs/` on `main`, so revert the commit in a pull request. The [live-site check](.github/workflows/live-site.yml) compares the public pages with `main` every day.
4. **Leaked secret:** revoke it first. Then follow [SECURITY.md](SECURITY.md).

Add a changelog line naming the bad version and what it got wrong. If grades or estimates were wrong, say which.

Contributions are released under the [MIT License](./LICENSE); vendored data keeps its own terms. Participation in this repository is governed by the [Code of Conduct](./CODE_OF_CONDUCT.md).

## Repository map

| Where | What it is | How it changes |
| :--- | :--- | :--- |
| `data/usage_sources.json`, `usage_sources.py`, `app/src/importers/usage.ts` | Local source discovery, counter semantics and metadata adapters | Update shared synthetic `fixtures/usage/sources.json`, run both test suites and optionally `python3 scripts/check_usage_browser.py` with Playwright and Chrome. |
| [Validation studies](studies/validation/README.md) | Copilot replay, paired uncertainty audit, transfer tests and direct meter comparisons | Run the documented modules offline. Keep private trials outside Git. |
| [Copilot workloads](studies/copilot/README.md), `studies/copilot/results/`, `docs/copilot.html` | Reproducible aggregate workload study | Verify the seven pinned archives outside Git, compare regenerated aggregates, then run `python3 -m studies.copilot.view`. Never edit the generated viewer by hand. |
| [Kestrel transfer](studies/kestrel/README.md) | External inference logs and GPU measurements | Reproduce in an external directory with the pinned downloads and optional study dependencies. |
| [Phase 4](studies/server_meter/README.md#phase-4-collection) | Replay and retrospective holdouts | Run `python3 scripts/no_network.py -- python3 -m unittest tests.test_server_collect`. Store all instrument logs outside Git. |
| [Controlled server pilot](studies/server_meter/README.md#phase-3-controlled-pilot) | Synthetic design and temporary test exports | Run `python3 scripts/no_network.py -- python3 -m unittest tests.test_server_pilot`. Keep real exports private. |
| [Facility checks](studies/facilities/README.md) and [server meter example](studies/server_meter/README.md) | Dated source checks and a synthetic two-feed example | Keep external inputs outside Git. Run the linked procedures and update the study date and hashes if refreshing. |
| `token_carbon.py`, `grid.py`, `provenance.py` | The estimator, grid backends and provenance records | By hand, with tests |
| `disclosure.py` | Criterion weights, point totals, tier cutoffs and company aliases used by the rankings, history, labels and procurement reports | Edit the shared rule and test both roles, the maker cap and earlier reviews. |
| `report.py`, `usage_import.py`, `advisor.py`, `router.py`, `statusline.py`, `otel.py`, `mcp_server.py`, `label.py`, `bench.py` | The usage report (with `--procurement` Scope 3/ISO 14064-1 screening export), log parsers, reduction advisor, router, Claude Code status line, OpenTelemetry GenAI span enricher, read-only MCP server and Endpoint Carbon Label / RFP generator | By hand, with tests |
| `scripts/refresh_model_usage.py` | The 30-day OpenRouter usage that weights each maker's models, and the list of models to grade | The weekly workflow runs it with `--update`. To grade a new model, add it to `other_models` in `data/disclosure.json` with its `openrouter` name, then run the script again and `python3 scripts/regenerate.py`. Never edit `usage` by hand. |
| `scripts/site_assets.py` | After shared style changes, run `python3 scripts/site_assets.py` and rebuild the comparison, disclosure index, gallery, calibration and Copilot pages. The URLs include a digest of each asset so cached copies stay valid until the content changes. |
| `docs/logos/` | Local company marks. Map each ranked company in `COMPANY_LOGOS` in `scripts/build_disclosure_index.py`, record the source in `DATA_LICENSES.md` and rebuild the index. |
| `docs/evidence.html`, study CSVs and JSON in `docs/reporting/`, `research_notes/Disclosure value/` | The [decision table](docs/reporting/decisions.csv), role coverage, metered server factors and SHA-256 inventory. Edit `scripts/evidence.html.in`, `docs/evidence.css`, `docs/evidence.js` or the study sources. | Run `python3 scripts/no_network.py -- python3 scripts/build_reporting.py --write` after updating the disclosure index, router manifest and meter studies. Keep the role reference fixed. A factor change needs a new edition and a note identifying affected rows, old and new values and why they changed. Keep earlier editions citable. |
| [Activity, receipt and statement specifications](REPORTING.md) | Edit `docs/reporting/*.schema.json` and the synthetic examples in `fixtures/usage/reporting/` together. Run `python3 scripts/no_network.py -- python3 -m unittest tests.test_receipts tests.test_review`. | Keep actual supplier data private. |
| `data/review_template.html` | Offline copy of the worksheet. The site and package share one calculation. Broader statements supply references only. Keep the saved review and supplier statement formats separate. | Edit `docs/reporting.html`, `docs/reconciliation.js`, `docs/review.js` or `docs/review.css`, then run `python3 scripts/regenerate.py`. Run the browser checks before release. |
| `data/supplier_coverage.json` | Public supplier and service notes. Use exact names and explicit aliases. See the [synthetic test record](tests/fixtures/synthetic_supplier_coverage.json). | Check each source and record the locator and access date. Run `python3 scripts/no_network.py -- python3 scripts/build_review.py --write` to validate and embed the catalogue in both worksheets. Run `python3 scripts/no_network.py -- python3 -m unittest tests.test_supplier_coverage tests.test_review`. |
| `docs/index.html`, `docs/calculator.html`, `docs/research.html`, `docs/tools.html`, `docs/llms.txt`, `docs/lab/` | Disclosure rankings, research, calculator and [usage guide](USAGE.md). The lab holds the power map, comparator, gallery and calibration page. Keep root redirects for saved links. | Edit the calculator, map and comparator by hand. Run `scripts/sync_web_constants.py` for shared constants and power data, `scripts/build_energy_gallery.py` and `scripts/calibration_leaderboard.py` for lab outputs and the research chart data. Keep role coverage independent of points. Only a 3/3 energy grade counts towards the API milestone. Edit `scripts/rankings.html.in` and rerun `scripts/build_disclosure_index.py` for the homepage and data explorer. |
| `docs/losses.html`, `docs/waiting.html`, `docs/inside.html`, `docs/bits.html`, `docs/speed.html`, `docs/questions.html` | Illustrated notes for readers. Every number comes from the disclosure index, the host labels, the power model, the estimator, a metered server or a cited paper. | Edit the words in `scripts/losses.html.in`, `scripts/waiting.html.in`, `scripts/inside.html.in`, `scripts/bits.html.in`, `scripts/speed.html.in` and `scripts/questions.html.in`, the figures in `scripts/build_notes.py`, `scripts/waiting.py`, `scripts/bits.py`, `scripts/speed.py`, `scripts/inside_model.py` and `docs/inside.js`, and the styles in `docs/notes.css`. Then run `python3 scripts/regenerate.py`. |
| `data/bibliography.json`, `docs/bibliography.html`, `docs/bibliography.bib` | Every paper we cite, by theme, with a note on the ones we use, and papers we haven't used yet | Edit `data/bibliography.json`, then run `python3 scripts/build_notes.py`. A test fails when a cited arXiv paper is missing. Write `says` and `gist` from the paper, not from our reports. Mark a paper we haven't used yet with `found` and the date. |
| `docs/estimator.js` | The browser estimator shared by the calculator and label pages | Edit outside the `GENERATED CONSTANTS` markers. Run `python3 scripts/sync_web_constants.py` after every change to regenerate the constants from Python and JSON and update both script URLs. CI runs it with `--check`. |
| `app/` | Gramly local dashboard (`app/src/`, `app/public/`, `app/cli.mjs`, `app/sidecar/emissions_server.py`) | By hand, except the generated profiles below. Run `cd app && bunx tsc --noEmit && python3 ../scripts/no_network.py -- bun test` and stage with `python3 scripts/build_npm.py` from the repository root. |
| `app/src/estimator_profiles.ts` | Published models outside the calculator menu, price aliases, provider defaults and dated annual grid assumptions | Run `python3 scripts/sync_web_constants.py` after estimator code or input changes. The generated revision tells the importer when to recalculate unchanged files. Bun tests compare the fallback with the Python sidecar. |
| Closed-model size scenarios | `data/closed_model_sizes.json` | Test family matching in `tests/test_sdk_adapters.py` and size sweeps in `tests/test_report.py`. Use `size_scenario=True` for each conditional run and combine once with `report.combine_size_runs`. |
| `research_notes/Query pairing/windows.json` | Two MLPerf GPT-J Server summaries and AC integrals | Follow [Query pairing](reports/Query%20pairing.md) to verify the six pinned logs offline. |
| `data/provider_catalogue.json` | Service identities, registry slugs, output types and specialist model exclusions | Compare directory and registry by slug. Check the model output list and product links before editing. Keep historical keys, check alias uniqueness and separate location evidence from rankings. Run `python3 scripts/regenerate.py`. The monthly disclosure watch flags registry changes and missing mappings. |
| `data/` (curated & templates) | `provider_zones.json`, `provider_hardware.json`, `opt_in_hardware.json`, `disclosure.json`, `host_facts.json` (how each host runs, with rules in `_meta`; rerun `scripts/host_facts.py` for `host_facts.csv`), `source_reviews.json` (written by `scripts/source_review.py serve`), `closed_model_sizes.json`, `boundary_gaps.json`, `metered_exports.json`, `mlperf_power_runs.json`, `small_machine_power.json`, `server_sensor_power.json`, `engine_sensor_power.json`, `server_power_checks.json`, `cooling_power.json`, `tsinghua_gpu_energy.json`, `iggybench_gb300.json`, `sweetspot_h100.json`, `frozen_predictions.json` (never regenerate), `training.json`, `annual_intensity.json`, `dc_power_hierarchy.json`, `calculator_parity_cases.json`, `disclosure_index.schema.json`, `report_template.html` (plus `zone_codes.json` at the repo root) | By hand, each data entry citing its source (`metered_exports.json` validated with `scripts/ingest_meter_export.py --validate`; `mlperf_power_runs.json` recomputed from raw logs with `scripts/validate_mlperf_power.py --logs DIR --download --check`; `boundary_gaps.json` synced to `docs/index.html` via `scripts/sync_web_constants.py`) |
| `fixtures/comparison/v1.json`, `data/estimator_comparison.json`, `data/estimator_comparison.csv`, `docs/compare.html` | Measured wall errors, synthetic requests, paired estimator results and comparison explorer | Edit the fixture or template under `studies/comparison/` and follow the [native rebuild instructions](studies/comparison/README.md). |
| [Allocation study](reports/Allocation.md) | Existing ORFEO hours and synthetic tasks | Run `python3 -m studies.allocation.replay` and `python3 -m unittest tests.test_allocation`. Keep observed and synthetic results separate. |
| `data/` (generated) | `wattgpu_load.json` (`scripts/validate_traffic.py --import CSV`), `desktop_load_power.json` and `mlperf_startup_power.json` (`scripts/validate_server_power.py --import-desktop` and `--import-startup`), `served_precision.json` (`scripts/refresh_served_precision.py`), `model_speeds.json` (`scripts/update_model_speeds.py YYYY-MM-DD`), `hourly_grid.json` (`scripts/hourly_grid.py --import DIR`), `request_patterns.json` (`scripts/request_patterns.py --import DIR`), `server_profiles.json` (regenerate with `python3 scripts/validate_candidate.py --write` before syncing browser constants), `inferencex_power.json`, `inferencex_power_check.json`, `mlperf_power.json`, `mlenergy_v3.json`, `orfeo_llm_server.json`, `google_cfe.json`, `list_prices.json`, `stepsplit_h100_qwen2.5-7b.json`, `openrouter_endpoints_snapshot.json`, `data/openrouter_snapshot_2026-12-04/`, `swebench_pareto_sample.json.gz`, `pareto_results.json`, `scorecard.json`, `scorecard.csv`, `disclosure_index.json`, `disclosure_index_companies.csv`, `disclosure_index_providers.csv`, `disclosure_history.json`, `calibration_leaderboard.json`, `energy_gallery.json`, `energy_gallery.csv`, `headline_results.json`, and (once written by `disclosure-watch.yml`) `disclosure_watch.json` | Only by rerunning the script named in the file's `_meta` or in [`DATA_LICENSES.md`](./DATA_LICENSES.md); never edit the numbers by hand |
| `data/mooncake/` | Upstream traces, byte for byte (gzip only) | Download the pinned upstream trace files and gzip the unchanged bytes, then update and verify the SHA-256 pins in `scripts/replay_mooncake.py` |
| `fixtures/usage/` | Synthetic agent logs for the parser and report tests | By hand; never real logs |
| `scripts/` | Refreshers, studies, the release tool and the network guard | By hand |
| `reports/Hybrid validation.md` and `reports/Hybrid validation.json` | Offline throughput regression and wall-energy study. Keep the next eligible independent release out of fitting until predictions are recorded. | Regenerate after changing benchmark or estimator inputs with `python3 scripts/no_network.py -- python3 scripts/validate_hybrid.py --write`. Verify with `--check`. |
| `reports/Load validation.md` and `reports/Load validation.json` | Single-GPU sequence limits and metered server corrections. Refresh the hybrid report first. | Run `python3 scripts/no_network.py -- python3 scripts/validate_load.py --write` and verify with `--check`. |
| `reports/` | Published analyses: CI-verified generated reports (`Router baseline audit.md` + manifest via `scripts/audit_router_baselines.py --offline --write-report`, `Model validation.md` via `scripts/validate_model.py --write-report`, `Wall/Serving/Candidate validation.md` via `scripts/validate_{wall,serving,candidate}.py --write`, `Disclosure changelog.md` via `scripts/build_disclosure_index.py`, and `Calibration leaderboard.md` via `scripts/calibration_leaderboard.py`), scripted studies (`pareto_study.py --write-report`, `disclosure_study.py --write-report`), MLCommons snapshot JSONs (`Wall measurements.json`, `Throughput references.json`), and point-in-time research memos. See [`reports/README.md`](./reports/README.md) | Rerun the generator for generated reports and scripted studies; keep snapshot JSONs listed in `DATA_LICENSES.md`; write memos by hand |
| `reports/Sparse input ablation.md`, `reports/Sparse interval decision.md`, `research_notes/Closed model sizing/phase_j.*` and `phase_k.*` | Phases J and K, recorded inputs and held-out publisher intervals on ML.ENERGY | Run `python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --write` then `--check`. |
| `reports/Hardware transfer.md`, `research_notes/Closed model sizing/phase_i.*`, `a100_controls.json` | Phase I publisher folds and [A100 dense controls](https://systems-power-review.github.io/AI-power-trace-explorer/) | Run `python3 scripts/no_network.py -- python3 scripts/hardware_transfer.py --write` then `--check`. Add `--bundles KV.json TP.json OTHER.json` with all three inference display bundles to rebuild or check the controls. |
| `reports/Continuous sparse routing.md`, `research_notes/Closed model sizing/phase_h.*`, `trace_windows.json` | Phase H continuous routing and [public GPU traces](https://systems-power-review.github.io/AI-power-trace-explorer/) | Use `python3 scripts/trace_windows.py BUNDLE1.json BUNDLE2.json` for the two public inference display bundles. Run `python3 scripts/no_network.py -- python3 scripts/continuous_routing.py --write` then `--check`. |
| `reports/Closed model production decision.md`, `research_notes/Closed model sizing/phase_g.*` | Phase G production gates and sensitivity | Run `python3 scripts/no_network.py -- python3 scripts/closed_promotion.py --check`. Regenerate with `--write`. |
| `reports/Closed model GPU thresholds.md`, `research_notes/Closed model sizing/phase_f.*` | Phase F sparse model replay and sensitivity | Run `python3 scripts/no_network.py -- python3 scripts/closed_sizing.py --check`. Regenerate with `--write`. |
| `reports/Promotion review.md`, `research_notes/Promotion review/` | Phase E comparison and decision record | Replay the four studies below, then run `python3 scripts/no_network.py -- python3 scripts/promotion_review.py --check`. Regenerate with `--write`. |
| `research_notes/Inference site locations/` | Where 27 hosts and 11 model makers say they run, with sources | Research draft. Check a row at its source before using it in `data/`. |
| `research_notes/Closed model sizing/` | Supplementary research draft and source inventory | Independently verify claims before use. This draft is separate from the six-memo review. |
| `reports/Joint routing.md`, `research_notes/Joint routing/` | Offline joint routing simulation and endpoint metrics | Run `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check` or regenerate with `--write`. |
| `reports/Task efficiency.md`, `research_notes/Task efficiency/` | Offline SWE-bench replay and policy metrics | Run `python3 scripts/no_network.py -- python3 scripts/task_study.py --check` or regenerate with `--write`. |
| `reports/Batch scaling.md` | Batch interactions and allocation experiments | Run `python3 scripts/no_network.py -- python3 scripts/batch_study.py --check` or regenerate with `--write`. |
| `research/benchmarks/architecture-v1.json`, `research/benchmarks/architecture-v2.json`, `research/benchmarks/architecture-v3.json`, `reports/Architecture masking.md` | Frozen publisher holdouts and retrospective masking study | Run `python3 scripts/no_network.py -- python3 scripts/architecture_study.py --check`. Use `--write` for the report only. Preserve v1 when changing datasets or splits. |
| `research_notes/<memo>/evidence_inventory.{json,csv}` | Source summaries for the five Gemini drafts dated 2026-12-22 in [the report index](reports/README.md) | Keep record IDs aligned across both formats. Verify claims against the original sources before using them in the estimator. |
| `research_notes/` | Source notes behind each report | Notes, not inputs: no code reads them |
| `METHODOLOGY.md`, `CITATION.cff`, `AGENTS.md`, `app/AGENTS.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md` | Physical model and standards alignment reference, CFF 1.2.0 citation metadata, agent execution contracts, vulnerability reporting policy and community standards | By hand |
| `tests/` | The test suite (`tests/test_*.py`), discovered automatically by `unittest discover` | By hand |

Two folders git ignores are yours: `local/` for your own exports, API responses and decision ledgers, and `grams-per-token-report/` for usage report output. `standards/` holds licensed standards that must not be committed.
