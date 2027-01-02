# AGENTS.md

Instructions for AI coding, research and auditing agents working in this repository (`grams-per-token` / Gramly).
Human contributors should start with [`README.md`](./README.md) and [`CONTRIBUTING.md`](./CONTRIBUTING.md).

## Current aim and strengths

Lead with the provider disclosure rankings. Show what inference hosts and model makers publish about the energy behind a request, and rank the two groups separately. Use the eight criterion icons and charts to help readers trace each score to a dated source and see what remains unknown. A higher disclosure score says nothing about which provider emits less.

Gramly's strength is testing what those disclosures let us conclude. Keep the [meter comparisons](reports/Wall%20validation.md) and [routing decisions](reports/Router%20baseline%20audit.md) visible, especially when estimates miss the measurements or the evidence is too weak to recommend an endpoint. Prioritise filling evidence gaps and testing predictions against new measurements before adding another view of the same estimate.

Maintain 100% statement coverage across the 14 core Python modules in CI. Test failure paths and assert observable outcomes. Coverage tells us which statements ran. Only comparisons with measurements can tell us how accurate the estimates are.

## Verification commands

Run these from the repository root before considering a task done:

```bash
# Full test suite (CI mode: blocks all non-loopback network connections and isolates cache;
# also checks scorecard, Router baseline audit, Wall/Serving/Candidate validation reports,
# docs/licences, workflow hardening and wheel packaging)
# Full test suite with core-module coverage (CI enforces 100% statement coverage on Python 3.12)
python3 scripts/no_network.py -- python3 -m coverage run -m unittest discover -v && python3 -m coverage report --fail-under=100

# Linter (Pyflakes F rules; configured in pyproject.toml)
ruff check .

# Static type check of the packaged grams_per_token library (PEP 561)
python3 scripts/typecheck.py

# Verify browser estimator constants match Python and JSON sources
python3 scripts/sync_web_constants.py --check

# Verify Model validation report matches a fresh offline run
python3 scripts/no_network.py -- python3 scripts/validate_model.py --check

# Verify AI Inference Disclosure Index, Calibration Leaderboard and Energy Gallery
python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py --check
python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py --check
python3 scripts/no_network.py -- python3 scripts/build_energy_gallery.py --check

# Verify headline accuracy figures agree across the README, site, dashboard and reports
python3 scripts/no_network.py -- python3 scripts/headline_results.py --check

# Verify router baseline audit manifest (fails on changed inputs or digest mismatch; reports source hashes)
python3 scripts/no_network.py -- python3 scripts/audit_router_baselines.py --verify

# Verify prose style (CI fails on any em-dash in README.md or docs/)
python3 -c '
from pathlib import Path
for p in (Path("README.md"), Path("docs/index.html"), Path("docs/calculator.html"), Path("docs/estimator.js"), Path("docs/disclosure-index.html"), Path("docs/lab/calibration.html"), Path("docs/lab/label.html"), Path("docs/llms.txt")):
    assert "\u2014" not in p.read_text(encoding="utf-8"), f"Found em-dash in {p}"
'

# Check Conventional Commits since the last release tag
python3 scripts/release.py --lint
```

When changing `app/` (Gramly local dashboard / npm package; also checked in CI):

```bash
cd app && bun test
python3 scripts/build_npm.py   # stages into dist/npm/ and preserves stale trees in dist/previous-npm-*
```

When changing packaging or preparing a release (`pyproject.toml`, console entry points, bundled data):

```bash
python3 -m build               # reads working tree (build release sdist from a clean checkout so untracked drafts are not packed)
python3 scripts/release_check.py  # clones committed HEAD into a temp dir (ignores uncommitted edits)
```

When a change moves model estimates, provider zones, hardware, disclosure, prices or shared styles, rebuild every generated file in the same change, then read the diff:

```bash
python3 scripts/regenerate.py          # rewrites only what is stale, in the right order, with the network blocked
python3 scripts/regenerate.py --quick  # skips three slow studies while you work; run the full command before the PR
python3 scripts/regenerate.py --check  # changes nothing, lists what is stale
```

Add any new generator to `STEPS` in that script. `disclosure_study.py --write-report` has no check, so rerun it by hand when you want to refresh `reports/Minimum provider disclosure.md`.

## Architecture map

- **Core Python (repo root):** `token_carbon.py`, `grid.py`, `provenance.py`, `router.py`, `advisor.py`, `report.py`, `statusline.py`, `usage_import.py`, `usage_sources.py`, `otel.py`, `mcp_server.py`, `label.py`, `disclosure.py`, `bench.py`. Python >=3.11 **standard library only**; never add third-party runtime dependencies here.
- **Browser calculator (`docs/`):** `docs/index.html` (generated rankings), `docs/calculator.html`, `docs/research.html`, `docs/tools.html`, `docs/estimator.js`, `docs/lab/label.html`, `docs/disclosure-index.html`, `docs/lab/calibration.html`, `docs/copilot.html`, and `docs/llms.txt`. Must stay numerically aligned with Python (`tests/test_calculator_parity.py`).
- **Local dashboard (`app/`):** Bun/TypeScript server (`app/src/`), static UI (`app/public/`), CLI wrapper (`app/cli.mjs`), and Python estimator sidecar (`app/sidecar/emissions_server.py`). Read [`app/AGENTS.md`](./app/AGENTS.md) when editing `app/`.
- **Data (`data/`):** Curated JSON files (each entry citing a primary source) and script-generated JSON/CSV files. Full map in [`CONTRIBUTING.md`](./CONTRIBUTING.md); licensing and refresh commands in [`DATA_LICENSES.md`](./DATA_LICENSES.md).
- **Reports and notes (`reports/`, `research_notes/`):** See [`reports/README.md`](./reports/README.md) for which tracked reports are CI-verified/generated versus scripted studies and point-in-time research memos. No production code reads `research_notes/`. Keep evidence needed to reproduce public work here. For exploratory research, follow rule 10.
- **Tests (`tests/`):** Unit, calibration, parity, provenance, validation, packaging, workflow-hardening and doc tests (`python3 -m unittest discover -v`).
- **CI, security and releases (`.github/`):** `ci.yml` (Python 3.11-3.13 + coverage + cross-OS + Bun dashboard + wheel smoke test), `security.yml` (`actionlint`, `zizmor`, CodeQL, dependency review), `scorecard.yml` (OpenSSF Scorecard SARIF + public results), `publish.yml` (OIDC Trusted Publishing to PyPI and npm with Sigstore provenance), `disclosure-watch.yml`, `refresh-volumes.yml`, `dependabot.yml` and `CODEOWNERS`.

## Hard invariants

1. **Never edit generated artifacts by hand.** Run `scripts/regenerate.py`, or the generator script for:
   - `GENERATED CONSTANTS` block in `docs/estimator.js` and pre-rendered `GENERATED` static HTML tables (`SC_*`, `PARETO_TBODY`, `RANK_ROWS`) in `docs/calculator.html` (`scripts/sync_web_constants.py`)
   - `data/scorecard.json`, `data/scorecard.csv` (`scripts/scorecard.py`)
   - `data/disclosure_index.json`, `data/disclosure_index_*.csv`, `reports/Disclosure changelog.md`, `docs/disclosure-index.html`, `docs/index.html` from `scripts/rankings.html.in` (`scripts/build_disclosure_index.py`)
   - `data/host_facts.csv` from the hand-edited `data/host_facts.json` (`scripts/host_facts.py`), and `docs/losses.html`, `docs/waiting.html`, `docs/inside.html`, `docs/bits.html`, `docs/speed.html`, `docs/questions.html`, `docs/bibliography.html` and `docs/bibliography.bib` from the templates in `scripts/` and `data/bibliography.json` (`scripts/build_notes.py`)
   - The menu on every page and `docs/pages.html` (`scripts/site_nav.py`). Add new pages to `GROUPS` in that script. After changing the menu or shared styles also run `python3 -m studies.copilot.view`, which `regenerate.py` does not cover.
   - `data/calibration_leaderboard.json`, `reports/Calibration leaderboard.md`, `docs/lab/calibration.html`, `docs/meter-runs.js` (`scripts/calibration_leaderboard.py`)
   - `data/energy_gallery.json`, `data/energy_gallery.csv`, `docs/lab/gallery.html` (`scripts/build_energy_gallery.py`)
   - `docs/evidence.html`, the CSV files, `evidence.json` and `manifest.json` under `docs/reporting/`, and `research_notes/Disclosure value/` (`scripts/build_reporting.py --write`). Keep its peer reference fixed across refreshes.
   - `data/review_template.html` and the supplier coverage block in `docs/reporting.html` (`scripts/build_review.py --write` after `scripts/site_assets.py --write`). Edit the catalogue in `data/supplier_coverage.json` and the worksheet in `docs/reporting.html`, `docs/review.css`, `docs/review.js` and `docs/reconciliation.js`. Never commit buyer data or completed worksheets.
   - `reports/Router baseline audit.md` and `reports/Router baseline audit.manifest.json` (`scripts/audit_router_baselines.py --offline --write-report`)
   - `reports/Model validation.md` (`scripts/validate_model.py --write-report`)
   - `reports/Wall validation.md` (`scripts/validate_wall.py --write`), `reports/Serving validation.md` (`scripts/validate_serving.py --write`), and `reports/Candidate validation.md` (`scripts/validate_candidate.py --write`)
   - `reports/Performance vs CO2e Pareto.md`, `reports/pareto_swe_bench.svg` and `data/pareto_results.json` (`GPT_OFFLINE=1 python3 scripts/pareto_study.py --write-report`, followed by `scripts/sync_web_constants.py`)
   - `reports/Minimum provider disclosure.md` (`GPT_OFFLINE=1 python3 scripts/disclosure_study.py --write-report`)
   - Generated `data/*.json` files listed in `CONTRIBUTING.md`
2. **Offline test boundary.** Every test must pass under `scripts/no_network.py`, which blocks all non-loopback network connections while allowing `localhost`, `127.0.0.1`, `::1`, `0.0.0.0` (plus `127.*` and `AF_UNIX` on `connect`; see `scripts/netguard/sitecustomize.py`, with `localhost` allowlisting verified in `tests/test_reproducibility_review.py`). A test that opens a non-loopback connection is a bug in the test.
3. **Zero em-dashes (`\u2014`)** in `README.md`, `docs/index.html`, `docs/calculator.html`, and `docs/estimator.js`. Prefer colons, commas or parentheses across all repo docs.
4. **Data provenance and licences.** Never vendor commercial, proprietary or non-redistributable datasets, or copy raw report tables. Every vendored dataset (in `data/` or `reports/`) must have an open licence and a row in `DATA_LICENSES.md` and `CONTRIBUTING.md`. Cite primary URLs, dates and table numbers for curated figures.
5. **Privacy and local state.** Never commit real usage logs, API keys, exports, decision ledgers, licensed standards or local tool/agent state (`local/`, `standards/`, `grams-per-token-report/`, `/.claude/`, `/.codex-attachments/`, `/.pi/`, `app/.pi/`, `app/data/`, `/output/`, `.env*`). Use synthetic fixtures in `fixtures/usage/` for parser tests. Keep the maintainer's internal material out too: draft messages, contact lists, outreach plans and notes to the maintainer. This repository is public, so save those in the private `gramly-private` repository or give them to the maintainer directly. Write notes for a reader who has only this repository: no paths from your own computer. Keep `gramly-private` to plain files, with no GitHub Actions.
6. **Epistemic honesty.** Never invent citations, numbers or benchmark results. Keep mechanically verified outputs clearly distinguished from research notes or assumptions, and update `reports/README.md` if you add a tracked report.
7. **Commits and attribution.** Follow Conventional Commits (`type(scope): summary`, e.g. `fix(router): ...`, `data(provider-zones): ...`, `feat(grid): ...`, `docs(policy): ...`). For substantive AI-assisted commits, use an `Assisted-by: <tool/model>` trailer rather than `Co-Authored-By:`.
8. **Security in `app/`.** Treat `app/` as a localhost-only server that handles local files, imported conversations, API keys and workspace tools. Preserve per-run authentication, Host and Origin checks, server-selected workspace, disabled extension discovery, path and shell restrictions, approval prompts and the separate sidecar credential. Cover changes with regression tests.
9. **Only people review sources.** Never tick "I reviewed", "I checked the sources" or a source in a pull request, and never add to `data/source_reviews.json`. Prepare the review instead: run `python3 scripts/source_review.py check --base origin/main` and paste the output of `list` into the description.
10. **Research deliverables.** Default to `gramly-private` for exploratory reviews, research prompts, proposed experiments and unverified evidence. Save reports in its `reports/` directory and supporting notes and inventories in its `research_notes/<Topic>/` directory. If the private repository is unavailable, give the files to the maintainer directly. Keep published methods, results, generated studies and their supporting evidence in this public repository. When publishing a study, include the material readers need to check it in `reports/` and `research_notes/<Topic>/` and update `reports/README.md`.

## Definition of done

- Relevant unit/regression tests added or updated and passing under `scripts/no_network.py`.
- `ruff check .`, `scripts/typecheck.py`, `sync_web_constants.py --check`, `validate_model.py --check`, `audit_router_baselines.py --verify`, and `scripts/release.py --lint` all pass.
- Zero em-dashes in `README.md` and `docs/`.
- If `app/` changed: `cd app && bun test` passes and `python3 scripts/build_npm.py` succeeds.
- `DATA_LICENSES.md`, `CONTRIBUTING.md`, `reports/README.md` and `CHANGELOG.md` (under `Unreleased`) updated whenever data, reports or user-visible behaviour change.
- Pre-existing unrelated untracked files in the working tree left untouched.
