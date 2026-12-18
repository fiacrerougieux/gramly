# Security Policy

## Scope and threat model

This repository contains four components with different trust boundaries:

1. **Python estimator, router, advisor and usage report (`token_carbon.py`, `grid.py`, `provenance.py`, `router.py`, `advisor.py`, `report.py`, `usage_import.py`):** Standard-library Python. `report.py` and `advisor.py` are offline by default (`report.py --online` and `advisor.py --live-grid` opt into live grid API lookups and macOS Keychain reads via `grid.secret()`). `token_carbon.footprint()`, `grid.py`, and `router.py settle` make outbound HTTPS requests to public or keyed grid APIs and GitHub (`data_centers.json`) unless `GPT_OFFLINE=1`, `offline=True`, `grid.offline_mode()`, or `router.py settle --offline` is active. `CarbonOpenRouter.chat()` / `.generation()`, `router.py` live endpoint lookups (`rank_model()` / CLI), and `router.py --dispatch` always contact OpenRouter over HTTPS (use `token_carbon.footprint(..., offline=True)` or `router.rank_endpoints()` with saved snapshots for offline runs). `report.py` reads local coding-agent logs in memory, discards message text, and caches model/provider names, token counts, timestamps, hardware/quantisation metadata, estimate JSON and hashed call/session/project/file identifiers in `~/.cache/grams-per-token/usage_report.sqlite` (never message text, raw session IDs or log file paths).
2. **Static web page (`docs/`):** Client-side HTML and JavaScript calculator with no backend or telemetry.
3. **Gramly local dashboard (`app/`):** A localhost-only Bun/TypeScript server (`app/src/`) and unauthenticated loopback Python sidecar (`app/sidecar/emissions_server.py`; target overridable via `EMISSIONS_URL`) that import local coding-agent sessions and optionally provide chat, tracing and workspace tools. Unlike `report.py`, `app/` persists full imported conversation text, raw local transcript paths, OTLP span payloads/attributes (redacted only for a small set of API-key prefixes) and refinement diffs in plaintext SQLite (`~/.grams-per-token/token-trace.sqlite` when installed via npm, or `app/data/token-trace.sqlite` when run from source), stores optional user-entered chat API keys in plaintext JSON (`~/.pi/agent/auth.json`, mode `0600`), and writes pi chat sessions under `~/.pi/agent/sessions`. In addition: `POST /api/sizes` proxies to sidecar `POST /sizes`, which writes `~/.grams-per-token/custom_sizes.json` (or `app/data/custom_sizes.json`); `/api/health` and `/api/models` probe `OLLAMA_HOST` (`127.0.0.1:11434` by default) and write `~/.pi/agent/models.json`; whenever the sidecar runs with `offline=False` (triggered by live grid env vars or `"offline": false` in the request body), `grid.py` can query keyed APIs, keyless UK NESO (`GB`), GitHub `data_centers.json`, and macOS Keychain keys; `POST /api/chat`, `POST /api/keys/test` and optional `PHOENIX_OTLP_URL` send data to configured external endpoints; approved sandboxed `bash` commands allow outbound access to `DEFAULT_ALLOWED_DOMAINS` (`registry.npmjs.org`, `pypi.org`, `files.pythonhosted.org`, `github.com`, `raw.githubusercontent.com`); `POST /api/chat` and `POST /api/refine` accept a client-supplied `workspaceDir`; and `POST /api/refinements/:id/apply` and `/rollback` mutate `.pi/` files inside that `workspaceDir` without `ApprovalManager`. `app/` is designed strictly for single-user local use on loopback (`127.0.0.1` / `localhost`) and must **not** be exposed to a shared network or the public internet.
4. **GitHub Actions workflows (`.github/workflows/`):** All actions are pinned to full commit SHAs; `refresh-volumes.yml` runs read-only, and `disclosure-watch.yml` separates read-only secret access from pull-request creation.

Areas of particular security interest include:
- Workspace jail, symlink handling, `workspaceDir` validation, unapproved `.pi/` writes (`/api/refinements/:id/apply`), command sandboxing / egress domains and workspace extension loading in `app/`.
- Localhost CSRF, DNS rebinding, `Origin`/`Host` validation, `/v1/traces` ingestion and sidecar access control in `app/`.
- Prompt/log injection or unsafe HTML rendering in `report.py` and `app/public/`.
- Supply-chain or secret-exposure risks in `.github/workflows/` and `scripts/`.

## Supported versions

Security fixes are applied to the `main` branch and released in the next version. Older tags do not receive backports.

## Reporting a vulnerability

Please **do not** open a public GitHub issue with exploit details for a security vulnerability.

Report vulnerabilities privately through GitHub Security Advisories:
- https://github.com/fiacrerougieux/grams-per-token/security/advisories/new

If Private Vulnerability Reporting is unavailable, open a minimal issue asking the maintainer for a private contact channel without posting exploit details, logs or payloads.

Please include:
- The affected component and file path(s).
- Minimal steps to reproduce (use synthetic inputs; never attach real usage logs, session exports, API keys or personal data).
- Expected impact and, if you have one, a suggested fix.

## Response expectations

This is a small open-source research project maintained on a best-effort basis. We aim to acknowledge private reports within 7 days and coordinate a fix before public disclosure.
