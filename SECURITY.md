# Security Policy

## Scope and threat model

This repository contains four components with different trust boundaries:

1. **Python estimator, router, advisor and usage report (`token_carbon.py`, `grid.py`, `provenance.py`, `router.py`, `advisor.py`, `report.py`, `usage_import.py`):** Standard-library Python. `report.py` and `advisor.py` are offline by default (`report.py --online` and `advisor.py --live-grid` opt into live grid API lookups and macOS Keychain reads via `grid.secret()`). `token_carbon.footprint()`, `grid.py`, and `router.py settle` make outbound HTTPS requests to public or keyed grid APIs and GitHub (`data_centers.json`) unless `GPT_OFFLINE=1`, `offline=True`, `grid.offline_mode()`, or `router.py settle --offline` is active. `CarbonOpenRouter.chat()` / `.generation()`, `router.py` live endpoint lookups (`rank_model()` / CLI), and `router.py --dispatch` always contact OpenRouter over HTTPS (use `token_carbon.footprint(..., offline=True)` or `router.rank_endpoints()` with saved snapshots for offline runs). `report.py` reads local coding-agent logs in memory, discards message text, and caches model/provider names, token counts, timestamps, hardware/quantisation metadata, estimate JSON and hashed call/session/project/file identifiers in `~/.cache/grams-per-token/usage_report.sqlite` (never message text, raw session IDs or log file paths).
2. **Static web page (`docs/`):** Client-side HTML and JavaScript calculator with no backend or telemetry.
3. **Gramly local dashboard (`app/`)**. This checkout binds both servers to loopback. Use it only on a trusted single-user computer. The dashboard checks the Host and any Origin, and requires a per-run bearer token on API and trace requests. The startup link carries the token in its fragment. The browser removes that fragment and stores the token for this tab. Keep terminal output and the link private. The Python estimator accepts only loopback requests with a separate credential from its parent. The dashboard always starts its own estimator.
   - **Local data** includes usage records, file paths, imported conversations if you choose to save them (or imported them with an earlier version), trace inputs, outputs and attributes, and refinement diffs in plaintext SQLite (`~/.grams-per-token/token-trace.sqlite` via npm or `app/data/token-trace.sqlite` from source). Redaction covers only known key formats. The estimator stores custom sizes beside the database by default. Pi stores chat keys and sessions in `~/.pi/agent/`. A local process running as you can access these files.
   - **Network access** includes the selected chat provider, provider tests, Ollama discovery, optional `PHOENIX_OTLP_URL` trace export and grid APIs when configured. Ollama models are registered in memory. The dashboard does not write to `~/.pi/agent/models.json`. Approved sandboxed shell commands can access the domains in `DEFAULT_ALLOWED_DOMAINS`. Only approve commands you understand.
   - **Shell commands** receive only a fixed list of environment variables that common tools need, such as `PATH` and `HOME`. They can write only to the workspace. They cannot read the rest of your home folder, other users' folders or mounted drives, except for common language tools such as `~/.bun` and `~/.nvm`. They can still read system folders and the system temp folder, and everything in the workspace apart from protected names such as `.env` and `.git` at its top level. What a command prints goes to the chat model you selected. A timeout, a cancel or more than 10 MB of output stops the command and everything it started.
   - **Workspace tools** need `GRAMLY_WORKSPACE`. Chat is off without it. They cannot change Gramly's own files, even when the workspace contains them. Automatic project extensions and MCP are disabled. Chat requests approval for shell commands and edits. The dashboard asks for confirmation before applying or rolling back a reviewed note in `.pi/`. These controls cannot protect against concurrent changes by another local process. Use a trusted project directory.
4. **GitHub Actions workflows (`.github/workflows/`):** All actions are pinned to full commit SHAs; `refresh-volumes.yml` runs read-only, and `disclosure-watch.yml` separates read-only secret access from the job that saves its record and opens an issue.

Areas of particular security interest include:
- Workspace jail, symlink handling, `workspaceDir` validation, unapproved `.pi/` writes (`/api/refinements/:id/apply`), command sandboxing / egress domains and workspace extension loading in `app/`.
- Localhost CSRF, DNS rebinding, `Origin`/`Host` validation, `/v1/traces` ingestion and sidecar access control in `app/`.
- Prompt/log injection or unsafe HTML rendering in `report.py` and `app/public/`.
- Supply-chain or secret-exposure risks in `.github/workflows/` and `scripts/`.

## Known dependency advisories

`bun audit` in `app/` reports three advisories, checked on 25 December 2026. Gramly does not reach the affected code in any of them. We update when the packages that pin these versions do.

| Package | Advisory | Why it is not reached |
|---|---|---|
| zod 3.25 (high) | [GHSA-mrhx-c7xc-m3w5](https://github.com/advisories/GHSA-mrhx-c7xc-m3w5) | The flaw is in version 4 array schemas. The sandbox package imports the older `zod/v3`, and nothing imports the OpenAI package's zod helper. |
| semver 7.8.5 (moderate) | [GHSA-rfgr-cjwv-66j6](https://github.com/advisories/GHSA-rfgr-cjwv-66j6) | Needs a very long version range from an outsider. The pi agent reads ranges only from your own list of pi packages. |
| minimatch 11.0.9 (low) | [GHSA-3924-r96c-gp9w](https://github.com/advisories/GHSA-3924-r96c-gp9w) | Needs an attacker to supply the options object. The pi agent sets those options in its own code. |

## Supported versions

Security fixes are applied to the `main` branch and released in the next version. Older tags do not receive backports.

## Reporting a vulnerability

Please **do not** open a public GitHub issue with exploit details for a security vulnerability.

Report vulnerabilities privately through GitHub Security Advisories:
- https://github.com/fiacrerougieux/gramly/security/advisories/new

If Private Vulnerability Reporting is unavailable, open a minimal issue asking the maintainer for a private contact channel without posting exploit details, logs or payloads.

Please include:
- The affected component and file path(s).
- Minimal steps to reproduce (use synthetic inputs; never attach real usage logs, session exports, API keys or personal data).
- Expected impact and, if you have one, a suggested fix.

## Response expectations

This is a small open-source research project maintained on a best-effort basis. We aim to acknowledge private reports within 7 days and coordinate a fix before public disclosure.
