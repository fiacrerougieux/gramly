# app/AGENTS.md

Scoped instructions for AI coding and auditing agents working inside `app/` (the Gramly local dashboard and `@gramly/cli` npm package).
Read the repository root [`AGENTS.md`](../AGENTS.md) first; the rules below add `app/`-specific requirements.

## Architecture

- `app/src/server.ts`: Hono HTTP/SSE server (localhost only), authentication, Host/Origin validation, API routes, OTLP `/v1/traces` ingest, static file serving.
- `app/src/agent.ts`: `pi-coding-agent` session wiring, tool registration, and approval gates.
- `app/src/security/jail.ts` and `app/src/extensions/security.ts`: Workspace containment, symlink resolution, and sandboxed shell execution.
- `app/src/db.ts`: Local SQLite persistence for sessions, messages, spans, and custom model sizes.
- `app/src/importers/`: Local transcript parsers (`claude-code.ts`, `codex.ts`, `pi.ts`, `index.ts`).
- `app/src/emissions.ts`: Client for the Python estimator sidecar with automatic zero-Python fallback via `app/src/js_fallback.ts`.
- `app/src/js_fallback.ts`: In-process zero-Python fallback engine backed directly by parity-tested `docs/estimator.js` and curated `data/*.json` tables (no forked physics or constants).
- `app/sidecar/emissions_server.py`: Authenticated localhost Python HTTP sidecar calling root `report.py`, `token_carbon.py`, and `usage_import.py`.
- `app/public/`: Static browser UI (`index.html`, `app.js`, `dashboard.js`, `api.js`, styles).
- `app/cli.mjs`: Node CLI launcher published via `scripts/build_npm.py` as `@gramly/cli`.
- `app/test/`: Bun unit and integration tests (spin up an authenticated sidecar on a temporary loopback port).

## Verification commands

Run from `app/` (and staging from the repository root) before considering any `app/` change done:

```bash
# Inside app/
bunx tsc --noEmit
python3 ../scripts/no_network.py -- bun test

# From repository root
python3 scripts/build_npm.py
```

Also run the root Python verification suite if you touched `app/sidecar/emissions_server.py` or any estimator/data file it imports.

## Hard invariants for `app/`

1. **Localhost-only security boundary.** Preserve per-run bearer/session token authentication, `Host` and exact `Origin` validation, Content Security Policy headers, separate sidecar credentials, and path-separator checks on static file serving.
2. **Workspace containment and approvals.** Never weaken `jail.ts` symlink checks, server-selected workspace restrictions (`GRAMLY_WORKSPACE`, refusing home/root directories), disabled third-party extension discovery in `agent.ts`, or approval prompts for mutating tools and `/api/refinements/:id/apply` / rollback actions.
3. **Estimator parity.** Emissions and cost calculations must use `app/sidecar/emissions_server.py` (backed by `report.py` and `token_carbon.py`) when Python 3.11+ is available, or the parity-tested `docs/estimator.js` + `data/*.json` via `app/src/js_fallback.ts` when running in zero-Python mode. Never fork formulas or zone priors in TypeScript.
4. **Offline tests and clean dependencies.** Keep `bun.lock` pinned and synchronized with `app/package.json`. Every test in `app/test/` must pass under `../scripts/no_network.py` using loopback connections only.
5. **Privacy and packaging.** Never commit `app/data/`, `app/.pi/`, `.env*`, or real transcripts. Check `scripts/build_npm.py` whenever adding a new runtime file under `app/src/` or `app/public/` so the staged npm package stays complete.
6. **Regression tests.** Add or update tests in `app/test/` covering every security guard, API route, importer edge case, or sidecar contract change.
