## What changes and why

<!-- One or two sentences. Link the issue if there is one. -->

## How to reproduce or check it

<!-- The command, input or test that shows the problem before and the fix after. -->

## Affected outputs

<!-- Which estimates, rankings, report text or page figures move, and by roughly how much. Write "none" for a change that moves no output. -->

## Data sources

<!-- For any new or changed figure: the primary source (URL), its date, and its licence. Generated files must come from rerunning their script, named here. Write "none" if no data changed. -->

## AI assistance (required)

AI assistance: <!-- Enter none or name the tool and its role on this line. -->

<!-- State any AI tools/models used substantively for code, tests, data extraction or prose (write "none" if none). Use `Assisted-by:` trailers in commits rather than `Co-Authored-By:`. -->

## Checklist

- [ ] `python3 scripts/no_network.py -- python3 -m unittest discover -v` passes
- [ ] `ruff check .`, `python3 scripts/sync_web_constants.py --check`, `python3 scripts/no_network.py -- python3 scripts/validate_model.py --check`, and `python3 scripts/release.py --lint` pass
- [ ] Zero em-dashes (`\u2014`) in `README.md`, `docs/index.html`, `docs/calculator.html`, and `docs/estimator.js`
- [ ] If an estimate or any hashed estimator input (`provenance.py`) changed: `python3 scripts/no_network.py -- python3 scripts/scorecard.py` and `python3 scripts/sync_web_constants.py` were rerun, `python3 scripts/no_network.py -- python3 scripts/audit_router_baselines.py --verify` passed, and any drifted generated reports were regenerated (`audit_router_baselines.py --offline --write-report`, `validate_model.py --write-report`, `validate_wall.py --write`, `validate_serving.py --write`, `validate_candidate.py --write`)
- [ ] If `app/` changed: `cd app && bun test` passes and `python3 scripts/build_npm.py` succeeds locally
- [ ] A new dataset has rows in `DATA_LICENSES.md` and `CONTRIBUTING.md`; any new tracked report is indexed in `reports/README.md`
- [ ] `CHANGELOG.md` has a line under Unreleased
- [ ] I reviewed and can explain all code changes
- [ ] I checked the sources listed below, or the list is empty
- [ ] No personal usage logs, exports or reports are included

<!-- Paste the output of `python3 scripts/source_review.py list --base origin/main` here. AI tools can prepare the list. Only a person ticks the two "I" boxes or a source. -->
