## What changes and why

<!-- One or two sentences. Link the issue if there is one. -->

## How to reproduce or check it

<!-- The command, input or test that shows the problem before and the fix after. -->

## Affected outputs

<!-- Which estimates, rankings, report text or page figures move, and by roughly how much. Write "none" for a change that moves no output. -->

## Data sources

<!-- For any new or changed figure: the primary source (URL), its date, and its licence. Generated files must come from rerunning their script, named here. Write "none" if no data changed. -->

## Checklist

- [ ] `python3 scripts/no_network.py -- python3 -m unittest discover -v` passes
- [ ] `ruff check .` and `python3 scripts/sync_web_constants.py --check` pass
- [ ] If an estimate moved: `python3 scripts/audit_router_baselines.py --verify` was rerun, and the audit regenerated if its digest changed
- [ ] A new dataset has a row in `DATA_LICENSES.md`
- [ ] `CHANGELOG.md` has a line under Unreleased
- [ ] No personal usage logs, exports or reports are included
