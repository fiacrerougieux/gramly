"""Retrospective Phase 2 stress test excluding both accelerator and model family."""

import json
from collections import defaultdict
from statistics import mean, geometric_mean
from math import log

from scripts.hybrid_candidate import family, gpu, fit
from scripts.serving_candidate import Case
from scripts.validate_load import hybrid, summary, wall_test


def evaluate(refs, wall):
    rows = []
    groups = defaultdict(list)
    for target in wall:
        case = target[0]
        # wall_test already excludes the target GPU from both levels of fitting.
        # Only the target row itself may contain its model family.
        train = [r for r in refs if family(r.case) != family(case)]
        others = [r for r in wall if family(r[0]) != family(case)]
        row = wall_test(train, [target, *others])[0]
        rows.append(row)
        groups[f"{gpu(case)}/{family(case)}"].append(row)

    def compare(panel):
        result = {}
        for energy, metric in [(False, "tokens_s"), (True, "AC_J_per_token")]:
            scores = summary(panel, energy)
            base, candidate = scores["Cap only"], scores["Mode + cap"]
            result[metric] = {
                "cap_only": base,
                "mode_plus_cap": candidate,
                "reduction_in_mean_absolute_log_error": log(base["factor"])
                - log(candidate["factor"]),
            }
        return result

    folds = {key: compare(panel) for key, panel in groups.items()}
    return dict(
        retrospective=True,
        all_runs=compare(rows),
        folds=folds,
        equal_fold_reduction={
            metric: mean(
                f[metric]["reduction_in_mean_absolute_log_error"]
                for f in folds.values()
            )
            for metric in ("tokens_s", "AC_J_per_token")
        },
        rows=rows,
    )


def b300_test(refs, wall, targets):
    """Apply Phase 2 to uncapped B300 rows without using their rates in the fit."""
    if any(
        gpu(r.case) == "b300" or r.vendor in hybrid.audit.EXCLUDE for r in refs
    ) or any(gpu(c) == "b300" for c, _, _ in wall):
        raise ValueError("Contaminated B300 training pool")
    rates = fit(refs)
    calibration = wall_test(refs, wall)
    factors = {
        mode: geometric_mean(
            r["actual"] / r["predictions"]["Cap only"]
            for r in calibration
            if r["mode"] == mode
        )
        for mode in ("Server", "Offline")
    }
    rows = []
    for g, w, m, v, system, t in targets:
        if g != "b300":
            raise ValueError("Unexpected hardware")
        raw = rates.rate(Case(g, w, m))
        rows.append(
            dict(
                workload=w,
                mode=m,
                vendor=v,
                system=system,
                actual=t,
                predictions={"Cap only": raw, "Mode + cap": raw * factors[m]},
            )
        )
    return dict(factors=factors, scores=summary(rows), rows=rows)


def run():
    audit = hybrid.audit
    data = json.loads(audit.SNAP.read_bytes())
    refs = audit.references(data)
    wall = list(audit.wall_rows())
    return dict(
        joint_holdout=evaluate(refs, wall),
        b300_throughput=b300_test(refs, wall, data["b300"]),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
