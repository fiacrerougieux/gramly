"""Score absolute AC energy and paired changes for the pinned eight-GPU runs."""

from dataclasses import asdict
from itertools import combinations
import json
import math
from statistics import mean, median

from studies.validation.trial import (
    DEVICES,
    SNAP,
    predictions,
    references,
    transfer_refs,
    wall_rows,
)


def summarize(rows, reference, paired=False):
    """Each row contains positive J/token values or positive B/A ratios."""
    if not rows:
        return {}
    metrics = {}
    for name in rows[0]["values"]:
        actual = [r["measured"] for r in rows]
        predicted = [r["values"][name] for r in rows]
        errors = [abs(math.log(p / a)) for p, a in zip(predicted, actual)]
        metrics[name] = dict(
            mean_absolute_log_error=mean(errors),
            typical_factor=math.exp(mean(errors)),
            worst_factor=math.exp(max(errors)),
        )
        if paired:
            metrics[name].update(
                correct=sum(
                    (p > 1 and a > 1) or (p < 1 and a < 1)
                    for p, a in zip(predicted, actual)
                ),
                abstained=sum(p == 1 for p in predicted),
                measured_ties=sum(a == 1 for a in actual),
                median_ratio=median(predicted),
            )
    base = metrics[reference]["mean_absolute_log_error"]
    for item in metrics.values():
        item["skill"] = 1 - item["mean_absolute_log_error"] / base if base else None
    return metrics


def recommends(ratio, threshold):
    return ratio != 1 and max(ratio, 1 / ratio) >= threshold


def decisions(rows, name, threshold):
    """Relative energy above the better measured endpoint, for calls made."""
    excess = []
    ties = 0
    for row in rows:
        p = row["values"][name]
        a = row["measured"]
        if not recommends(p, threshold):
            continue
        ties += a == 1
        chosen = a if p < 1 else 1
        excess.append(chosen / min(1, a) - 1)
    return dict(
        minimum_factor=threshold,
        selected=len(excess),
        eligible=len(rows),
        correct=sum(x == 0 for x in excess) - ties,
        measured_ties=ties,
        worse=sum(x > 0 for x in excess),
        mean_excess=mean(excess) if excess else None,
        worst_excess=max(excess, default=None),
    )


def paired_refs(a, b, refs, generation, model_family):
    # Filter separately because mode pairs use different throughput pools.
    return [
        ref
        for ref in transfer_refs(a, refs, generation, model_family)
        if ref.case.gpu != b.gpu
        and (
            not generation
            or DEVICES[ref.case.gpu].generation != DEVICES[b.gpu].generation
        )
    ]


def comparisons(runs, refs, *, systems, generation=False, model_family=False):
    rows, unsupported = [], []
    for (a, left), (b, right) in combinations(runs.items(), 2):
        if a.workload != b.workload:
            continue
        if systems:
            if a.mode != b.mode or a.gpu == b.gpu:
                continue
        elif (a.gpu, a.cap_w) != (b.gpu, b.cap_w) or a.mode == b.mode:
            continue
        elif a.mode == "Server":
            a, b, left, right = b, a, right, left

        pair = dict(a=asdict(a), b=asdict(b))
        # Keep both endpoints out of the throughput pool, even when comparing GPUs.
        first = paired_refs(a, b, refs, generation, model_family)
        second = paired_refs(b, a, refs, generation, model_family)
        if not first or not second:
            unsupported.append(pair)
            continue
        pa = predictions(a, first, model_family)
        pb = predictions(b, second, model_family)
        ratios = {name: pb[name] / pa[name] for name in pa}
        rows.append(
            dict(**pair, measured=right / left, values=dict(no_change=1, **ratios))
        )
    if not systems and len(rows) > 1:
        # A descriptive baseline fitted without the tested configuration.
        for row in rows:
            row["values"]["other_pairs"] = median(
                r["measured"] for r in rows if r is not row
            )
    metrics = summarize(rows, "no_change", paired=True)
    if systems:
        common = [
            row
            for row in rows
            if all(
                value != 1
                for method, value in row["values"].items()
                if method != "no_change"
            )
        ]
        for name, item in metrics.items():
            if name != "no_change":
                item["common_choices"] = decisions(common, name, 1)
            item["choices"] = [decisions(rows, name, t) for t in (1, 1.1, 1.25, 1.5)]
    return dict(
        scored=len(rows),
        unsupported=unsupported,
        median_measured_ratio=median(r["measured"] for r in rows) if rows else None,
        metrics=metrics,
        rows=rows,
    )


def pinned_runs():
    runs = {}
    for case, watts, rate in wall_rows():
        if case in runs:
            raise ValueError(f"Duplicate case {case}")
        runs[case] = watts / rate
    return runs


def benchmark(refs, *, runs=None, generation=False, model_family=False):
    if runs is None:
        runs = pinned_runs()
    absolute = []
    unsupported = []
    for case in runs:
        eligible = transfer_refs(case, refs, generation, model_family)
        if eligible:
            absolute.append(
                dict(
                    case=asdict(case),
                    measured=runs[case],
                    values=predictions(case, eligible, model_family),
                )
            )
        else:
            unsupported.append(asdict(case))
    return dict(
        absolute=dict(
            scored=len(absolute),
            unsupported=unsupported,
            metrics=summarize(absolute, "compute_only"),
            rows=absolute,
        ),
        modes=comparisons(
            runs, refs, systems=False, generation=generation, model_family=model_family
        ),
        systems=comparisons(
            runs, refs, systems=True, generation=generation, model_family=model_family
        ),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            benchmark(references(json.loads(SNAP.read_text()))),
            indent=2,
            allow_nan=False,
        )
    )
