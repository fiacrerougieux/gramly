"""Offline load-aware throughput experiments. Run with --check or --write."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_hybrid as hybrid, validate_serving as serving
from scripts.hybrid_candidate import fit, gpu
from scripts.load_candidate import (
    cap_factor,
    fit_knee,
    positive,
    rate_at_limit,
    median_gains,
    transfer_rate,
)
from scripts.serving_candidate import node_watts

REPORT = ROOT / "reports/Load validation.md"


def panels(rows):
    """Infer steady-state output rate only where watts and joules scope one GPU."""
    groups = serving.group_runs([r for r in rows if r["num_gpus"] == 1])
    result = {}
    for key, runs in sorted(groups.items()):
        for chip in serving.GPUS:
            rates = {
                b: positive(r["avg_power_watts"]) / r[serving.J]
                for (g, b), r in runs.items()
                if g == chip
            }
            if 8 in rates and len(rates) > 1:
                result[(*key, chip)] = rates
    return result


def sweep_test(groups):
    rows = []
    for key, panel in groups.items():
        model, task, precision, _, tp, chip = key
        train = [p for k, p in groups.items() if k[0] != model]
        knee = fit_knee(train)
        gains = median_gains(train)
        for limit, actual in sorted(panel.items()):
            if limit == 8:
                continue
            anchor = panel[8]
            rows.append(
                dict(
                    model=model,
                    task=task,
                    precision=precision,
                    tp=tp,
                    gpu=chip,
                    limit=limit,
                    anchor=anchor,
                    knee=knee,
                    actual=actual,
                    predictions={
                        "Fixed": anchor,
                        "Linear": anchor * limit / 8,
                        "Median gain": transfer_rate(anchor, limit, gains),
                        "Saturation": rate_at_limit(anchor, limit, knee),
                    },
                )
            )
    return rows


def wall_test(refs, wall):
    """Nested residual fitting. Never expose target hardware to calibration."""
    models = {}

    def raw(c, target):
        excluded = frozenset((gpu(c), target))
        if excluded not in models:
            models[excluded] = fit([r for r in refs if gpu(r.case) not in excluded])
        return models[excluded].rate(c)

    rows = []
    for c, w, t in wall:
        target = gpu(c)
        rate = raw(c, target)
        predictions = {"Hybrid": rate, "Cap only": rate * cap_factor(c)}
        for label, mode, cap in [
            ("Pooled", False, False),
            ("Mode", True, False),
            ("Mode + cap", True, True),
        ]:
            ratios = [
                positive(y) / (raw(other, target) * (cap_factor(other) if cap else 1))
                for other, _, y in wall
                if gpu(other) != target and (not mode or other.mode == c.mode)
            ]
            predictions[label] = (
                rate * (cap_factor(c) if cap else 1) * geometric_mean(ratios)
            )
        rows.append(
            dict(
                gpu=c.gpu,
                workload=c.workload,
                mode=c.mode,
                cap_w=c.cap_w,
                actual=positive(t),
                predictions=predictions,
                actual_energy=positive(w) / t,
                energy={k: node_watts(c) / v for k, v in predictions.items()},
            )
        )
    return rows


def summary(rows, energy=False):
    field, truth = ("energy", "actual_energy") if energy else ("predictions", "actual")
    return {
        name: hybrid.scores([r[field][name] / r[truth] for r in rows])
        for name in rows[0][field]
    }


def build():
    data = json.loads(hybrid.audit.SNAP.read_bytes())
    refs = hybrid.audit.references(data)
    if any(r.vendor in hybrid.audit.EXCLUDE or r.case.gpu == "b300" for r in refs):
        raise ValueError("Contaminated training pool")
    wall = wall_test(refs, list(hybrid.audit.wall_rows()))
    groups = panels(json.loads(serving.SOURCE.read_bytes())["rows"])
    sweeps = sweep_test(groups)
    inputs = [
        hybrid.RESULT,
        serving.SOURCE,
        hybrid.audit.SNAP,
        ROOT / "reports/Wall measurements.json",
        ROOT / "data/mlperf_power.json",
        ROOT / "token_carbon.py",
        *(
            ROOT / "scripts" / (s + ".py")
            for s in (
                "validate_load",
                "load_candidate",
                "validate_serving",
                "serving_candidate",
                "hybrid_candidate",
                "validate_hybrid",
                "validate_candidate",
            )
        ),
    ]
    result = dict(
        original=json.loads(hybrid.RESULT.read_bytes())["wall"]["energy"][
            "Original candidate"
        ],
        sweeps=sweeps,
        panels=len(groups),
        knee=fit_knee(groups.values()),
        rates=summary(sweeps),
        wall=wall,
        wall_rates=summary(wall),
        wall_energy=summary(wall, True),
        by_gpu={
            g: summary([r for r in wall if r["gpu"].split("_")[0] == g], True)
            for g in sorted({gpu(c) for c, _, _ in hybrid.audit.wall_rows()})
        },
        sha256={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(
                p.read_text(encoding="utf8").encode()
            ).hexdigest()
            for p in inputs
        },
    )
    return json.loads(
        json.dumps(result, allow_nan=False),
        parse_float=lambda x: float(f"{float(x):.8g}"),
    )


def table(values):
    return "\n".join(
        [
            "| Method | Runs | Typical error | Bias | Median absolute % error | Worst |",
            "|---|---:|---:|---:|---:|---:|",
            *(
                f"| {name} | {s['n']} | {s['factor']:.3f}× | {s['bias']:.3f} | {s['mdape']:.1%} | {s['worst']:.3f}× |"
                for name, s in values.items()
            ),
        ]
    )


def report(d):
    energy = d["wall_energy"]
    combined = energy["Mode + cap"]
    original = d["original"]
    improvement = 1 - math.log(combined["factor"]) / math.log(original["factor"])
    bias_status = "meets" if 0.9 <= combined["bias"] <= 1.1 else "misses"
    error_status = "meets" if combined["factor"] <= 1.25 else "misses"
    gain_status = "meets" if improvement >= 0.10 else "misses"
    return f"""# How does serving load change throughput?

## Single-GPU concurrency sweeps

Given one calibration run at a limit of eight sequences, the saturation curve predicts
higher-limit throughput with **{d["rates"]["Saturation"]["factor"]:.3f}×** typical error.
The nearest-limit empirical baseline scores **{d["rates"]["Median gain"]["factor"]:.3f}×**.
These are conditional forecasts for the same setup under backlog.

{table(d["rates"])}

Use [ML.ENERGY v3](../data/mlenergy_v3.json) single-GPU H100 and B200 runs.
Exclude flagged artefacts and ambiguous duplicate cells using the serving audit.
Keep {d["panels"]} sweeps with a limit of eight and at least one higher limit.
Each sweep fixes checkpoint, task, precision, GPU and parallel layout.
Infer generated tokens/s from average GPU watts divided by GPU joules per
generated token. Rounding and differences in measurement windows can affect this proxy.
Only the eight-sequence anchor uses measurements from the target sweep for prediction.

Assume step time has fixed overhead plus a cost per active sequence.
Use the configured sequence limit b as a proxy for active sequences.
The forecast is rate(8) × (1 + k/8) / (1 + k/b), where k is the limit
at half the asymptotic rate. Hold out the entire checkpoint across tasks and GPUs.
Choose k on other checkpoints by minimising mean absolute log error averaged
equally across training sweeps on a quarter-octave grid from 1 to 4096.
Fitting all sweeps gives k = {d["knee"]:.2f} for reuse outside this evaluation.
Fixed repeats the anchor. Linear multiplies by b/8. Median gain transfers the
median rate(b)/rate(8) from other checkpoints at the nearest available log limit.
Scores weight each held-out prediction equally. Related checkpoints may share architecture.

## Eight-GPU server experiment

The [hybrid benchmark](Hybrid%20validation.md) lacks active sequence counts and
matched eight-sequence anchors. We therefore evaluate two available controls separately
from the single-GPU curve. Keep the Phase 1 watts estimate fixed for all methods.

### Generated tokens per second

{table(d["wall_rates"])}

### AC joules per generated token

{table(energy)}

Mode + cap gives a mean absolute log error reduction of {improvement:.1%} against the
original candidate ({original["factor"]:.3f}×). Its bias {bias_status} the 0.90 to 1.10
target. It {error_status} the 1.25× error target and {gain_status} the 10% reduction target. Compare with cap
only before attributing any improvement to serving mode.

### Typical energy error by held-out GPU family

{table({g: s["Mode + cap"] for g, s in d["by_gpu"].items()})}

Cap only multiplies hybrid throughput by min(1, board cap / assumed normal
board watts), leaving uncapped runs unchanged. This is a sensitivity assumption.
Pooled multiplies hybrid throughput by the geometric mean observed/predicted
rate on other metered GPU families. Mode limits that calibration to the same
Offline or Server scenario. Mode + cap applies the power adjustment before
both calibration and prediction. Calibration refits the hybrid without either
the target or calibration GPU family. H100 includes NVL. The calibrated methods
need additional historical metered runs. Hardware, workload and power limits
are confounded across just three families. Paired scenarios share machines.

Typical error is exp(mean absolute log ratio). Bias is geometric mean predicted
over observed. Worst is the largest symmetric error factor. The [JSON](Load%20validation.json)
includes individual forecasts, group scores and input hashes.

These retrospective experiments cannot estimate the effect of arrival rates or
queueing. Next, meter the [controlled sweep](Serving%20experiment.md) with both
backlogged and time-stamped demand. Keep production unchanged and reserve the
next independent release for prospective testing.

Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_load.py --write`.
Verify with `--check`.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = build()
    for path, body in [
        (REPORT, report(d)),
        (REPORT.with_suffix(".json"), json.dumps(d, sort_keys=True, indent=2) + "\n"),
    ]:
        if args.write:
            path.write_text(body, encoding="utf8")
        elif not path.exists() or path.read_text(encoding="utf8") != body:
            raise SystemExit(f"Stale report: {path}")


if __name__ == "__main__":
    main()
