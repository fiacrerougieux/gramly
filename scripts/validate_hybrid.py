"""Retrospective, offline hybrid benchmark. Run with --write or --check."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_candidate as audit
from scripts.serving_candidate import (
    DEVICES,
    Case,
    Reference,
    baseline,
    forecast,
    node_watts,
)
from scripts.hybrid_candidate import fit, gpu, family, PENALTY

REPORT = ROOT / "reports/Hybrid validation.md"
RESULT = REPORT.with_suffix(".json")
GROUPS = {
    "GPU": lambda r: gpu(r.case),
    "Generation": lambda r: DEVICES[r.case.gpu].generation,
    "Vendor": lambda r: r.vendor,
    "Model family": lambda r: family(r.case),
}


def folds(refs, key):
    for value in sorted({key(r) for r in refs}):
        yield (
            value,
            [r for r in refs if key(r) != value],
            [r for r in refs if key(r) == value],
        )


def scores(ratios):
    if not ratios or not all(math.isfinite(r) and r > 0 for r in ratios):
        raise ValueError("Expected finite, positive prediction ratios")
    logs = [math.log(r) for r in ratios]
    return dict(
        n=len(logs),
        factor=math.exp(mean(map(abs, logs))),
        bias=math.exp(mean(logs)),
        mdape=median(abs(r - 1) for r in ratios),
        worst=math.exp(max(map(abs, logs))),
    )


def radius(ratios):
    errors = sorted(abs(math.log(r)) for r in ratios)
    return math.exp(errors[math.ceil(0.9 * len(errors)) - 1])


def grouped(refs):
    results = {}
    for name, key in GROUPS.items():
        pooled = []
        groups = {}
        for value, train, test in folds(refs, key):
            model = fit(train)
            ratios = [model.rate(r.case) / r.tokens_s for r in test]
            groups[value] = scores(ratios)
            pooled.extend(ratios)
        results[name] = dict(overall=scores(pooled), groups=groups)
    return results


def measurements(case, watts, rate):
    if not all(math.isfinite(v) and v > 0 for v in (watts, rate)):
        raise ValueError("Invalid server measurement")
    return dict(rate=rate, watts=watts, energy=watts / rate)


def predict(model, case):
    return measurements(case, node_watts(case), model.rate(case))


def intervals(refs, wall, target):
    """Other wall GPUs supply residuals. Exclude both target and calibration
    GPU families from each nested throughput fit."""
    residuals = defaultdict(list)
    models = {}
    for c, w, t in wall:
        if gpu(c) == gpu(target):
            continue
        if gpu(c) not in models:
            models[gpu(c)] = fit(
                [r for r in refs if gpu(r.case) not in {gpu(c), gpu(target)}]
            )
        actual = measurements(c, w, t)
        for k, p in predict(models[gpu(c)], c).items():
            residuals[k].append(p / actual[k])
    if not residuals:
        raise ValueError("No independent calibration rows")
    return {k: radius(v) for k, v in residuals.items()}


def evaluate(refs, wall, b300):
    if any(r.vendor in audit.EXCLUDE or r.case.gpu == "b300" for r in refs):
        raise ValueError("Contaminated training pool")
    rows = []
    models = {}
    for c, w, t in wall:
        train = [r for r in refs if gpu(r.case) != gpu(c)]
        if gpu(c) not in models:
            models[gpu(c)] = fit(train), intervals(refs, wall, c)
        model, width = models[gpu(c)]
        pred = predict(model, c)
        rates = {
            label: forecast(c, train, scaling=rule)
            for label, rule in [
                ("Unscaled", "raw"),
                ("Peak compute", "compute"),
                ("Candidate (matched)", "roofline"),
            ]
        }
        rates["Original candidate"] = forecast(c, refs)
        rates["Hybrid"] = pred["rate"]
        energy = {k: pred["watts"] / v for k, v in rates.items()}
        energy["Production"] = baseline(c)
        rows.append(
            dict(
                gpu=c.gpu,
                workload=c.workload,
                mode=c.mode,
                cap_w=c.cap_w,
                actual=measurements(c, w, t),
                hybrid=pred,
                rate=rates,
                energy=energy,
                interval={k: [v / width[k], v * width[k]] for k, v in pred.items()},
            )
        )
    summary = {}
    for metric in ("energy", "rate", "watts"):
        summary[metric] = {}
        methods = rows[0][metric] if metric != "watts" else ["Hybrid"]
        for name in methods:
            ratios = [
                (r["hybrid"][metric] if name == "Hybrid" else r[metric][name])
                / r["actual"][metric]
                for r in rows
            ]
            summary[metric][name] = scores(ratios)
        summary[metric]["Hybrid"]["covered"] = sum(
            r["interval"][metric][0] <= r["actual"][metric] <= r["interval"][metric][1]
            for r in rows
        )
    split = {}
    for label, key in [
        ("generation", lambda r: DEVICES[r["gpu"]].generation),
        ("workload", lambda r: r["workload"]),
    ]:
        split[label] = {
            v: {
                m: scores(
                    [r["hybrid"][m] / r["actual"][m] for r in rows if key(r) == v]
                )
                for m in ("energy", "rate", "watts")
            }
            for v in sorted(set(map(key, rows)))
        }
    model = fit(refs)
    if any(r.case.gpu != "b300" for r in b300):
        raise ValueError("Invalid B300 split")
    speed = {
        label: scores([fn(r.case) / r.tokens_s for r in b300])
        for label, fn in [
            ("Hybrid", model.rate),
            ("Candidate", lambda c: forecast(c, refs)),
            ("Unscaled", lambda c: forecast(c, refs, scaling="raw")),
            ("Peak compute", lambda c: forecast(c, refs, scaling="compute")),
        ]
    }
    return dict(
        wall=summary,
        strata=split,
        rows=rows,
        b300=speed,
        holdouts=grouped(refs),
        penalty=PENALTY,
        coefficients=model.coefficients,
    )


def build():
    data = json.loads(audit.SNAP.read_bytes())
    b300 = [Reference(Case(g, w, m), v, r) for g, w, m, v, _, r in data["b300"]]
    result = evaluate(audit.references(data), list(audit.wall_rows()), b300)
    inputs = [
        audit.SNAP,
        ROOT / "reports/Wall measurements.json",
        ROOT / "data/mlperf_power.json",
        ROOT / "data/inferencex_power.json",
        ROOT / "scripts/serving_candidate.py",
        ROOT / "scripts/hybrid_candidate.py",
        ROOT / "scripts/validate_candidate.py",
        Path(__file__).resolve(),
        ROOT / "token_carbon.py",
    ]
    result["sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_text(encoding="utf-8").encode()
        ).hexdigest()
        for p in inputs
    }
    result["source_sha256"] = data["sha256"]
    return json.loads(
        json.dumps(result, allow_nan=False),
        parse_float=lambda x: float(f"{float(x):.8g}"),
    )


def report(d):
    wall = d["wall"]
    e = wall["energy"]["Hybrid"]
    improvement = 1 - math.log(e["factor"]) / math.log(
        wall["energy"]["Original candidate"]["factor"]
    )
    over = sum(r["hybrid"]["rate"] > r["actual"]["rate"] for r in d["rows"])
    lines = [
        "# Does a learned throughput correction improve server energy forecasts?",
        "",
        f"The hybrid predicts throughput above the measured rate on {over} of {e['n']} metered runs. "
        f"Its typical server energy error is **{e['factor']:.3f}×**, compared with "
        f"{wall['energy']['Original candidate']['factor']:.3f}× for the original candidate. "
        f"On B300 its throughput error is {d['b300']['Hybrid']['factor']:.3f}×. "
        "B300 has no wall measurements here. Keep this experiment separate from production.",
        "",
        "## Research targets",
        "",
    ]
    for target, passed in [
        (
            f"Energy error at most 1.25× (observed {e['factor']:.3f}×)",
            e["factor"] <= 1.25,
        ),
        (
            f"Geometric prediction / measurement between 0.90 and 1.10 (observed {e['bias']:.3f})",
            0.9 <= e["bias"] <= 1.1,
        ),
        (
            f"Mean absolute log error reduction against original candidate at least 10% (observed {improvement:+.1%})",
            improvement >= 0.1,
        ),
    ]:
        lines.append(f"- {target} ({'met' if passed else 'missed'})")
    lines.extend(
        [
            "",
            "## Metered eight-GPU servers",
            "",
            "Typical error is exp(mean absolute log ratio). Bias is the geometric mean prediction / observation. "
            "MdAPE is median absolute percentage error. Worst is the largest symmetric error factor. "
            "Each run has equal weight. Paired Offline and Server runs share systems.",
            "",
        ]
    )

    def table(entries):
        lines.extend(
            [
                "| Method or split | Runs | Typical | Bias | MdAPE | Worst | 90% interval hits |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, s in entries:
            hits = (
                f"{s['covered']}/{s['n']} ({s['covered'] / s['n']:.1%})"
                if "covered" in s
                else ""
            )
            lines.append(
                f"| {label} | {s['n']} | {s['factor']:.3f}× | {s['bias']:.3f} | {s['mdape']:.1%} | {s['worst']:.3f}× | {hits} |"
            )
        lines.append("")

    for m, title in [
        ("energy", "AC joules per generated token"),
        ("rate", "Aggregate generated tokens per second"),
        ("watts", "AC watts"),
    ]:
        lines.extend(["### " + title, ""])
        table(wall[m].items())
    lines.extend(
        [
            "Production uses the existing IT energy proxy. The other methods divide the same estimated node watts by forecast throughput. "
            "Power caps affect watts only. The original candidate excludes the exact target GPU. "
            "Matched, unscaled, peak compute and hybrid also group H100 NVL with H100. "
            "The power coefficients were previously checked on related measurements.",
            "",
            "### Hybrid residuals by generation and workload",
            "",
            "| Slice | Runs | Rate bias | Power bias | Energy bias | Typical energy error |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for groups in d["strata"].values():
        for label, s in groups.items():
            lines.append(
                f"| {label} | {s['energy']['n']} | {s['rate']['bias']:.3f} | {s['watts']['bias']:.3f} | {s['energy']['bias']:.3f} | {s['energy']['factor']:.3f}× |"
            )
    lines.extend(
        [
            "",
            "Energy bias equals power bias divided by rate bias. "
            "The [JSON results](Hybrid%20validation.json) include per-run predictions, observations, interval endpoints and input hashes.",
            "",
            "## B300 throughput only (retrospective)",
            "",
            "Fit on all 197 references. The 30 B300 results had already been inspected. "
            "The Llama 2 accuracy target changed between releases. Score individual runs here, rather than workload medians.",
            "",
        ]
    )
    table(d["b300"].items())
    lines.extend(
        [
            "## Reference throughput cross-validation",
            "",
            "Each experiment removes one group at a time before fitting. Pool predictions across folds. "
            "Model families are Llama and Mixtral. Each vendor fold removes that submitter across all workloads.",
            "",
        ]
    )
    table((k, s["overall"]) for k, s in d["holdouts"].items())
    lines.extend(
        [
            "## Reproduction and limitations",
            "",
            "Use the [candidate sources and hardware assumptions](Candidate%20validation.md). "
            "For each GPU, workload and scenario, take the median log(measured rate / analytical rate) within vendor, then the median across vendors. "
            f"Fit ridge regression (sum of squared errors plus {d['penalty']:g} times the sum of squared slopes, unpenalised intercept). "
            "Features in coefficient order after the intercept are natural logs of peak TFLOP/s / 2000, bandwidth in GB/s / 3350, "
            "bits / 8, active billions / 70, total / active, prompt / output and batch / 256, then a Server indicator. "
            "Multiply the analytical rate by the exponentiated prediction. Precision and generation are confounded.",
            "",
            "For each target GPU family, calibrate each metric on the remaining wall families. "
            "For each calibration family refit without either family. Divide and multiply the point forecast by exp(the nearest-rank 90th percentile of absolute log errors). "
            "These nominal intervals are exploratory. Few hardware families and correlated workloads preclude a coverage guarantee.",
            "",
            "Reserve the next eligible independent eight-GPU MLPerf release for prospective evaluation. "
            "Record predictions and input hashes before inspecting outcomes. Score energy only where server AC power and aggregate throughput are available.",
            "",
            "Run `python3 scripts/no_network.py -- python3 scripts/validate_hybrid.py --check` or regenerate both files with `--write`. Local SHA-256 inputs use LF line endings.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = build()
    for path, content in [
        (RESULT, json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"),
        (REPORT, report(d)),
    ]:
        if args.write:
            path.write_text(content, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {path.name}. Run validate_hybrid.py --write")


if __name__ == "__main__":
    main()
