"""Reproduce eight-GPU model comparisons from pinned local measurements."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import defaultdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serving_candidate import (
    Case,
    Reference,
    DEVICES,
    WORK,
    forecast,
    node_watts,
    baseline,
    estimate,
    with_rate,
)

SNAP = ROOT / "reports/Throughput references.json"
PROFILES = ROOT / "data/server_profiles.json"
REPORT = ROOT / "reports/Candidate validation.md"
ACCEL = {
    "NVIDIA H100-SXM-80GB": "h100",
    "NVIDIA H200-SXM-141GB": "h200",
    "NVIDIA B200-SXM-180GB": "b200",
}
NAMES = {
    "llama2-70b-99": "llama2-70b",
    "llama2-70b-interactive-99": "llama2-70b-interactive",
    "mixtral-8x7b": "mixtral-8x7b",
    "llama3.1-405b": "llama3.1-405b",
    "llama3.1-8b": "llama3.1-8b",
}
EXCLUDE = {"NVIDIA", "Lenovo", "Fujitsu"}


def extract(folder):
    data = {"sha256": {}, "training": [], "b300": []}
    for ver in ("5.0", "5.1"):
        raw = (folder / f"gramly-mlperf{ver}.json").read_bytes()
        data["sha256"][ver] = hashlib.sha256(raw).hexdigest()
        for x in json.loads(raw):
            gpu = ACCEL.get(x["Accelerator"])
            if (
                not gpu
                or x["Model"] not in NAMES
                or x.get("has_power") is not False
                or x["Category"] != "closed"
                or x["Submitter"] in EXCLUDE
                or x["Scenario"] not in ("Server", "Offline")
                or x["Nodes"] != 1
                or x["a#"] != 8
                or x["inferred"]
                or x["errors"]
                or not x["compliance"]
                or x["Performance_Units"] != "Tokens/s"
                or x["weight_data_types"] != f"fp{DEVICES[gpu].bits}"
            ):
                continue
            data["training"].append(
                [
                    gpu,
                    NAMES[x["Model"]],
                    x["Scenario"],
                    x["Submitter"],
                    x["ID"] + " " + x["Platform"],
                    float(x["Performance_Result"]),
                ]
            )
    raw = (folder / "gramly-mlperf61.csv").read_bytes()
    data["sha256"]["6.1"] = hashlib.sha256(raw).hexdigest()
    for x in csv.DictReader(raw.decode().splitlines()):
        if (
            x["accelerator_model_name"].lower() != "nvidia b300-sxm-270gb"
            or x["Division"] != "closed"
            or x["number_of_nodes"] != "1"
            or x["accelerators_per_node"] != "8"
            or x["Units"] != "Tokens/s"
            or x["inferred"] != "0"
            or x["errors"] != "0"
            or x["weight_data_types"] != "fp4"
            or x["MlperfModel"] not in ("llama2-70b-99.9", "llama3.1-8b")
            or x["Scenario"] not in ("Server", "Offline")
        ):
            continue
        work = x["MlperfModel"].replace("-99.9", "")
        data["b300"].append(
            [
                "b300",
                work,
                x["Scenario"],
                x["Organization"],
                x["SystemName"],
                float(x["Result"]),
            ]
        )
    return data


def references(data):
    return [Reference(Case(g, w, m), v, r) for g, w, m, v, _, r in data["training"]]


def wall_rows():
    for x in json.loads((ROOT / "reports/Wall measurements.json").read_text()):
        yield (
            Case(x["gpu"], x["model"], x["scenario"], x["cap_w"]),
            x["mean_w"],
            x["tokens_s"],
        )
    for x in json.loads((ROOT / "data/mlperf_power.json").read_text())["rows"]:
        yield (
            Case(x["gpu_family"], x["mlperf_model"], x["scenario"]),
            x["node_power_w"],
            x["tokens_per_sec"],
        )


def profiles(data):
    """Freeze only comparable operating points. No target watts or speeds in the runtime table."""
    refs = references(data)
    result = {}
    for c, _, _ in wall_rows():
        key = f"{c.gpu}-{c.workload}-{c.mode.lower()}"
        if key in result:
            raise ValueError(f"Ambiguous operating point {key}")
        x = WORK[c.workload]
        result[key] = dict(
            model=x.name, total=x.total, active=x.active, prompt=x.prompt, output=x.output,
            batch=x.batch, gpu=c.gpu, bits=DEVICES[c.gpu].bits, mode=c.mode, cap_w=c.cap_w,
            watts=node_watts(c), output_tps=round(forecast(c, refs), 6),
        )
    return result


def score(ratios):
    logs = [math.log(r) for r in ratios]
    return (
        math.exp(stats.mean(abs(x) for x in logs)),
        math.exp(stats.mean(logs)),
        sum(x < 0 for x in logs),
        max(math.exp(abs(x)) for x in logs),
    )


def report(data):
    refs = references(data)
    cases = list(wall_rows())
    measured = [w / t for _, w, t in cases]
    shipped = [baseline(c) for c, _, _ in cases]
    candidate = [estimate(c, refs) for c, _, _ in cases]
    ratios = [p / m for p, m in zip(candidate, measured)]
    err, bias, below, worst = score(ratios)
    wins = sum(
        abs(math.log(p / m)) < abs(math.log(b / m))
        for p, b, m in zip(candidate, shipped, measured)
    )
    lines = ["# Can Gramly predict energy on another inference server?", ""]
    add = lines.append
    add(
        f"The experimental forecast was closer than the current default in **{wins} of {len(cases)} runs**. "
        f"Its typical error factor was **{err:.2f}×**. It underestimated {below} runs and the geometric mean forecast was {bias:.0%} of measured energy. "
        "Gramly uses this experimental forecast only for explicitly selected eight-GPU server profiles. Ordinary requests retain the default baseline."
    )
    add("")
    add("## Electricity at the server input")
    add("")
    add(
        "For each run the target is measured AC watts divided by aggregate generated tokens per second. "
        "The candidate excludes the target accelerator and all three vendors that supplied wall data from its throughput references. "
        "The last row uses measured target throughput to isolate power error and is scored separately from the forecasts."
    )
    add("")
    add(
        "| Method | Typical error | Geometric prediction / measurement | Underestimates | Worst error |"
    )
    add("|---|---:|---:|---:|---:|")

    def show(label, preds):
        e, b, n, m = score(p / t for p, t in zip(preds, measured, strict=True))
        add(f"| {label} | {e:.3f}× | {b:.3f} | {n}/{len(cases)} | {m:.2f}× |")

    show("Gramly default", shipped)
    show(
        "Gramly with assumed batch",
        [baseline(c, WORK[c.workload].batch) for c, _, _ in cases],
    )
    for label, opts in [
        ("Other devices’ throughput without scaling", dict(scaling="raw")),
        ("Memory bandwidth only", dict(scaling="bandwidth")),
        ("Peak compute only", dict(scaling="compute")),
        ("Candidate", {}),
        ("Candidate excluding the entire GPU generation", dict(unseen_generation=True)),
        ("Candidate excluding the target model too", dict(unseen_workload=True)),
    ]:
        show(label, [estimate(c, refs, **opts) for c, _, _ in cases])
    show("Conditional on measured throughput", [with_rate(c, t) for c, _, t in cases])
    add("")
    add(
        "Typical error is exp(mean absolute log ratio), so halving and doubling incur equal error. "
        "Each row of the test data has equal weight. Offline and Server share systems and workloads. "
        "These are descriptive results on nine configuration pairs, with no claim of statistical independence. "
        "Prior work already checked the power coefficients against the 12 MLPerf 5.x rows. "
        "The six earlier MaxQ cases also informed the design. This is a retrospective comparison."
    )
    add("")
    add(
        "| GPU | Workload | Mode | AC J/token | Default | Forecast | Forecast error | Predicted / actual output tokens/s |"
    )
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for (c, w, t), m, b, p in zip(cases, measured, shipped, candidate, strict=True):
        add(
            f"| {c.gpu} | {c.workload} | {c.mode} | {m:.4f} | {b:.4f} | {p:.4f} | {p / m - 1:+.1%} | {forecast(c, refs):,.0f} / {t:,.0f} |"
        )
    add("")
    add(
        "Peak compute scaling came close to the full candidate. These data therefore provide weak evidence for the extra memory terms. "
        "The larger gain comes from using comparable benchmark throughput. Missing queue load, precision-specific kernels and power throttling limit transfer."
    )
    add("")
    add("## New throughput test on B300")
    add("")
    add(
        "MLPerf 6.1 has no measured wall power. The following test checks only aggregate output speed. "
        "The B300 rows were excluded from calibration. Predictions were recorded before inspecting their actual speeds. "
        "The Llama 2 accuracy target changed from 99 to 99.9, and software and system configurations may differ."
    )
    add("")
    add(
        "| Workload | Mode | Submissions | Forecast tok/s | Median actual tok/s | Forecast error vs median | Reusing B200 speed, error vs median |"
    )
    add("|---|---|---:|---:|---:|---:|---:|")
    b200 = [r for r in refs if r.case.gpu == "b200"]
    observed = defaultdict(list)
    dell = []
    for g, w, m, v, platform, t in data["b300"]:
        c = Case(g, w, m)
        observed[c].append(t)
        if v == "Dell" and "XE9780 " in platform:
            dell.append((c, t))
    for c, rates in observed.items():
        pred = forecast(c, refs)
        mid = stats.median(rates)
        simple = forecast(c, b200, scaling="raw")
        add(
            f"| {c.workload} | {c.mode} | {len(rates)} | {pred:,.0f} | {mid:,.0f} | {pred / mid - 1:+.1%} | {simple / mid - 1:+.1%} |"
        )
    add("")
    add(
        "The exploratory last column reuses the median B200 speed across reference vendors without scaling. "
        "It was closer for three of four medians. Scaling up from peak hardware specifications is too optimistic here. "
        "Prefer independently measured throughput on the target system whenever possible."
    )
    add("")
    add("### Dell XE9780 with eight B300s")
    add("")
    for c, t in dell:
        add(
            f"- {c.workload} {c.mode} measured {t:,.1f} output tokens/s. The forecast exceeded that rate by {forecast(c, refs) / t - 1:.1%}. "
            f"Each kW of simultaneous AC load at that speed corresponds to {1e6 / (3600 * t):.4f} kWh per million output tokens."
        )
    add("")
    add(
        "Multiply by measured average kW only for a matched run. No electricity or carbon total is reported for this hardware. "
        "These high-load results do not describe an intermittent single-user workload."
    )
    add("")
    add("## How to reproduce the forecast")
    add("")
    add(
        f"Use {len(refs)} closed single-node eight-GPU throughput results from {len({r.vendor for r in refs})} submitters in MLPerf 5.0/5.1. "
        "Exclude power submissions, inferred results, errors, and all NVIDIA, Fujitsu and Lenovo submissions. "
        "Use the same workload and scenario on other accelerator variants. For the unseen-model stress test exclude all variants of the target checkpoint and pool the remaining workloads. "
        "For the generation stress test exclude all Hopper or all Blackwell devices as appropriate."
    )
    add("")
    add(
        "Estimate seconds per output token per GPU from the slower of decode compute and memory reads, plus prompt compute. "
        "Compute uses two operations per active parameter and token. Memory traffic includes amortised weight reads, expert coverage where relevant and a one-byte KV cache. "
        "Use nominal peak bandwidth and dense tensor throughput as proxies. Actual HBM traffic and arithmetic utilisation were unavailable. "
        "Divide eight by the per-GPU time to get an idealised node rate. Transfer the log ratio of measured to idealised rate using nested medians over systems within each vendor, then vendors, workloads and GPU variants. "
        "The comparison methods replace the idealised rate with one, bandwidth or compute peak, keeping the aggregation and power model fixed."
    )
    add("")
    add(
        "Divide estimated server watts by the transferred rate. Use the existing 1,200 W host base and 1.35 slope with eight boards at 86% of rated power, clipped to any MaxQ cap. "
        "The cap affects watts only. Clock throttling can reduce throughput too. The H100 NVL baseline uses the existing H100 proxy. "
        "Both forecasts assume the same representative prompts and completion lengths. The alternative Gramly baseline also uses the candidate batch assumptions."
    )
    add("")
    add("| Workload | Input | Output | Assumed batch |")
    add("|---|---:|---:|---:|")
    for name, x in WORK.items():
        add(f"| {name} | {x.prompt} | {x.output} | {x.batch} |")
    add("")
    add(
        "Changing assumptions for both reference and target nodes gives the following typical forecast errors."
    )
    add("")
    for key in ("batch", "prompt"):
        for scale in (0.5, 2.0):
            preds = [estimate(c, refs, **{key + "_scale": scale}) for c, _, _ in cases]
            factor = score(p / m for p, m in zip(preds, measured, strict=True))[0]
            add(f"- {key.capitalize()} × {scale:g} gives {factor:.3f}×.")
    add("")
    add("### Sources and scope")
    add("")
    add(
        "Use the [source snapshot](Throughput%20references.json) with SHA-256 hashes and rows ordered by GPU, workload, scenario, vendor, platform and tokens/s. "
        "Derived from MLCommons [v5.0](https://github.com/mlcommons/inference_results_v5.0/blob/main/summary_results.json), [v5.1](https://github.com/mlcommons/inference_results_v5.1/blob/main/summary_results.json) "
        "and [v6.1](https://github.com/mlcommons/inference_results_v6.1/blob/main/summary.csv) results. Compare against the [six MaxQ runs](Wall%20validation.md) and [12 AC results](../data/mlperf_power.json)."
    )
    add("")
    add(
        "Hardware inputs use NVIDIA [H100](https://www.nvidia.com/en-us/data-center/h100.html), [H200](https://www.nvidia.com/en-us/data-center/h200/), "
        "[HGX compute](https://www.nvidia.com/en-us/data-center/hgx/) and [bandwidth specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components). "
        "Precision is coupled to accelerator generation in this sample. No independent effect of precision can be inferred."
    )
    add("")
    add(
        "Run `python3 scripts/validate_candidate.py --check` offline. To verify the extraction, put the three linked summaries in one directory as "
        "`gramly-mlperf5.0.json`, `gramly-mlperf5.1.json` and `gramly-mlperf61.csv` and add `--sources DIR`."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.sources:
        data = extract(args.sources)
        if args.write:
            SNAP.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        elif data != json.loads(SNAP.read_text(encoding="utf-8")):
            sys.exit("Source files differ from the derived data")
    else:
        data = json.loads(SNAP.read_text(encoding="utf-8"))
    md = report(data)
    table = json.dumps(profiles(data), indent=2, sort_keys=True) + "\n"
    if args.write:
        PROFILES.write_text(table, encoding="utf-8")
        REPORT.write_text(md, encoding="utf-8")
    elif args.check:
        if PROFILES.read_text(encoding="utf-8") != table:
            sys.exit("Server profiles are stale")
        if REPORT.read_text(encoding="utf-8") != md:
            sys.exit("Candidate report is stale")
    else:
        print(md, end="")
