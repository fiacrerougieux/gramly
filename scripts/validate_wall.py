"""Audit measured AC energy in six MLCommons MaxQ runs. Offline by default."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc

SNAP = ROOT / "reports/Wall measurements.json"
REPORT = ROOT / "reports/Wall validation.md"
# Version, commit, system folder, workload, chip, power limit and configured
# batch limits (Offline and Server). Transcribed from the linked MaxQ classes.
RUNS = [
    (
        "4.0",
        "343c3d2cb03f2ae02b1023a44e4a45ba4b8422ef",
        "DGX-H100_H100-SXM-80GBx8_TRT_MaxQ",
        "llama2-70b-99.9",
        "h100",
        450,
        (896, 1024),
    ),
    (
        "4.1",
        "198fc46799b3328b36ee4bcbdebfa2db5a8e6183",
        "H200-SXM-141GBx8_TRT_MaxQ",
        "llama2-70b-99",
        "h200",
        500,
        (806, 896),
    ),
    (
        "4.1",
        "198fc46799b3328b36ee4bcbdebfa2db5a8e6183",
        "H200-SXM-141GBx8_TRT_MaxQ",
        "mixtral-8x7b",
        "h200",
        500,
        (3072, 1200),
    ),
]
MODES = ("Offline", "Server")
FILES = ("mlperf_log_detail.txt", "mlperf_log_summary.txt", "spl.txt")


def timestamp(value):
    return datetime.strptime(value, "%m-%d-%Y %H:%M:%S.%f")


def meter_window(text, start, end, total_only=False):
    """Mean watts inside [start, end). Set total_only for older logs without per-channel readings."""
    samples = []
    for fields in csv.reader(text.splitlines()):
        if not fields:
            continue
        if len(fields) < 4 or fields[0] != "Time" or fields[2] != "Watts":
            raise ValueError("Unexpected SPL format")
        time = timestamp(fields[1])
        if start <= time < end:
            power = float(fields[3])
            if not (math.isfinite(power) and power > 0):
                raise ValueError("Invalid meter reading")
            # Combined reading is already the sum. Never add channels to it.
            channels = []
            for i in range(4, len(fields)):
                if fields[i] != "Watts":
                    continue
                if i + 1 == len(fields):
                    raise ValueError("Missing channel reading")
                channel = float(fields[i + 1])
                if not math.isfinite(channel) or channel < 0:
                    raise ValueError("Invalid channel reading")
                channels.append(channel)
            if not channels and not total_only:
                raise ValueError("Missing power channels")
            if channels and not math.isclose(sum(channels), power, abs_tol=0.5):
                raise ValueError("Channel sum differs from total")
            samples.append((time, power))
    if (
        not samples
        or (samples[0][0] - start).total_seconds() > 1.1
        or (end - samples[-1][0]).total_seconds() > 1.1
    ):
        raise ValueError("Incomplete power window")
    if any(
        not 0.9 <= (y[0] - x[0]).total_seconds() <= 1.1
        for x, y in zip(samples, samples[1:])
    ):
        raise ValueError("Discontinuous meter readings")
    return len(samples), statistics.mean(p for _, p in samples)


def checked_window(detail, summary, spl, *, total_only=False):
    """Use one validated timing window and run verdict for both MLPerf suites."""
    verdicts = {v.strip() for v in re.findall(r"^[ \t]*Result is[ \t]*:(.*)$", summary, re.M)}
    if verdicts != {"VALID"}:
        raise ValueError("Invalid benchmark run")
    markers = {}
    for line in detail.splitlines():
        if line.startswith(":::MLLOG ") and '"power_' in line:
            item = json.loads(line[9:])
            if not isinstance(item, dict):
                raise ValueError("Invalid power timing marker")
            key = item.get("key")
            if key in ("power_begin", "power_end"):
                if key in markers:
                    raise ValueError("Repeated timing marker")
                if not isinstance(item.get("value"), str):
                    raise ValueError("Missing power timestamp")
                markers[key] = item["value"]
    if markers.keys() != {"power_begin", "power_end"}:
        raise ValueError("Missing power timing marker")
    start, end = timestamp(markers["power_begin"]), timestamp(markers["power_end"])
    if end <= start:
        raise ValueError("Empty or reversed power window")
    n, watts = meter_window(spl, start, end, total_only=total_only)
    mean_w = round(watts, 5)
    if mean_w <= 0:
        raise ValueError("Power rounds to zero")
    return markers, n, mean_w


def positive_metric(summary, label):
    """Accept repeated identical values. Never skip a malformed or conflicting duplicate."""
    matches = re.findall(r"^[ \t]*" + re.escape(label) + r"[ \t]*:(.*)$", summary, re.M)
    values = {float(value) for value in matches}
    if len(values) != 1:
        raise ValueError("Missing or inconsistent " + label)
    value = values.pop()
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid " + label)
    return value


def rate(summary, mode, unit):
    if mode not in MODES:
        raise ValueError(f"Unsupported throughput scenario: {mode}")
    label = "Completed " + unit if mode == "Server" else unit.capitalize()
    return positive_metric(summary, label + " per second")


def measure(detail, summary, spl, mode):
    markers, n, watts = checked_window(detail, summary, spl)
    return dict(
        **markers,
        samples=n,
        mean_w=watts,
        tokens_s=rate(summary, mode, "tokens"),
        requests_s=rate(summary, mode, "samples"),
    )


def extract(folder, download):
    rows = []
    for ver, sha, system, model, gpu, cap, batches in RUNS:
        base = f"https://raw.githubusercontent.com/mlcommons/inference_results_v{ver}/{sha}/closed/NVIDIA"
        for mode, batch in zip(MODES, batches):
            url = f"{base}/results/{system}/{model}/{mode}/performance/run_1"
            logs = []
            digests = {}
            for name in FILES:
                path = folder / f"{ver}-{model}-{mode}-{name}"
                if download and not path.exists():
                    import urllib.request

                    with urllib.request.urlopen(
                        url + "/" + name, timeout=45
                    ) as response:
                        path.write_bytes(response.read())
                blob = path.read_bytes()
                digests[name] = hashlib.sha256(blob).hexdigest()
                logs.append(blob.decode())
            family = model.split("-99")[0]
            rows.append(
                dict(
                    version=ver,
                    model=family,
                    gpu=gpu,
                    scenario=mode,
                    cap_w=cap,
                    configured_batch=batch,
                    source=url,
                    sha256=digests,
                    config=f"{base}/configs/{family}/{mode}/__init__.py",
                    **measure(*logs, mode),
                )
            )
    return rows


def node_power(row, capped):
    draw = (
        tc.PROVIDER_HARDWARE["hardware"][row["gpu"]]["tdp_w"]
        * tc.GPU_LOAD_FRACTION_BAND[1]
    )
    if capped:
        draw = min(draw, row["cap_w"])
    return tc.SERVER_NON_GPU_W + 8 * tc.SERVER_GPU_SLOPE * draw


WORKLOADS = {
    "llama2-70b": ("meta-llama/llama-2-70b", 70.0, 70.0),
    "mixtral-8x7b": ("mistralai/mixtral-8x7b-instruct", 46.7, 12.9),
}


def midpoint_floor(row):
    """Bound follows from the two max(0.85 * base_dec_j, ...) branches in energy()."""
    _, total, active = WORKLOADS[row["model"]]
    moe = active < total
    scale = tc.KAPPA_MOE_GPU if moe else 1.0
    hw = tc._hw_mult(row["gpu"], moe, 8)[1]
    return 0.85 * tc.DENSE_C_J_PER_B_TOK_H100 * active * scale * tc.IT_TO_GPU_RATIO * hw


def predict(row, prompt=500, batch=None):
    model, p, a = WORKLOADS[row["model"]]
    out = round(row["tokens_s"] / row["requests_s"])
    ls, _ = tc.model_context_profile(model, p, a)
    seconds = tc._pred_duration_s(a, out, prompt, 0, 8, ls)
    pred = tc.estimate_it_energy(
        model,
        None,
        p,
        a,
        out,
        prompt,
        0,
        seconds,
        8,
        "user",
        False,
        hardware=row["gpu"],
        apply_idle=False,
        batch=batch,
    )
    return tuple(pred["it_wh_" + q] * 3600 / out for q in ("low", "mid", "high"))


def report(rows):
    lines = ["# Gramly against whole-server electricity measurements", ""]
    add = lines.append
    measured = [r["mean_w"] / r["tokens_s"] for r in rows]
    bands = [predict(r) for r in rows]
    ratios = [p[1] / m for p, m in zip(bands, measured)]
    hits = sum(p[0] <= m <= p[2] for p, m in zip(bands, measured))
    add(
        f"On six power-limited eight-GPU runs, the estimate before fleet idle was **{min(ratios):.2f}–{max(ratios):.2f} times** measured AC joules per output token. "
        f"The reported energy range contained **{hits}/{len(rows)}** measurements. "
        "These are optimised benchmark systems. Applying a single correction to interactive use would go beyond the evidence."
    )
    add("")
    add("## What the meters recorded")
    add("")
    add(
        "| Configuration | Mode | Samples | AC W | Output tokens/s | J/output token | Wh/request |"
    )
    add("|---|---|---:|---:|---:|---:|---:|")

    def name(r):
        return r["gpu"].upper() + " " + r["model"]

    for r, m in zip(rows, measured):
        add(
            f"| {name(r)} | {r['scenario']} | {r['samples']} | {r['mean_w']:.1f} | {r['tokens_s']:,.1f} | {m:.4f} | {r['mean_w'] / r['requests_s'] / 3600:.4f} |"
        )
    add("")
    add(
        "Use the total AC channel within each LoadGen power window, checking it against the channel sum and checking one-second sample spacing. "
        "Divide mean watts by measured output throughput, using completed throughput for Server. Wh/request uses completed samples per second. "
        "Requests differ in length and difficulty. Neither metric measures successful work or facility cooling."
    )
    add("")
    add("## Does the power limit explain the discrepancy?")
    add("")
    add("| Configuration | Mode | Cap W/GPU | Reference W | Capped W | Capped error |")
    add("|---|---|---:|---:|---:|---:|")
    for r in rows:
        w = node_power(r, True)
        add(
            f"| {name(r)} | {r['scenario']} | {r['cap_w']} | {node_power(r, False):.0f} | {w:.0f} | {w / r['mean_w'] - 1:+.1%} |"
        )
    add("")
    add(
        "The standalone server-power check uses the existing host base plus eight times the GPU slope times 86% of rated board power. "
        "The alternative clips expected GPU draw at the published limit. This assumes the cap binds. "
        "Actual GPU draw is unavailable. This is a diagnostic using the server coefficients, separate from the per-token calculation below."
    )
    add("")
    add("## How far are the current energy estimates from the meter?")
    add("")
    add(
        "| Configuration | Mode | Measured J/token | Default low / mid / high | Mid ÷ measured | Mid at 256 | Configured limit | Mid at limit |"
    )
    add("|---|---|---:|---|---:|---:|---:|---:|")
    sensitivity = []
    for r, m, band, ratio in zip(rows, measured, bands, ratios):
        b = r["configured_batch"]
        add(
            f"| {name(r)} | {r['scenario']} | {m:.3f} | "
            + " / ".join(f"{x:.3f}" for x in band)
            + f" | {ratio:.2f}× | {predict(r, batch=256)[1]:.3f} | {b} | {predict(r, batch=b)[1]:.3f} |"
        )
        sensitivity.append(
            min(
                predict(r, i, batch)[1] / m
                for i in (0, 256, 500, 1024)
                for batch in (None, 256, b)
            )
        )
    add("")
    add(
        "Run the current estimate_it_energy function without refitting, idle uplift, cache reuse or PUE. "
        "Use FP8, the reported hardware, a 70B dense proxy for Llama 2 and Gramly’s Mixtral routing model. "
        "Use mean generated length inferred from the two throughput metrics, rounded to whole tokens. "
        "The primary input length is a 500-token assumption. Configured batch limits are upper settings. The actual active batch is unknown."
    )
    add("")
    add(
        f"Across 0, 256, 500 and 1,024 assumed input tokens and the three batch choices per run, the smallest midpoint-to-meter ratio was **{min(sensitivity):.2f}×**. "
        "Zero input is an artificial stress case. These scenarios have no assigned probabilities."
    )
    add("")
    add("## Can a larger batch alone close the gap?")
    add("")
    add(
        "The current midpoint has a mathematical lower bound. Even if the cost of reading weights per token tends to zero and prompt processing is free, the compute term remains. "
        "The context adjustment retains at least 85% of base decode energy. Multiply 0.85 by the H100 compute coefficient, active billions of parameters, the MoE scale where applicable, the IT/GPU ratio and the hardware midpoint. "
        "This bounds the current parametric midpoint with speculation and idle uplift off. It is neither a physical limit nor the lower end of the reported uncertainty range."
    )
    add("")
    add(
        "| Configuration | Minimum possible midpoint J/token | Highest measured J/token | Floor ÷ highest measured |"
    )
    add("|---|---:|---:|---:|")
    for group in sorted({name(r) for r in rows}):
        pairs = [(r, m) for r, m in zip(rows, measured) if name(r) == group]
        floor = midpoint_floor(pairs[0][0])
        peak = max(m for _, m in pairs)
        add(f"| {group} | {floor:.4f} | {peak:.4f} | {floor / peak:.2f}× |")
    add("")
    add(
        "All three floors exceed both observations in their group. Batch size alone cannot bring these midpoints into agreement. Test the fixed compute term and its dependence on precision, runtime and hardware in a separate dataset before changing it."
    )
    add("")
    add("## Interpretation and provenance")
    add("")
    add(
        "The hardware limit matters for watts. Accurate J/token also requires throughput at the observed operating point. "
        "The logs cannot isolate errors due to throughput, active batch, host overhead, precision or runtime. "
        "Collect synchronised GPU counters, AC power, scheduler activity and actual token lengths before recalibrating. "
        "Do not extrapolate these results to B300 or derive a causal difference between GPU generations."
    )
    add("")
    add(
        "The four Llama results revisit earlier project research notes. The two Mixtral runs extend that comparison. "
        "Each pair shares a platform and workload. Treat these as case studies, with no independent replications. "
        "The results are local calculations from MLCommons Inference Power submissions. No model coefficients changed."
    )
    add("")
    for r in rows:
        add(
            f"- {name(r)} {r['scenario']} [meter]({r['source']}/spl.txt), [timing]({r['source']}/mlperf_log_detail.txt), [throughput]({r['source']}/mlperf_log_summary.txt), [configuration]({r['config']})"
        )
    add("")
    add(
        "The [derived snapshot](Wall%20measurements.json) includes file hashes and pinned commits. "
        "Run `python3 scripts/validate_wall.py --check` offline or add `--logs DIR --download` to verify the raw files in a fresh directory."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--download", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.download and args.logs is None:
        parser.error("--download requires --logs")
    if args.logs:
        args.logs.mkdir(exist_ok=True, parents=True)
        data = extract(args.logs, args.download)
        if args.write:
            SNAP.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        elif data != json.loads(SNAP.read_text(encoding="utf-8")):
            sys.exit("Raw runs differ from the pinned measurement snapshot")
    else:
        data = json.loads(SNAP.read_text(encoding="utf-8"))
    md = report(data)
    if args.write:
        REPORT.write_text(md, encoding="utf-8")
    elif args.check:
        if REPORT.read_text(encoding="utf-8") != md:
            sys.exit("Wall validation report is stale")
    else:
        print(md, end="")
