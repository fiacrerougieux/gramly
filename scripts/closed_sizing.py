"""Phase F. Offline sensitivity and measured GPU replay for unknown MoE routing."""

import argparse
import csv
import io
import json
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import token_carbon as tc
from scripts import architecture_study as phase_a

NOTES = ROOT / "research_notes/Closed model sizing"
TITLE = "Closed model GPU thresholds.md"
EXPERTS = (64, 128, 256, 512)


def estimates(total, active, bits, batch, prompt=500, output=500, seconds=7):
    """Return GPU and server Wh. Fractional capacity scales only GPU-count terms."""
    if not 0 < active < 0.99 * total:
        raise ValueError("Expected sparse model")

    def run(route=None):
        return tc.energy(
            total,
            active,
            output,
            seconds,
            quant_bits=bits,
            batch=batch,
            uncached_in_tokens=prompt,
            routing=route,
        )

    base = run()
    capacity = max(1, tc.MEM_OVERHEAD * total * bits / (8 * tc.GPU_MEM_GB))
    share = capacity / base.gpus
    # context_decode_mult = (base decode + additive KV) / base decode.
    removed = (1 - share) * base.decode_wh / base.context_decode_mult
    host = base.server_wh - tc.SERVER_GPU_SLOPE * base.gpu_wh
    gpu = base.gpu_wh - removed
    values = {
        "legacy": (base.gpu_wh, base.server_wh),
        "capacity": (gpu, tc.SERVER_GPU_SLOPE * gpu + host * share),
    }
    for experts in EXPERTS:
        # A non-negative shared component requires active/total >= K/E.
        if active * experts >= 8 * total:
            e = run((experts, 8, 1.0, 1.0))
            values[f"E{experts}"] = (e.gpu_wh, e.server_wh)
    return base.gpus, values


def replay():
    source = phase_a.INPUTS[0]
    if phase_a.digest(source) != phase_a.load(phase_a.BASE)["inputs"][source]:
        raise ValueError("ML.ENERGY differs from Phase A")
    sample = []
    for r in phase_a.eligible(phase_a.load(source)["rows"]):
        if r["is_dense"]:
            continue
        bits = tc.QUANT_TO_BITS[r["precision"]]
        _, values = estimates(
            r["total_params_b"],
            r["active_params_b"],
            bits,
            r["max_num_seqs"],
            300,
            400,
            0,
        )
        scale = 3600 / 400 * tc._hw_mult(r["gpu_model"].lower(), True, bits)[1]
        ratios = {
            k: gpu * scale / r["energy_per_token_joules"]
            for k, (gpu, _) in values.items()
        }
        sample.append((phase_a.publisher(r), ratios))
    publishers = sorted({p for p, _ in sample})
    results = []
    for method in ("legacy", "capacity", *(f"E{e}" for e in EXPERTS)):
        for group in ["all", *publishers]:
            rows = [r for p, r in sample if group in ("all", p)]
            ratios = [r[method] for r in rows if method in r]
            if not ratios:
                continue
            errors = [max(x, 1 / x) for x in ratios]
            results.append(
                dict(
                    method=method,
                    publisher=group,
                    n=len(errors),
                    eligible=len(rows),
                    median=stats.median(errors),
                    bias=stats.geometric_mean(ratios),
                    wins=sum(
                        max(x, 1 / x) < max(r["legacy"], 1 / r["legacy"])
                        for r in rows
                        if (x := r.get(method)) is not None
                    ),
                )
            )
    return results


def scenarios():
    tiers = phase_a.load("data/closed_model_sizes.json")["tiers"]
    for tier, sizes in tiers.items():
        for level in ("low", "mid", "high"):
            total, active = sizes[level]
            for bits in (8, 16):
                for batch in (8, 64, 256):
                    gpus, values = estimates(total, active, bits, batch)
                    row = dict(
                        tier=tier,
                        level=level,
                        total_b=total,
                        active_b=active,
                        bits=bits,
                        batch=batch,
                        gpus=gpus,
                    )
                    for name in ("legacy", "capacity", *(f"E{e}" for e in EXPERTS)):
                        for i, scope in enumerate(("gpu", "server")):
                            row[f"{name}_{scope}_wh"] = (
                                round(values[name][i], 8) if name in values else None
                            )
                    yield row


def thresholds():
    for bits in (8, 16):
        for count in (8, 16, 32, 64, 128):
            total = count * tc.GPU_MEM_GB * 8 / (tc.MEM_OVERHEAD * bits)
            if not 400 < total < 8000:
                continue
            left, right = [
                estimates(total * (1 + d), 80, bits, 64) for d in (-1e-7, 1e-7)
            ]
            yield dict(
                bits=bits,
                total_b=total,
                before=left[0],
                after=right[0],
                **{
                    k: right[1][k][1] / v[1]
                    for k, v in left[1].items()
                    if k in right[1]
                },
            )


def report(scores, sweep, jumps):
    mids = [
        r for r in sweep if r["level"] == "mid" and r["bits"] == 8 and r["batch"] == 64
    ]
    invalid = [
        r["tier"] + " " + r["level"]
        for r in sweep
        if r["bits"] == 8 and r["batch"] == 64 and r["E256_gpu_wh"] is None
    ]
    lines = [
        """# Phase F closed-model GPU thresholds

Keep the production fallback pending independent validation. Continuous estimates remove a
rounding effect. Replacing the rounded count with fractional capacity worsens median
GPU error and underprediction. E256 improves pooled error and bias but worsens the
Meta median. Qwen supplies most runs. E512 has the lowest full-sample median and
underpredicts on aggregate. Neither result validates a proprietary architecture or
whole-server accuracy.

## Measured GPU energy per output token

Phase A ML.ENERGY v3 mask, sparse models only, H100 and B200 chat runs without flagged
artefacts. Use the same 300 input and 400 output token proxy, recorded precision, maximum
sequences as batch and hardware multiplier as the Phase A legacy control. Hide expert
routing and device count, retain known sizes. No new fitting. Runs share models and
publishers, and existing calibration can overlap this retrospective sample.

Median is the median of max(predicted/measured, measured/predicted). Bias is the
geometric mean predicted/measured. Wins count strictly lower errors than legacy on
paired rows. Compare aggregate medians only for methods covering the full sample.

| Method | Publisher | Runs | Median | Bias | Wins |
|---|---|---:|---:|---:|---:|"""
    ]
    for r in scores:
        lines.append(
            "| {method} | {publisher} | {n}/{eligible} | {median:.3f}× | {bias:.3f}× | {wins} |".format(
                **r
            )
        )
    lines.append("""
## Server Wh immediately across each boundary

At 80B active, vary total parameters from 400B to 8000B. Probe ±0.00001% around each
power-of-two capacity limit. All server scenarios use the H100 energy kernel with
500 input and 500 output tokens, seven assumed generation seconds and batch 64 unless
specified. Excludes fleet adjustments, PUE and embodied impacts. The same threshold
can correspond to different device counts at different precisions.

| Bits | Total B | GPUs | Legacy ratio | Capacity ratio | E256 ratio | E512 ratio |
|---|---:|---:|---:|---:|---:|---:|""")
    for j in jumps:
        route = f"{j['E256']:.6f}" if "E256" in j else "infeasible"
        lines.append(
            "| {bits} | {total_b:.2f} | {before} to {after} | {legacy:.3f} | {capacity:.6f} | ".format(
                **j
            )
            + route
            + f" | {j['E512']:.6f} |"
        )
    lines.append(
        """
Capacity replaces rounded GPU count in base decode and host time with continuous
weight memory divided by 80 GB (1.2 overhead, minimum one GPU). Prefill and KV remain
unchanged. This isolates rounding and can understate actual provisioning. E methods
use the calibrated routed branch with top-8 and the indicated number of experts.
They change both decode and server conversion. They require active/total ≥ 8/E
to avoid negative shared weights. Missing entries are infeasible. E256 excludes """
        + ", ".join(invalid)
        + """.

## Closed tier midpoints at 8 bits

These are assumed sizes. The ratios compare server Wh against legacy within each row.
No proprietary measurement establishes the sign of the error.

| Tier | Total / active B | Legacy Wh | Capacity / legacy | E256 / legacy |
|---|---:|---:|---:|---:|"""
    )
    for r in mids:
        base = r["legacy_server_wh"]
        lines.append(
            "| {tier} | {total_b} / {active_b} | {legacy_server_wh:.4f} | ".format(**r)
            + f"{r['capacity_server_wh'] / base:.3f} | {r['E256_server_wh'] / base:.3f} |"
        )
    lines.append("""
Rebuild with `python3 scripts/no_network.py -- python3 scripts/closed_sizing.py --write`.
See the [sizing investigation](../research_notes/Closed%20model%20sizing/closed_model_sizing_investigation.md)
and [scenario CSV](../research_notes/Closed%20model%20sizing/phase_f.csv) for low, mid and high
pairs at batches 8, 64 and 256 with 8 and 16 bits. Next collect matched deployment,
routing, occupancy, GPU and AC readings on unseen workloads on both sides of the limits.
""")
    return "\n".join(lines)


def artifacts():
    scores, sweep, jumps = replay(), list(scenarios()), list(thresholds())
    md = report(scores, sweep, jumps)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(sweep[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sweep)
    # Avoid encoding platform-specific last bits from libm in the replay.
    for row in scores + jumps:
        for key, value in row.items():
            if isinstance(value, float):
                row[key] = round(value, 9)
    data = dict(scores=scores, thresholds=jumps, scenarios=sweep)
    return {
        ROOT / "reports" / TITLE: md,
        NOTES / TITLE: md.replace("../research_notes/Closed%20model%20sizing/", "./"),
        NOTES / "phase_f.csv": buf.getvalue(),
        NOTES / "phase_f.json": json.dumps(data, indent=2) + "\n",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, content in artifacts().items():
        if args.write:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {path}")
