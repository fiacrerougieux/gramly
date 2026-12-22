"""Phase E evidence review. Recompute physical comparisons and read C/D study exports."""

import argparse
import csv
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import (
    architecture_study as arch,
    batch_study as batch,
    routing_study,
    task_study,
)

NOTES = ROOT / "research_notes/Promotion review"
REPORT = ROOT / "reports/Promotion review.md"


def comparisons(results):
    """Compare like-for-like metrics only. Missing evidence cannot clear a criterion."""
    rows = []
    for dataset in ("dense", "pooled"):
        group = results[dataset]
        base = group["fixed"]
        for name, v in group.items():
            if name == "fixed":
                continue
            if v["n"] != base["n"] or v["folds"].keys() != base["folds"].keys():
                raise ValueError("Mismatched evaluation sets")
            rows.append(
                dict(
                    sample=dataset,
                    fit=name,
                    median_delta=v["median_factor"] - base["median_factor"],
                    bias_delta=abs(v["bias"] - 1) - abs(base["bias"] - 1),
                    worst_delta=v["worst"] - base["worst"],
                    hits_delta=v["hits"] - base["hits"],
                    width_delta=v["width"] - base["width"],
                    gpu_regret_delta=v["hardware"]["regret"]
                    - base["hardware"]["regret"],
                )
            )
    return rows


def review():
    a = arch.study()
    b = batch.study()
    t = arch.load(task_study.NOTES / "results.json")
    r = arch.load(routing_study.NOTES / "results.json")
    if (
        t["sha256"] != arch.digest(task_study.ps.DATA_PATH)
        or r["audit"]
        != arch.load(routing_study.audit.DEFAULT_MANIFEST)["result_digest"]
    ):
        raise ValueError("Study inputs changed. Replay task and routing studies first.")
    rows = comparisons(b)
    masks = a["mask"]
    timing = b["timing"]
    tasks = list(t["singles"].values())
    routes = list(r["models"].values())
    lines = [
        f"""# Phase E production review

**Hold all experimental changes to default estimates and routing.** The strongest next test is to measure occupied device time and phase energy on the same requests as whole-server AC power. This would test the timing proxy, the proposed prefill split and the unexplained wall discrepancy together.

This review covers the Phase A–D experiments. Earlier corrections to closed-model size accounting, Gemini assumptions, reporting and grid labels have separate regression tests. They supply no independent evidence for a new physical coefficient. The [evidence audit](../research/benchmarks/evidence-review.md) structurally checked {a["inventories"]["n"]} records. Independent verification of every citation remains open.

## Which candidates are ready?

| Candidate | Evidence and decision | Evidence needed to reconsider |
|---|---|---|
| Closed-model fallback | Retain the existing path. On open-weight proxies, hidden architecture scores {masks["E"]["median"]:.2f}× median error with GPU count and {masks["no count"]["median"]:.2f}× without it. | Independent proprietary measurements with matched deployment information. |
| Server correction | Do not divide by {statistics.geometric_mean(x["ratio"] for x in a["wall"]):.2f}. The {statistics.geometric_mean(x["residual"] for x in a["wall"]):.2f}× residual is defined by subtraction in log space. | Paired cap and batch interventions with recorded occupancy, accelerator draw and outlet power. |
| Hardware and precision | Retain current scaling. The dense fits worsen bias. Both pooled interactions together worsen each architecture subgroup median. | New publishers on unseen devices and matched precision pairs. |
| Dense prefill | Keep the energy-conserving reallocation experimental. A fixed total cannot establish attribution accuracy. | Separate prefill and decode measurements with cache state. |
| Embodied allocation | Test further. The batch-aware timing fit scores {timing["fixed"]["median_factor"]:.3f}× against a decode proxy versus {timing["bound"]["median_factor"]:.3f}× for a conservative bound. | Measured occupied device seconds per completed request, including prefill and idle allocation. |
| Retry and escalation | Keep total cost divided by resolutions. No extra universal retry multiplier. The {len(t["cascades"])} cascades assume perfect verification. | Paired outcomes with actual retry context and verifier cost. |
| Compaction and reasoning | No automatic trigger. {sum(x["paid"] for x in tasks):,} of {sum(x["compact_tasks"] for x in tasks):,} eligible compactions repay their cost. Shorter reasoning assumes fixed quality. | Randomised task trials with actual cache misses, turn counts and resolutions. |
| Routing and portfolios | Retain the existing score and threshold. {sum(x["endpoints"][0]["p_best"] < 0.85 for x in routes)}/{len(routes)} high picks fall below 85% jointly under assumed dependence. | Paired endpoint measurements, out-of-sample calibration, price and latency constraints, and realised regret. |

## Physical promotion criteria

Deltas compare each fit with its own fixed control. Lower values favour the candidate except for coverage hits. Bias distance is the absolute distance of geometric predicted/measured bias from one. Worst uses the largest publisher median error. Regret is GPU J per output token on matched pairs. The dense control replays frozen v1. The pooled control is masking model B.

| Sample | Fit | Median error Δ | Bias distance Δ | Worst Δ | Hits Δ | Width Δ | GPU regret Δ |
|---|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for x in rows:
        lines.append(
            f"| {x['sample']} | {x['fit']} | {x['median_delta']:+.4f} | {x['bias_delta']:+.4f} | {x['worst_delta']:+.4f} | {x['hits_delta']:+d} | {x['width_delta']:+.3f} | {x['gpu_regret_delta']:+.5f} |"
        )
    lines.append("""
**Coverage and width.** The dense combined fit narrows intervals while losing four hits. No independent acceptance margin for that trade-off was specified. The pooled control and candidates reuse the same four publishers. Small improvements cannot establish generalisation.

**Unseen hardware.** Withhold the device and publisher together. Device slopes cannot be identified with one device left. Adding the precision slope changes median error as follows.
""")
    for gpu, v in b["transfer"].items():
        lines.append(
            f"- {gpu} moves from {v['fixed']['median_factor']:.4f}× to {v['precision']['median_factor']:.4f}×."
        )
    lines.append("""
**Routing and browser parity.** Matched GPU pairs do not establish endpoint decision quality. The joint simulator preserves midpoint expectations by construction. No candidate has both demonstrated routing non-regression and a parity-tested browser implementation. Existing calculator parity covers shipped paths only.

## Reproduction

Run each command through `python3 scripts/no_network.py -- python3 scripts/<name>.py --check`. Run `architecture_study`, `batch_study`, `task_study` and `routing_study` before `promotion_review`. The review refits the first two and reads the latter two exports. Use `--write` to regenerate the review and its comparison inventory.

See [architecture and wall](Architecture%20masking.md), [batch scaling](Batch%20scaling.md), [task efficiency](Task%20efficiency.md) and [joint routing](Joint%20routing.md).
""")
    return "\n".join(lines), rows


def artifacts():
    text, rows = review()
    inventory = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 10))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(inventory[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(inventory)
    copy = (
        text.replace("](../research/", "](../../research/")
        .replace("](Architecture", "](../../reports/Architecture")
        .replace("](Batch", "](../../reports/Batch")
        .replace("](Task", "](../../reports/Task")
        .replace("](Joint", "](../../reports/Joint")
    )
    return {
        REPORT: text,
        NOTES / REPORT.name: copy,
        NOTES / "comparisons.csv": buf.getvalue(),
        NOTES / "comparisons.json": json.dumps(inventory, indent=2) + "\n",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = artifacts()
    if args.write:
        NOTES.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            path.write_text(content, encoding="utf-8")
    elif args.check:
        for path, content in files.items():
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Review differs at {path}")
    else:
        print(files[REPORT], end="")
