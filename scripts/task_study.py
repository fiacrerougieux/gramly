"""Offline task-level counterfactuals on shared SWE-bench Verified trajectories."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import pareto_study as ps

REPORT = ROOT / "reports/Task efficiency.md"
NOTES = ROOT / "research_notes/Task efficiency"
DIGEST = "1d127de41d4015e2424a542b10de0c59c57493cf359ad93d9f461f531afc16f7"
GRID = float(ps.tc.ANNUAL_INTENSITY["US-MIDA-PJM"]["intensity"])


def grams(spec, turns):
    wh = ps._turn_it_wh(
        spec, turns, hardware="H200", provider=None, quant_bits=spec["default_quant"]
    )[1]
    return wh * ps.STD_PUE * GRID / 1000


def per_success(total, solved):
    return total / solved if solved else None


def policy(first, second=None):
    if second is not None and first.keys() != second.keys():
        raise ValueError("Unpaired tasks")
    solved = rescued = retries = 0
    total = failed = extra = 0.0
    for key, (ok, cost) in first.items():
        total += cost
        solved += ok
        if not ok:
            failed += cost
            if second is not None:
                success, charge = second[key]
                retries += 1
                extra += charge
                rescued += success
                if not success:
                    failed += charge
    total += extra
    solved += rescued
    return dict(
        tasks=len(first),
        solved=solved,
        attempts=len(first) + retries,
        failed_g=failed,
        total_g=total,
        g_per_solved=per_success(total, solved),
        rescued=rescued,
        extra_g=extra,
        g_per_rescue=per_success(extra, rescued),
    )


def retry(row, recovery):
    """One retry on each failure, with original conditional mean costs."""
    if not 0 <= recovery <= 1:
        raise ValueError("Invalid recovery probability")
    n, s = row["tasks"], row["solved"]
    if s == n or not s:
        return row["g_per_solved"]
    success = (row["total_g"] - row["failed_g"]) / s
    failure = row["failed_g"] / (n - s)
    charge = (n - s) * (recovery * success + (1 - recovery) * failure)
    return (row["total_g"] + charge) / (s + (n - s) * recovery)


def compact(turns, cost, threshold=16384, summary=512):
    """One summary call, then a cold first prompt and adjusted subsequent cache hits."""
    start = next((i for i, t in enumerate(turns) if t[0] >= threshold), None)
    if start is None:
        return None
    prompt, cached, *_ = turns[start]
    removed = prompt // 2 - summary
    if removed <= 0:
        raise ValueError("Summary must shorten context")
    fee = cost([prompt, cached, summary, 0])
    net = -fee
    last_loss = 0
    steps = 0
    for p, c, o, r in turns[start:]:
        if p < prompt:
            break
        warm = [p - removed, max(0, c - removed), o, r]
        if steps == 0:
            cold = [p - removed, 0, o, r]
            penalty = cost(cold) - cost(warm)
            net += cost([p, c, o, r]) - cost(cold)
        else:
            net += cost([p, c, o, r]) - cost(warm)
        steps += 1
        if net < 0:
            last_loss = steps
    return dict(
        steps=steps,
        summary_g=fee,
        invalidation_g=penalty,
        saved_g=net,
        payback=last_loss + 1 if last_loss < steps else None,
    )


def half_reasoning(turns):
    return [[p, c, o - r // 2, r - r // 2] for p, c, o, r in turns]


def replay(spec, instances):
    runs = {}
    inferred = reasoning = 0.0
    observed = reason_tokens = 0
    events = []

    def cost(turn):
        return grams(spec, [turn])

    for key, v in instances.items():
        turns = v["turns"]
        if any(not (0 <= c <= p and 0 <= r <= o) for p, c, o, r in turns):
            raise ValueError("Invalid token accounting")
        base = grams(spec, turns)
        runs[key] = (v["resolved"], base)
        if v["has_cache_telemetry"]:
            observed += 1
            inferred += base
            event = compact(turns, cost)
            if event:
                events.append(event)
        else:
            inferred += grams(spec, ps._infer_prefix_cache_turns(turns))
        tokens = sum(t[3] for t in turns)
        reason_tokens += tokens
        reasoning += grams(spec, half_reasoning(turns)) if tokens else base
    row = policy(runs)
    paybacks = [e["payback"] for e in events if e["payback"] is not None]
    row.update(
        cache_tasks=observed,
        inferred_g_per_solved=per_success(inferred, row["solved"]),
        half_reasoning_g=reasoning if reason_tokens else None,
        compact_tasks=len(events),
        paid=len(paybacks),
        median_payback=st.median(paybacks) if paybacks else None,
        **{
            k: sum(e[k] for e in events)
            for k in ("summary_g", "invalidation_g", "saved_g")
        },
    )
    row["retry"] = {str(q): retry(row, q) for q in (0, 0.25, 0.5, 1)}
    return runs, row


def study():
    if hashlib.sha256(ps.DATA_PATH.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("SWE-bench snapshot changed")
    data = ps.load_dataset()
    ids = set(data["sample_ids"])
    if len(ids) != 500:
        raise ValueError("Expected 500 tasks")
    runs = {}
    singles = {}
    for spec in ps.MODEL_SPECS:
        if spec["open_weight"]:
            key = spec["key"]
            instances = data["models"][key]["instances"]
            if ids != instances.keys():
                raise ValueError("Unpaired tasks")
            runs[key], singles[key] = replay(spec, instances)
    cascades = {
        f"{a} -> {b}": policy(runs[a], runs[b])
        for a, b in itertools.permutations(runs, 2)
    }
    return dict(
        sha256=DIGEST,
        grid_g_kwh=GRID,
        pue=ps.STD_PUE,
        singles=singles,
        cascades=cascades,
    )


def best(rows, floor):
    eligible = [
        (k, v)
        for k, v in rows.items()
        if v["solved"] and v["solved"] / v["tasks"] >= floor
    ]
    return min(eligible, key=lambda pair: pair[1]["g_per_solved"], default=None)


def markdown(data):
    singles = data["singles"]
    cascades = data["cascades"]
    events = sum(v["compact_tasks"] for v in singles.values())
    paid = sum(v["paid"] for v in singles.values())
    saved = sum(v["saved_g"] for v in singles.values())
    lines = [
        f"""# Carbon per resolved coding task

This offline replay covers 500 shared SWE-bench Verified tasks, ten open-weight models and all 90 ordered two-model policies. Outcomes and token counts come from the existing [SWE-bench leaderboard](https://github.com/SWE-bench/swe-bench.github.io) trajectory snapshot. Energy is modelled per turn using the Pareto study's H200 single-node scenario, model-specific precision, idle uplift, PUE {data["pue"]:.2f} and PJM {data["grid_g_kwh"]:g} gCO2e/kWh. All grams below are operational CO2e. Tool execution, verifier costs and embodied emissions are excluded.

**Keep production advice unchanged.** Use these results to select controlled trials. A real retry can change the outcome, and shortening a prompt can discard information needed to solve the task.

## Cost of failures

Divide total emissions across all attempts by resolutions. Equivalently, divide mean attempt cost by success probability. This already includes failed attempts. The final column assumes that prompts missing cache telemetry reuse up to the previous prompt plus output length. The standard replay charges missing cache counts as zero hits. Neither scenario establishes actual reuse.

| Model | Solved | g/task | Failed share of g | g/resolution | With inferred reuse |
|---|---:|---:|---:|---:|---:|"""
    ]
    for k, v in singles.items():
        lines.append(
            f"| {k} | {v['solved']} | {v['total_g'] / v['tasks']:.2f} | {v['failed_g'] / v['total_g']:.1%} | {v['g_per_solved']:.2f} | {v['inferred_g_per_solved']:.2f} |"
        )
    lines.append("""
## Compare at a common minimum solve rate

Select the lowest grams per resolution within each class meeting the same floor. A cascade pays for the first model on every task and the second only on failures, assuming perfect verification, an independent fresh context and the recorded second outcome on that task. Extra grams per rescue include unsuccessful second attempts. These are retrospective minima selected on the evaluation sample. Equal floors allow different achieved solve rates and different solved tasks.

| Floor | Class | Policy | Solved | g/resolution | Rescued | Extra g/rescue |
|---|---|---|---:|---:|---:|---:|""")
    for floor in (0.60, 0.70, 0.75, 0.80, 0.85):
        for label, rows in (("Single", singles), ("Cascade", cascades)):
            choice = best(rows, floor)
            if choice is None:
                lines.append(f"| {floor:.0%} | {label} | None eligible | | | | |")
                continue
            k, v = choice
            extra = f"{v['g_per_rescue']:.2f}" if v["rescued"] else "n/a"
            lines.append(
                f"| {floor:.0%} | {label} | {k} | {v['solved']} | {v['g_per_solved']:.2f} | {v['rescued']} | {extra} |"
            )
    lines.append("""
## Retry and reasoning sensitivity

Retry each failure once with the same model, varying the conditional chance of recovery. Charge the observed mean successful or failed cost according to the retry outcome. At the original success probability this reproduces the original grams per resolution. Actual retry probabilities are unknown.

For reasoning, remove half the recorded reasoning tokens per turn, rounding the removal down. Reasoning is already included in output. Hold future prompts and cache counts fixed. The final column is the relative drop in resolutions that would exhaust the estimated savings at constant grams per resolution. No recorded reasoning count means no estimate.

| Model | Retry 0% recovery | Retry 25% | Retry 50% | Retry 100% | Halved reasoning, g/resolution at fixed quality | Break-even relative loss |
|---|---:|---:|---:|---:|---:|---:|""")
    for k, v in singles.items():
        costs = " | ".join(f"{v['retry'][q]:.2f}" for q in ("0", "0.25", "0.5", "1"))
        half = v["half_reasoning_g"]
        sensitivity = (
            "n/a | n/a"
            if half is None
            else f"{half / v['solved']:.2f} | {1 - half / v['total_g']:.1%}"
        )
        lines.append(f"| {k} | {costs} | {sensitivity} |")
    lines.append("""
## When does context compaction repay cache invalidation?

At the first prompt of at least 16,384 tokens, charge one extra call reading the full prompt with its original cache count and generating 512 summary tokens. Replace the oldest half with that summary. Charge the rewritten first turn cold. Later turns subtract net removed tokens from prompt and cached prefix lengths, flooring cache hits at zero. Stop at the first prompt shorter than the original trigger or trajectory end. This length rule approximates context continuity. Only trajectories flagged as having cache telemetry enter this experiment. The snapshot cannot distinguish every missing per-turn reading from a zero.

Invalidation compares the cold rewrite with the same shortened prompt retaining adjusted cache hits. Net savings already include this penalty and the summary call. Payback is the first rewritten turn from which cumulative savings remain nonnegative to the horizon. Median turns include only cases reaching payback. Grams are totals over eligible events.

| Model | Events | Paid back | Median turns | Summary g | Invalidation g | Net saved g |
|---|---:|---:|---:|---:|---:|---:|""")
    for k, v in singles.items():
        if v["compact_tasks"]:
            lines.append(
                f"| {k} | {v['compact_tasks']} | {v['paid']} | {v['median_payback'] or 'n/a'} | {v['summary_g']:.1f} | {v['invalidation_g']:.1f} | {v['saved_g']:.1f} |"
            )
    lines.append(f"""
Across {events:,} eligible trajectories, {paid:,} ({paid / events:.1%}) repay the intervention. Net savings total {saved:,.1f} g across the sample. Aggregate savings can mask losses on individual tasks. Avoid using the conditional median as a universal trigger.

A prospective trial should randomise compaction and reasoning budgets, log actual cache hits and verifier energy, and score both task completion and total emissions. The replay assumes no change in turn count or user demand.

Reproduce with `python3 scripts/no_network.py -- python3 scripts/task_study.py --check`. Use `--write` to regenerate the report and JSON/CSV results in `research_notes/Task efficiency/`. Snapshot SHA-256 is `{data["sha256"]}`.
""")
    return "\n".join(lines)


def artifacts(data):
    report = markdown(data)
    buf = io.StringIO()
    fields = [
        "tasks",
        "solved",
        "attempts",
        "total_g",
        "failed_g",
        "g_per_solved",
        "rescued",
        "extra_g",
        "g_per_rescue",
    ]
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["policy", *fields])
    for k, v in (data["singles"] | data["cascades"]).items():
        writer.writerow(
            [k, *[round(v[f], 8) if isinstance(v[f], float) else v[f] for f in fields]]
        )
    rounded = json.loads(
        json.dumps(data, allow_nan=False), parse_float=lambda f: round(float(f), 8)
    )
    return {
        REPORT: report,
        NOTES / REPORT.name: report,
        NOTES / "results.csv": buf.getvalue(),
        NOTES / "results.json": json.dumps(rounded, indent=2, allow_nan=False) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = artifacts(study())
    if args.write:
        NOTES.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            path.write_text(content, encoding="utf-8")
    elif args.check:
        for path, content in files.items():
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale task study file {path}")
    else:
        print(files[REPORT], end="")


if __name__ == "__main__":
    main()
