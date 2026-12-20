"""Plan and audit a fixed-length, single-engine server pilot offline."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import random
from statistics import geometric_mean, mean, median

from . import reconcile as meter
from .reconcile import read_csv, reconcile, require, utc


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan(config):
    caps, rates = config["caps"], config["rates_rps"]
    require(
        len(caps) >= 2
        and all(type(c) is int and c > 0 for c in caps)
        and caps == sorted(set(caps)),
        "Need increasing positive caps",
    )
    require(
        len(rates) >= 2
        and all(
            type(r) in (float, int) and math.isfinite(r) and 0 < r <= 1e6 for r in rates
        )
        and rates == sorted(set(rates)),
        "Need increasing positive arrival rates",
    )
    for key in ("blocks", "tasks", "prompt_tokens", "output_tokens", "tolerance_ms"):
        require(type(config[key]) is int and config[key] > 0, key)
    require(
        config["tasks"] > max(caps) and config["output_tokens"] >= 2,
        "Need more tasks than slots and at least two output tokens",
    )
    require(
        type(config["synthetic"]) is bool and type(config["seed"]) is int,
        "Specify synthetic flag and integer seed",
    )
    for key in ("setup_sha256", "workload_sha256"):
        value = config[key]
        require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), key)
    rng = random.Random(config["seed"])
    traces = {"backlog": [0] * config["tasks"]}
    for rate in rates:
        traces[str(rate)] = [round(i * 1e6 / rate) for i in range(config["tasks"])]
    runs = []
    for block in range(1, config["blocks"] + 1):
        cells = list(itertools.product(caps, traces))
        rng.shuffle(cells)
        for cap, trace in cells:
            runs.append(
                dict(
                    run_id=f"run-{len(runs) + 1:04}", block=block, cap=cap, trace=trace
                )
            )
    if "forecasts" in config:
        require(bool(config["estimator_revision"]), "Record forecast revision")
        for cap, trace in itertools.product(caps, traces):
            curve = config["forecasts"][f"{cap}/{trace}"]
            require(
                set(curve) == {"default", *map(str, range(1, cap + 1))}
                and all(
                    type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in curve.values()
                ),
                "Incomplete AC Wh/task curve",
            )
    return dict(
        config=config,
        offsets_us=traces,
        runs=runs,
        code_sha256=[digest(Path(p)) for p in (__file__, meter.__file__)],
    )


def inspect_run(folder, design, cell):
    cfg = design["config"]
    run = cell["run_id"]
    meta = json.loads((folder / "run.json").read_text())
    require(all(meta[k] == v for k, v in cell.items()), "Unexpected run or setting")
    require(
        meta["synthetic"] is cfg["synthetic"]
        and all(meta[k] == cfg[k] for k in ("setup_sha256", "workload_sha256")),
        "Setup mismatch",
    )
    result = reconcile(folder)
    require(math.isfinite(result["ac_Wh"]) and result["ac_Wh"] > 0, "Bad AC total")
    start, end = utc(meta["start_utc"]), utc(meta["end_utc"])
    arrival = {}
    starts, stops = [], []
    ttft, tpot = [], []
    for row in read_csv(folder, "attempts.csv", run):
        task = row["task_id"]
        t, stop = utc(row["arrival_utc"]), utc(row["end_utc"])
        starts.append(t)
        stops.append(stop)
        arrival[task] = min(t, arrival.get(task, t))
        if row["status"] == "success":
            require(
                int(row["prompt_tokens"]) == cfg["prompt_tokens"]
                and int(row["cached_tokens"]) == 0
                and int(row["generated_tokens"]) == cfg["output_tokens"],
                "Unexpected successful token counts",
            )
            first, last = utc(row["first_token_utc"]), utc(row["last_token_utc"])
            require(t <= first <= last <= stop, "Token timing outside attempt")
            ttft.append((first - t).total_seconds() * 1000)
            tpot.append(
                (last - first).total_seconds() * 1000 / (cfg["output_tokens"] - 1)
            )
    offsets = design["offsets_us"][cell["trace"]]
    require(set(arrival) == set(map(str, range(len(offsets)))), "Task set mismatch")
    for i, offset in enumerate(offsets):
        target = start + timedelta(microseconds=offset)
        require(
            abs(arrival[str(i)] - target)
            <= timedelta(milliseconds=cfg["tolerance_ms"]),
            "Arrival outside tolerance",
        )

    starts.sort()
    stops.sort()
    counts = Counter()
    previous = start
    for step, row in enumerate(read_csv(folder, "steps.csv", run), 1):
        t, active = utc(row["utc"]), int(row["active"])
        require(
            int(row["step"]) == step and previous <= t <= end, "Bad decode sequence"
        )
        require(1 <= active <= cell["cap"], "Active count outside cap")
        pending = bisect_right(starts, t) - bisect_left(stops, t)
        require(active <= pending, "More active sequences than outstanding attempts")
        counts[active] += 1
        previous = t
    n = counts.total()
    require(
        n == meta["expected_decode_steps"] and (n or not ttft), "Missing decode steps"
    )
    batch = sum(k * v for k, v in counts.items()) / n if n else None
    result.update(
        cell,
        start_utc=meta["start_utc"],
        end_utc=meta["end_utc"],
        active_histogram=dict(counts),
        mean_active=batch,
        median_ttft_ms=median(ttft) if ttft else None,
        median_time_per_output_token_ms=median(tpot) if tpot else None,
        input_sha256={
            f: digest(folder / f)
            for f in ("run.json", "attempts.csv", "meter.csv", "steps.csv")
        },
    )
    if "forecasts" in cfg and ttft:
        curve = cfg["forecasts"][f"{cell['cap']}/{cell['trace']}"]
        lo, hi = math.floor(batch), math.ceil(batch)
        observed = curve[str(lo)] + (batch - lo) * (curve[str(hi)] - curve[str(lo)])
        predictions = dict(
            default=curve["default"], cap=curve[str(cell["cap"])], observed=observed
        )
        errors = {
            k: math.log(v / result["ac_Wh_per_success"]) for k, v in predictions.items()
        }
        result.update(
            predicted_Wh_per_success=predictions,
            log_errors=errors,
            improvement=abs(errors["default"]) - abs(errors["observed"]),
        )
    return result


def analyse(design, root):
    require(design == plan(design["config"]), "Plan or analysis code changed")
    rows = []
    blocks = defaultdict(dict)
    feeds = None
    for cell in design["runs"]:
        folder = root / cell["run_id"]
        row = inspect_run(folder, design, cell)
        channels = set(json.loads((folder / "run.json").read_text())["ac_feeds"])
        require(feeds is None or feeds == channels, "AC boundary changed")
        feeds = channels
        require(
            not rows or utc(rows[-1]["end_utc"]) <= utc(row["start_utc"]),
            "Overlapping or reordered runs",
        )
        rows.append(row)
        blocks[row["block"]][row["cap"], row["trace"]] = row
    cfg = design["config"]
    complete = {
        i: b
        for i, b in blocks.items()
        if all(r["successful_tasks"] for r in b.values())
    }
    summary = dict(
        synthetic=cfg["synthetic"],
        runs=rows,
        complete_blocks=list(complete),
        failed_blocks=sorted(blocks.keys() - complete.keys()),
        utc_days=sorted({utc(r["start_utc"]).date().isoformat() for r in rows}),
    )
    if not complete:
        return summary
    comparisons = []
    for cap, trace in itertools.product(cfg["caps"], design["offsets_us"]):
        for base in ((cfg["caps"][0], trace), (cap, "backlog")):
            if base == (cap, trace):
                continue
            ratios = {
                i: b[cap, trace]["ac_Wh_per_success"] / b[base]["ac_Wh_per_success"]
                for i, b in complete.items()
            }
            comparisons.append(
                dict(
                    setting=[cap, trace],
                    reference=base,
                    by_block=ratios,
                    geometric_ratio=geometric_mean(ratios.values()),
                )
            )
    summary["paired_Wh_per_success"] = comparisons
    if "forecasts" in cfg:
        gains = {
            i: mean(r["improvement"] for r in b.values()) for i, b in complete.items()
        }
        summary["absolute_log_error_reduction"] = dict(
            by_block=gains, average=mean(gains.values())
        )
        summary["scores"] = {}
        for method in ("default", "cap", "observed"):
            errors = [
                r["log_errors"][method] for b in complete.values() for r in b.values()
            ]
            summary["scores"][method] = dict(
                bias=math.exp(mean(errors)),
                typical_error=math.exp(mean(map(abs, errors))),
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("plan")
    prepare.add_argument("config", type=Path)
    score = commands.add_parser("analyse")
    score.add_argument("plan", type=Path)
    score.add_argument("sha256")
    score.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        result = plan(json.loads(args.config.read_text()))
    else:
        raw = args.plan.read_bytes()
        require(sha256(raw).hexdigest() == args.sha256, "Plan digest mismatch")
        result = analyse(json.loads(raw), args.root)
        result["plan_sha256"] = args.sha256
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
