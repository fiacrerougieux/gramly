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


MIN_WINDOW_S = 900
# Fixed before any real run. The plan hashes this file, so a later change invalidates it.
PASS = dict(typical_error=1.20, bias=(0.95, 1.05), runs=45, blocks=5)
# Constant power is the rule to beat, separately for each kind of information.
REFERENCE = {"measured": "constant", "forecast": "constant_forecast"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def positive(v):
    return type(v) in (float, int) and math.isfinite(v) and v > 0


def is_digest(v):
    return len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def watts_at(curve, rate):
    """Interpolate frozen [output tokens/s, server W] points, held flat beyond the ends."""
    if rate <= curve[0][0]:
        return curve[0][1]
    for (r0, w0), (r1, w1) in zip(curve, curve[1:]):
        if rate <= r1:
            return w0 + (w1 - w0) * (rate - r0) / (r1 - r0)
    return curve[-1][1]


def check_forecasts(config, cells):
    require(bool(config["estimator_revision"]), "Record forecast revision")
    require(
        is_digest(config["commissioning_sha256"]),
        "Record the commissioning results digest",
    )
    require(
        all(positive(config[k]) for k in ("idle_W", "constant_W")),
        "Need frozen idle and constant watts",
    )
    for cap, trace in cells:
        key = f"{cap}/{trace}"
        curve = config["forecasts"][key]
        require(
            set(curve) == {"default", *map(str, range(1, cap + 1))}
            and all(map(positive, curve.values())),
            "Incomplete AC Wh/task curve",
        )
        require(
            positive(config["forecast_output_tokens_per_s"][key]),
            "Need a throughput forecast for every cell",
        )
    if "load_model_W" in config:
        for cap in config["caps"]:
            curve = config["load_model_W"][str(cap)]
            rates = [r for r, _ in curve]
            require(
                curve
                and rates == sorted(set(rates))
                and rates[0] >= 0
                and all(positive(w) for _, w in curve),
                "Need load model points in increasing throughput order",
            )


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
        and all(positive(r) and r <= 1e6 for r in rates)
        and rates == sorted(set(rates)),
        "Need increasing positive arrival rates",
    )
    for key in ("blocks", "arrival_s", "prompt_tokens", "output_tokens", "tolerance_ms"):
        require(type(config[key]) is int and config[key] > 0, key)
    require(config["output_tokens"] >= 2, "Need at least two output tokens")
    overload = config["backlog_rps"]
    require(
        positive(overload) and max(rates) < overload <= 1e6,
        "Backlog arrivals must outpace every fixed rate",
    )
    require(
        type(config["synthetic"]) is bool and type(config["seed"]) is int,
        "Specify synthetic flag and integer seed",
    )
    require(
        config["synthetic"] or config["arrival_s"] >= MIN_WINDOW_S,
        "Real runs need at least 15 minutes of arrivals",
    )
    for key in ("setup_sha256", "workload_sha256"):
        require(is_digest(config[key]), key)
    stage = config["stage"]
    require(stage in ("commissioning", "scored"), "Unknown stage")
    if stage == "commissioning":
        require(
            config["blocks"] == 1 and "forecasts" not in config,
            "Commission with one block and no forecasts",
        )
    require(
        stage == "commissioning" or config["synthetic"] or "forecasts" in config,
        "Freeze forecasts before scored runs",
    )
    rng = random.Random(config["seed"])

    def arrivals(rate):
        return [
            round(i * 1e6 / rate)
            for i in range(math.floor(config["arrival_s"] * rate) + 1)
        ]

    # Fill every slot at once, then keep arriving faster than the server can finish.
    traces = {"backlog": [0] * (max(caps) - 1) + arrivals(overload)}
    for rate in rates:
        traces[str(rate)] = arrivals(rate)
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
        check_forecasts(config, itertools.product(caps, traces))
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
    require(
        cfg["synthetic"] or result["window_s"] >= MIN_WINDOW_S,
        "Window shorter than 15 minutes",
    )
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

    # A backlog is only a backlog if work was always waiting while tasks still arrived.
    settled = start + timedelta(milliseconds=cfg["tolerance_ms"])
    last_arrival = max(arrival.values())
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
        if cell["trace"] == "backlog" and settled < t <= last_arrival:
            require(pending >= cell["cap"], "Backlog ran dry")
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
        score_run(result, cfg, f"{cell['cap']}/{cell['trace']}", batch)
    return result


def score_run(result, cfg, key, batch):
    """Score frozen predictions, grouped by whether they saw this run's telemetry."""
    curve = cfg["forecasts"][key]
    lo, hi = math.floor(batch), math.ceil(batch)
    rate = result["successful_output_tokens_per_s"]
    guess = cfg["forecast_output_tokens_per_s"][key]
    cap = key.split("/")[0]

    def per_task(watts, tokens_per_s):
        return watts * cfg["output_tokens"] / tokens_per_s / 3600

    measured = dict(
        observed=curve[str(lo)] + (batch - lo) * (curve[str(hi)] - curve[str(lo)]),
        idle=per_task(cfg["idle_W"], rate),
        constant=per_task(cfg["constant_W"], rate),
    )
    forecast = dict(
        default=curve["default"],
        cap=curve[cap],
        idle_forecast=per_task(cfg["idle_W"], guess),
        constant_forecast=per_task(cfg["constant_W"], guess),
    )
    if "load_model_W" in cfg:
        points = cfg["load_model_W"][cap]
        measured["load"] = per_task(watts_at(points, rate), rate)
        forecast["load_forecast"] = per_task(watts_at(points, guess), guess)
    predictions = dict(measured=measured, forecast=forecast)
    errors = {
        group: {k: math.log(v / result["ac_Wh_per_success"]) for k, v in rows.items()}
        for group, rows in predictions.items()
    }
    result.update(
        predicted_Wh_per_success=predictions,
        log_errors=errors,
        throughput_log_error=math.log(guess / rate),
        improvement=abs(errors["forecast"]["default"])
        - abs(errors["measured"]["observed"]),
    )


def summarise(errors):
    return dict(
        bias=math.exp(mean(errors)), typical_error=math.exp(mean(map(abs, errors)))
    )


def score_group(group, blocks, enough):
    """Errors for each method, its gain over constant power, and the frozen pass marks."""
    reference = REFERENCE[group]
    scores = {}
    for method in next(iter(next(iter(blocks.values())).values()))["log_errors"][group]:
        rows = {
            i: [r["log_errors"][group] for r in b.values()] for i, b in blocks.items()
        }
        gains = {
            i: mean(abs(e[reference]) - abs(e[method]) for e in b)
            for i, b in rows.items()
        }
        score = summarise([e[method] for b in rows.values() for e in b])
        low, high = PASS["bias"]
        score.update(
            gain_over_constant_by_block=gains,
            passes=enough
            and score["typical_error"] <= PASS["typical_error"]
            and low <= score["bias"] <= high
            and (method == reference or min(gains.values()) > 0),
        )
        scores[method] = score
    return scores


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
        stage=cfg["stage"],
        # Commissioning and synthetic runs never count towards the 45.
        accepted_runs=sum(map(len, complete.values()))
        if cfg["stage"] == "scored" and not cfg["synthetic"]
        else 0,
        runs=rows,
        complete_blocks=list(complete),
        failed_blocks=sorted(blocks.keys() - complete.keys()),
        utc_days=sorted({utc(r["start_utc"]).date().isoformat() for r in rows}),
    )
    if cfg["stage"] == "commissioning":
        summary["constant_W"] = mean(r["mean_ac_W"] for r in rows)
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
        done = [r for b in complete.values() for r in b.values()]
        enough = (
            summary["accepted_runs"] >= PASS["runs"]
            and len(complete) >= PASS["blocks"]
            and not summary["failed_blocks"]
        )
        summary["throughput_forecast"] = summarise(
            [r["throughput_log_error"] for r in done]
        )
        summary["scores"] = {g: score_group(g, complete, enough) for g in REFERENCE}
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
