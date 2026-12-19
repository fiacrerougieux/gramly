"""Minimum private AC meter check for one isolated, fully drained inference run."""

import csv
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc(value):
    dt = datetime.fromisoformat(value)
    require(dt.utcoffset() == timedelta(0), "Use UTC timestamps with Z or +00:00")
    return dt


def ratio(x, y):
    return x / y if y else None


def read_csv(folder, name, run):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            require(row["run_id"] == run, "Multiple or unexpected run IDs")
            yield row


def reconcile(folder):
    config = json.loads((folder / "run.json").read_text())
    run = config["run_id"]
    require(bool(run), "Missing run identifier")
    require(config["dedicated_and_drained"] is True, "Other work or incomplete run")
    require(config["clock_alignment_checked"] is True, "Check clock alignment first")
    start, end = utc(config["start_utc"]), utc(config["end_utc"])
    seconds = (end - start).total_seconds()
    require(seconds > 0, "Empty window")
    feeds = config["ac_feeds"]
    require(
        feeds and len(feeds) == len(set(feeds)) and all(feeds),
        "List each power feed once",
    )
    counters = defaultdict(dict)
    for r in read_csv(folder, "meter.csv", run):
        t = utc(r["utc"])
        require(start <= t <= end, "Trim readings to the agreed window")
        channel = counters[r["feed_id"]]
        require(t not in channel, "Duplicate timestamp on a feed")
        v = Decimal(r["cumulative_ac_Wh"])
        require(v.is_finite() and v >= 0 and r["quality"] == "ok", "Bad meter reading")
        channel[t] = v
    require(set(counters) == set(feeds), "Missing or unexpected power feed")
    ac = Decimal(0)
    largest_gap = 0
    for channel in counters.values():
        require(start in channel and end in channel, "Need exact meter endpoints")
        times = sorted(channel)
        for t, u in zip(times, times[1:]):
            require(channel[u] >= channel[t], "Reset or nonmonotone counter")
            largest_gap = max(largest_gap, (u - t).total_seconds())
        ac += channel[end] - channel[start]
    require(ac > 0, "No recorded energy")
    wh = float(ac)
    tasks = set()
    attempts = set()
    successes = set()
    prompt = cached = generated = 0
    for r in read_csv(folder, "attempts.csv", run):
        require(
            start <= utc(r["arrival_utc"]) <= utc(r["end_utc"]) <= end,
            "Attempt outside measured window",
        )
        task = r["task_id"]
        attempt = (task, r["attempt_id"])
        require(
            task and attempt[1] and attempt not in attempts,
            "Missing or duplicate attempt key",
        )
        tasks.add(task)
        attempts.add(attempt)
        require(
            r["status"] in {"success", "failed", "timeout", "cancelled"},
            "Unknown status",
        )
        if r["status"] == "success":
            require(task not in successes, "Resolve multiple successes for one task")
            successes.add(task)
            p, c, g = (
                int(r[k])
                for k in ("prompt_tokens", "cached_tokens", "generated_tokens")
            )
            require(0 <= c <= p and g >= 0, "Invalid successful token counters")
            prompt += p
            cached += c
            generated += g
    require(
        len(attempts) == config["expected_attempts"],
        "Reconcile against source attempt count",
    )
    return dict(
        synthetic=config["synthetic"],
        window_s=seconds,
        largest_meter_gap_s=largest_gap,
        ac_Wh=wh,
        mean_ac_W=wh * 3600 / seconds,
        tasks=len(tasks),
        attempts=len(attempts),
        successful_tasks=len(successes),
        unsuccessful_attempts=len(attempts) - len(successes),
        successful_prompt_tokens=prompt,
        successful_cached_tokens=cached,
        successful_output_tokens=generated,
        successful_output_tokens_per_s=generated / seconds,
        ac_Wh_per_success=ratio(wh, len(successes)),
        ac_J_per_successful_output_token=ratio(wh * 3600, generated),
    )


if __name__ == "__main__":
    print(json.dumps(reconcile(Path(sys.argv[1])), indent=2, allow_nan=False))
