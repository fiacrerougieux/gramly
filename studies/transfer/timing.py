"""Compare the LoadGen rate denominator with the AC window using pinned logs."""

import json
from pathlib import Path
import sys

from scripts import validate_wall as wall
from studies.transfer.audit import metrics


def timing(folder):
    runs = wall.extract(folder, False)
    if runs != json.loads(wall.SNAP.read_text()):
        raise ValueError("Changed raw logs")
    revised = []
    for r, (version, model, mode) in zip(
        runs,
        ((v, m, s) for v, _, _, m, *_ in wall.RUNS for s in wall.MODES),
        strict=True,
    ):
        path = folder / f"{version}-{model}-{mode}-mlperf_log_detail.txt"
        events = [
            json.loads(line.removeprefix(":::MLLOG "))
            for line in path.read_text().splitlines()
            if line.startswith(":::MLLOG ")
        ]
        d = {e["key"]: e["value"] for e in events}
        duration = (
            wall.timestamp(r["power_end"]) - wall.timestamp(r["power_begin"])
        ).total_seconds()
        if mode == "Server":
            count = d["result_query_count"] * d["effective_samples_per_query"]
            seconds = (count - 1) / d["result_completed_samples_per_sec"]
        else:
            seconds = d["result_max_latency_ns"] / 1e9
            count = round(seconds * d["result_samples_per_second"])
        tokens = seconds * r["tokens_s"]
        y = r["mean_w"] * duration / tokens
        revised.append((*wall.predict(r), y))
        print(
            path.name,
            count,
            round(seconds, 3),
            round(tokens),
            round(y, 5),
            round(duration / seconds, 5),
        )
    print("full window sensitivity", metrics(revised))


if __name__ == "__main__":
    timing(Path(sys.argv[1]))
