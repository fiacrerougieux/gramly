"""Reconcile a batch of paired, gross GPU and inlet measurements offline."""

import json
import math
from pathlib import Path
import sys

from studies.server_meter.reconcile import reconcile, require, utc


def validate(folders):
    ids = set()
    windows = []
    results = []
    for folder in folders:
        run = json.loads((folder / "run.json").read_text())
        data = json.loads((folder / "paired.json").read_text())
        summary = reconcile(folder)
        start, end = utc(run["start_utc"]), utc(run["end_utc"])
        machine = data["machine"]
        require(
            machine and data["run_id"] == run["run_id"] and run["run_id"] not in ids,
            "duplicate or unmatched run",
        )
        ids.add(run["run_id"])
        require(
            all(m != machine or b <= start or a >= end for m, a, b in windows),
            "overlapping observations",
        )
        windows.append((machine, start, end))
        require(
            data["boundary"] == "gross_gpu_and_server_inlet"
            and summary["largest_meter_gap_s"] <= 1.1,
            "boundary or AC gap",
        )
        for key in ("successful_prompt_tokens", "successful_output_tokens"):
            require(
                type(data[key]) is int and data[key] == summary[key], "token mismatch"
            )
        devices = data["gpu_ids"]
        require(
            devices and all(devices) and len(devices) == len(set(devices)),
            "GPU identifiers",
        )
        trace = data["samples"]
        require(
            len(trace) >= 2
            and utc(trace[0]["utc"]) == start
            and utc(trace[-1]["utc"]) == end,
            "missing endpoints",
        )
        integrated = dict.fromkeys(devices, 0.0)
        for sample in trace:
            require(
                set(sample["watts"]) == set(sample["joules"]) == set(devices),
                "missing GPU",
            )
            for values in (sample["watts"], sample["joules"]):
                require(
                    all(
                        type(v) in (float, int) and 0 <= v < math.inf
                        for v in values.values()
                    ),
                    "invalid reading",
                )
        for a, b in zip(trace, trace[1:]):
            dt = (utc(b["utc"]) - utc(a["utc"])).total_seconds()
            require(0 < dt <= 1.1, "clock or sample gap")
            for gpu in devices:
                require(b["joules"][gpu] >= a["joules"][gpu], "counter reset")
                integrated[gpu] += dt * (a["watts"][gpu] + b["watts"][gpu]) / 2
        total = 0.0
        for gpu in devices:
            delta = trace[-1]["joules"][gpu] - trace[0]["joules"][gpu]
            require(
                delta > 0 and math.isclose(delta, integrated[gpu], rel_tol=0.05),
                "integral mismatch",
            )
            total += delta
        require(
            total <= summary["ac_Wh"] * 3600
            and math.isclose(data["ac_Wh"], summary["ac_Wh"], rel_tol=1e-6),
            "AC mismatch",
        )
        results.append(dict(summary, run_id=run["run_id"], gpu_J=total))
    require(results, "empty campaign")
    return results


if __name__ == "__main__":
    print(json.dumps(validate(map(Path, sys.argv[1:])), indent=2, allow_nan=False))
