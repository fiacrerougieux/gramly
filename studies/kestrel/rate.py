"""Separate sustained-load series. Sampled vLLM rates are descriptive only."""

import re, json
import kestrel as k
import pandas as pd
import numpy as np
from collections import Counter

k.base = k.base.replace("online_finite", "online_rate")
with k.source("log.json") as f:
    d = pd.DataFrame(json.load(f))
assert d.id.is_unique and len(d) == 200
s = k.seconds(d.start_time)
e = k.seconds(d.end_time)
assert np.all(s[1:] >= e[:-1])
d["window_s"] = e - s
for label, cols, scale in [("nvml", [2, 3, 4, 5], 0.001), ("rapl", [6, 8], 1)]:
    d[label + "_J"], d[label + "_gap_s"], d[label + "_min_W"] = k.integrate(
        label, cols, scale, s, e
    )
d["component_W"] = (d.nvml_J + d.rapl_J) / d.window_s
stats = []
status = Counter()
with k.source("vllm_server.log") as f:
    for l in f:
        if b"Running:" in l:
            m = re.search(
                rb"INFO (\d+-\d+ \d+:\d+:\d+).*Avg generation throughput: ([.\d]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs",
                l,
            )
            assert m
            stamp, gen, run, queue = m.groups()
            stats.append(("2026-" + stamp.decode(), float(gen), int(run), int(queue)))
        elif b"POST /v1/" in l:
            status[l.split(b'HTTP/1.1" ')[-1][:3].decode()] += 1
samples = pd.DataFrame(stats, columns=["stamp", "tps", "running", "waiting"])
t = (
    (
        pd.to_datetime(samples.stamp, format="%Y-%m-%d %H:%M:%S")
        - pd.Timestamp("2025-11-30")
    )
    .dt.total_seconds()
    .to_numpy()
)
idx = s.searchsorted(t, "right") - 1
samples["idx"] = idx
# Keep intervals clear of wrapper boundaries and initial startup.
valid = samples[(idx >= 0) & (t >= s[idx] + 45) & (t + 1 <= e[idx])]
d = d.join(
    valid.groupby("idx").agg(
        samples=("running", "size"),
        median_logged_tps=("tps", "median"),
        median_running=("running", "median"),
        peak_waiting=("waiting", "max"),
    )
)
d["valid_power"] = (
    (d.nvml_gap_s <= 1)
    & (d.rapl_gap_s <= 1)
    & (d.nvml_min_W >= 0)
    & (d.rapl_min_W >= 0)
)
print(
    "planned",
    d["num-prompts"].sum(),
    "status",
    dict(status),
    "window quality",
    d.valid_power.sum(),
    "no samples",
    d.samples.isna().sum(),
)
print(d.groupby("dataset-path").samples.describe().to_string())
d.to_csv("sustained.csv", index=False)
print(
    d[d.request_rate.isin([1, 10, 50, 100])][
        [
            "id",
            "request_rate",
            "component_W",
            "samples",
            "median_logged_tps",
            "median_running",
            "peak_waiting",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
