"""Reconcile Kestrel component power to wrapper intervals. Run in this directory."""

from zipfile import ZipFile
import re, json
import pandas as pd
import numpy as np

base = "00_raw_datasets/inference_online_finite_llama3_70b/"
archive = ZipFile("kestrel.zip")


def source(prefix):
    files = [p for p in archive.namelist() if p.startswith(base + prefix)]
    assert len(files) == 1
    return archive.open(files[0])


def seconds(values):
    return (
        (
            pd.to_datetime(values, format="%Y-%m-%d_%H:%M:%S.%f")
            - pd.Timestamp("2025-11-30")
        )
        .dt.total_seconds()
        .to_numpy()
    )


def integrate(prefix, cols, scale, starts, ends):
    with source(prefix) as f:
        t = pd.read_csv(f, sep=r"\s+", header=None, comment="#", usecols=[0, *cols])
    print(prefix, "incomplete readings", t.isna().any(axis=1).sum())
    t = t.dropna()
    ts = seconds(t[0])
    watts = t[cols].sum(axis=1, skipna=False).to_numpy() * scale
    assert np.isfinite(watts).all()
    dt = np.diff(ts)
    print(prefix, len(ts), dt.min(), dt.max(), watts.min(), watts.max())
    assert np.all(dt > 0) and starts.min() >= ts[0] and ends.max() <= ts[-1]
    values = []
    for start, end in zip(starts, ends):
        i = ts.searchsorted(start, "right")
        j = ts.searchsorted(end)
        x = np.r_[start, ts[i:j], end]
        y = np.r_[
            np.interp(start, ts[i - 1 : i + 1], watts[i - 1 : i + 1]),
            watts[i:j],
            np.interp(end, ts[j - 1 : j + 1], watts[j - 1 : j + 1]),
        ]
        values.append(
            ((np.diff(x) * (y[:-1] + y[1:]) / 2).sum(), dt[i - 1 : j].max(), y.min())
        )
    return np.array(values).T


def main():
    with source("log.json") as f:
        runs = pd.DataFrame(json.load(f))
    with source("log_vllm.json") as f:
        bench = pd.DataFrame([json.loads(line) for line in f])
    assert runs.id.is_unique and bench.id.is_unique and set(bench.id) <= set(runs.id)
    missing = runs.loc[~runs.id.isin(bench.id), "id"].tolist()
    print("missing", missing)
    cols = [
        "id",
        "request_rate",
        "num_prompts",
        "total_input_tokens",
        "total_output_tokens",
        "completed",
        "mean_ttft_ms",
        "mean_e2el_ms",
        "max_concurrent_requests",
        "duration",
        "output_throughput",
    ]
    d = runs.merge(bench[cols], on=["id", "request_rate"], validate="1:1")
    assert (
        len(d) == len(bench)
        and (d.completed == d.num_prompts).all()
        and (d.completed == 1000).all()
    )
    assert np.allclose(d.total_output_tokens / d.duration, d.output_throughput)
    starts = seconds(d.start_time)
    ends = seconds(d.end_time)
    assert np.all(starts[1:] >= ends[:-1]) and np.all(ends - starts >= d.duration)
    d["window_s"] = ends - starts
    d["extra_s"] = d.window_s - d.duration
    for label, cols, scale in [("nvml", [2, 3, 4, 5], 0.001), ("rapl", [6, 8], 1)]:
        d[label + "_J"], d[label + "_gap_s"], d[label + "_min_W"] = integrate(
            label, cols, scale, starts, ends
        )
    readings = []
    with source("vllm_server.log") as f:
        for line in f:
            if b"Running:" in line:
                match = re.search(
                    rb"INFO (\d+-\d+ \d+:\d+:\d+).*Running: (\d+) reqs, Waiting: (\d+) reqs",
                    line,
                )
                if match:
                    stamp, r, w = match.groups()
                    readings.append(("2025-" + stamp.decode(), int(r), int(w)))
    samples = pd.DataFrame(readings, columns=["stamp", "running", "waiting"])
    t = (
        (
            pd.to_datetime(samples.stamp, format="%Y-%m-%d %H:%M:%S")
            - pd.Timestamp("2025-11-30")
        )
        .dt.total_seconds()
        .to_numpy()
    )
    idx = starts.searchsorted(t, "right") - 1
    samples["idx"] = idx
    # One-second log resolution, discard samples straddling a boundary.
    valid = samples[(idx >= 0) & (t + 1 <= ends[idx])]
    d = d.join(
        valid.groupby("idx").agg(
            samples=("running", "size"),
            peak_running=("running", "max"),
            peak_waiting=("waiting", "max"),
        )
    )
    d["component_W"] = (d.nvml_J + d.rapl_J) / d.window_s
    d["component_J_per_output"] = (d.nvml_J + d.rapl_J) / d.total_output_tokens
    d["window_tps"] = d.total_output_tokens / d.window_s
    d["quality"] = (
        (d.nvml_gap_s <= 1)
        & (d.rapl_gap_s <= 1)
        & (d.nvml_min_W >= 0)
        & (d.rapl_min_W >= 0)
    )
    print(
        "quality",
        d.quality.value_counts().to_dict(),
        "missing gauges",
        d.samples.isna().sum(),
    )
    print(d[["nvml_gap_s", "rapl_gap_s", "extra_s"]].max())
    d = d.rename(
        columns={"dataset-path": "workload", "hf-output-len": "limit", "_repeat": "rep"}
    )
    d.to_csv("finite.csv", index=False)
    summary = (
        d[d.quality]
        .groupby("request_rate")
        .agg(
            n=("id", "size"),
            bench_tps=("output_throughput", "median"),
            window_tps=("window_tps", "median"),
            W=("component_W", "median"),
            J_out=("component_J_per_output", "median"),
            peak_inflight=("max_concurrent_requests", "median"),
            peak_running=("peak_running", "median"),
            peak_waiting=("peak_waiting", "median"),
            latency_ms=("mean_e2el_ms", "median"),
        )
    )
    summary.to_csv("rates.csv")
    print(summary.loc[[10, 20, 100, 1000]].round(2).to_string())
    keys = ["workload", "limit", "seed", "rep"]
    full = d[d.quality].pivot(
        index=keys,
        columns="request_rate",
        values=[
            "component_J_per_output",
            "output_throughput",
            "component_W",
            "mean_e2el_ms",
            "total_input_tokens",
            "window_tps",
        ],
    )
    assert full["total_input_tokens"].nunique(axis=1).max() == 1
    ratios = []
    for lo, hi in [(10, 20), (10, 100), (100, 1000), (10, 1000)]:
        a = full.xs(hi, level=1, axis=1) / full.xs(lo, level=1, axis=1)
        a = a.dropna()
        ratios.append(
            dict(
                low=lo,
                high=hi,
                n=len(a),
                **a.median().to_dict(),
                less_energy=int((a.component_J_per_output < 1).sum()),
            )
        )
    pd.DataFrame(ratios).to_csv("pairs.csv", index=False)
    print(pd.DataFrame(ratios).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
