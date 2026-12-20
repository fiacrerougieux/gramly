"""Local retrospective audit of the WattGPU subset and Open Telco aggregates."""

import json, zipfile
import pandas as pd
import numpy as np

with zipfile.ZipFile("wattgpu.zip") as z:
    assert z.testzip() is None
    (f,) = [n for n in z.namelist() if n.endswith("/data/watt_counts_subset.csv")]
    w = pd.read_csv(z.open(f))
for raw, short in [
    ("request_generation_tokens", "outputs"),
    ("request_prompt_tokens", "inputs"),
]:
    series = w[raw].map(json.loads)
    w[short] = series.map(sum)
    if "requests" in w:
        w["matched"] = w.requests == series.map(len)
    else:
        w["requests"] = series.map(len)
assert (w.outputs == w.generation_tokens_total).all()
print("unmatched lists", w[~w.matched].groupby("lambda_qps", dropna=False).size())
w = w[w.matched].copy()
assert (w[["gpu_energy", "outputs", "measurement_duration"]] > 0).all().all()
w["output_tps"] = w.outputs / w.measurement_duration
w["gpu_J_out"] = w.gpu_energy / w.outputs
w["W"] = w.gpu_energy / w.measurement_duration
w["out_per_request"] = w.outputs / w.requests
w["in_per_request"] = w.inputs / w.requests
w["W_disagreement"] = (w.W / w.gpu_0_power_draw_watts_mean - 1).abs()
w["mode"] = w.lambda_qps.map({0.017: "low", 0.33: "high"})
assert (w["mode"].isna() == w.lambda_qps.isna()).all()
w["mode"] = w["mode"].fillna("offline")
fields = [
    "output_tps",
    "gpu_J_out",
    "W",
    "in_per_request",
    "out_per_request",
    "requests",
]
print(
    "WattGPU",
    len(w),
    w.model.nunique(),
    w.gpu_type.nunique(),
    "power differs >5%",
    sum(w.W_disagreement > 0.05),
)
print(w.groupby("mode")[fields].median().round(4).to_string())
g = w.groupby(["model", "gpu_type", "mode"])
cells = g[fields].median()
cells["runs"] = g.size()
cells.to_csv("wattgpu-cells.csv")
low, high = [cells.xs(k, level="mode") for k in ["low", "high"]]
assert low.index.equals(high.index)
r = high[fields] / low[fields]
r["low_runs"] = low.runs
r["high_runs"] = high.runs
r.to_csv("wattgpu-pairs.csv")
for name, a in [
    ("all", r),
    ("five repeats", r[(r.low_runs == 5) & (r.high_runs == 5)]),
    (
        "similar token means",
        r[r.in_per_request.between(0.8, 1.2) & r.out_per_request.between(0.8, 1.2)],
    ),
]:
    print(name, len(a), sum(a.gpu_J_out < 1), a[fields].median().round(4).to_dict())

t = pd.read_json("telco-all_runs.jsonl", lines=True)
assert t.source_path.is_unique
t["recomputed_J_out"] = t.total_energy_wh * 3600 / t.total_tokens_out.replace(0, np.nan)
t["gap"] = abs(t.recomputed_J_out / t.j_per_token - 1)
print(t[t.total_tokens_out == 0][["model", "n_samples", "total_energy_wh"]])
print(
    t.groupby("campaign")
    .agg(
        n=("model", "size"),
        usable=("recomputed_J_out", "count"),
        median_gpu_J_out=("recomputed_J_out", "median"),
        max_gap=("gap", "max"),
    )
    .to_string()
)
print(t.groupby("campaign").n_samples.value_counts().head(12))
t[
    [
        "campaign",
        "model",
        "n_samples",
        "total_energy_wh",
        "total_tokens_out",
        "recomputed_J_out",
        "gap",
    ]
].to_csv("telco-audit.csv", index=False)
