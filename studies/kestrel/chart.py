"""Plot only the reconciled finite campaign. No AC estimates."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

d = pd.read_csv("finite.csv")
d = d[d.quality].copy()
d["latency"] = d.mean_e2el_ms / 1000
d["throughput"] = d.output_throughput / 1000
fig, axes = plt.subplots(1, 3, figsize=(13, 5.1))
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.26, top=0.71, wspace=0.29)
ink = "#132d42"
fig.text(
    0.065,
    0.90,
    "Kestrel  |  Higher demand brings diminishing throughput gains",
    color=ink,
    fontsize=19,
    weight="bold",
)
fig.text(
    0.065,
    0.83,
    "Llama 3.1 70B Instruct   /   4 × H100   /   1,024 finite runs of 1,000 requests each",
    color="#475668",
    fontsize=11,
)
for ax, (col, title) in zip(
    axes,
    [
        ("throughput", "Generated tokens/s (thousands)"),
        ("component_J_per_output", "CPU + GPU joules/output token"),
        ("latency", "Mean request latency (seconds)"),
    ],
):
    for (name, part), color, label in zip(
        d.groupby("workload"),
        ["#006b75", "#c04b17"],
        ["InstructCoder", "MLPerf conversation prompts"],
    ):
        g = part.groupby("request_rate")[col]
        ax.plot(g.median(), color=color, marker="o", ms=3, lw=2, label=label)
        ax.fill_between(
            g.median().index,
            g.quantile(0.25).values,
            g.quantile(0.75).values,
            color=color,
            alpha=0.13,
            linewidth=0,
        )
    ax.set_xscale("log")
    ax.set_xticks(
        [10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1k"]
    )
    ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", fontsize=11, color=ink, pad=11, weight="bold")
    ax.grid(axis="y", color="#dae2e7")
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, labelcolor=ink, labelsize=9)
    ax.set_xlabel("Offered requests/s (log scale)", color=ink, labelpad=7)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower left",
    bbox_to_anchor=(0.056, 0.083),
    ncol=2,
    fontsize=10,
    frameon=False,
)
fig.text(
    0.065,
    0.047,
    "Lines show medians and bands show the middle 50% of runs. Energy includes wrapper overhead. Throughput uses vLLM time.",
    fontsize=9,
    color=ink,
)
fig.text(
    0.065,
    0.013,
    "Source: DOE/NLR/ALLIANCE, Kestrel (10.7799/3025227). Component telemetry excludes server AC losses and facility overhead.",
    fontsize=8,
    color="#475668",
)
fig.savefig("kestrel.png", dpi=175)
