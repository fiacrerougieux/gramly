"""Plot target throughput and forecasts relative to each panel's 10 rps anchor."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path.cwd()
d = pd.read_csv(root / "predictions.csv")
a = d[d.method == "Fixed"].set_index("id").predicted_tps
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
fig.subplots_adjust(left=0.075, right=0.97, top=0.73, bottom=0.25, wspace=0.18)
ink = "#152f43"
fig.text(
    0.075,
    0.895,
    "The frozen curve levels off too early on Kestrel",
    fontsize=20,
    weight="bold",
    color=ink,
)
fig.text(
    0.075,
    0.82,
    "Median throughput relative to the same series at 10 requests/s   |   485 scored windows per workload",
    fontsize=11,
    color=ink,
)
for ax, (_, group), title in zip(
    axes,
    d.groupby("workload"),
    ["InstructCoder", "MLPerf conversation prompts"],
    strict=True,
):
    for method, col, name, color, style in [
        ("Frozen saturation", "actual_tps", "Measured", ink, "-"),
        ("Empirical gain", "predicted_tps", "Empirical gain", "#00847a", "--"),
        ("Frozen saturation", "predicted_tps", "Frozen curve", "#c75315", "-"),
        (
            "Frozen saturation",
            "saturation_ceiling_tps",
            "Frozen ceiling",
            "#c75315",
            ":",
        ),
    ]:
        x = group[group.method == method]
        y = (x[col] / x.id.map(a)).groupby(x.rps).median()
        if col != "saturation_ceiling_tps":
            y.loc[10] = 1
            y = y.sort_index()
        ax.plot(y.index, y.values, label=name, color=color, linestyle=style, lw=2.3)
    ax.set_title(title, color=ink, weight="bold", fontsize=12, loc="left", pad=10)
    ax.set_xscale("log")
    ax.set_xticks(
        [10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1k"]
    )
    ax.set_ylim(0.7, 5.4)
    ax.set_yticks([1, 2, 3, 4, 5], ["1×", "2×", "3×", "4×", "5×"])
    ax.set_xlabel("Offered requests/s (log scale)", labelpad=8, color=ink)
    ax.grid(axis="y", color="#dfe5e7")
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, labelcolor=ink)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower left",
    bbox_to_anchor=(0.066, 0.085),
    frameon=False,
    ncol=4,
)
fig.text(
    0.075,
    0.04,
    "DOE/NLR/ALLIANCE Kestrel   •   The curve uses peak running requests from the opposite workload as a concurrency proxy.",
    color=ink,
    fontsize=9,
)
fig.savefig(root / "benchmark.png", dpi=160)
