#!/usr/bin/env python3
"""How often do our ranges hold the reading, counting each model or server once?

Runs on one server, or settings of one model, are not independent. This script regroups scores that
other scripts already make, then tests the simplest range that respects the grouping: leave one server
out, and build a Student t range from the average error of each remaining server.

    python3 scripts/validate_ranges.py --check
    python3 scripts/validate_ranges.py --write
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import validate_mlperf_power as mlperf  # noqa: E402
from scripts import validate_model as model  # noqa: E402
from scripts import validate_sweetspot as sweetspot  # noqa: E402
from scripts import validate_tsinghua as tsinghua  # noqa: E402
from scripts.serving_candidate import WORK, Case, estimate  # noqa: E402

REPORT = ROOT / "reports/Range check.md"
NOMINAL = 0.90
# Student t quantiles for a two-sided 90% range, by degrees of freedom.
T90 = {4: 2.132, 5: 2.015}
Z90 = 1.645


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def share(groups: dict[str, list[bool]]) -> dict:
    """Readings inside the range, pooled and with each group counted once."""
    each = [stats.mean(v) for v in groups.values()]
    return {"hits": sum(map(sum, groups.values())), "n": sum(map(len, groups.values())), "groups": len(groups),
            "by_group": stats.mean(each), "all_in": sum(x == 1 for x in each), "none_in": sum(x == 0 for x in each)}


def grouped(pairs) -> dict[str, list[bool]]:
    out = defaultdict(list)
    for name, inside in pairs:
        out[name].append(bool(inside))
    return dict(out)


def fitted() -> dict[str, dict]:
    """The five GPU sets behind RANGE_COVERAGE. All of them helped to fit the estimate."""
    points = model.boundary_points(read("data/mlenergy_v3.json")["rows"], read("data/inferencex_power.json")["models"],
                                   read("data/provider_hardware.json")["hardware"])
    return {k: share(grouped((name, lo <= m <= hi) for name, m, lo, _, hi in v)) for k, v in points.items()}


def outside() -> dict[str, dict]:
    """GPU tests that set none of the numbers in the estimate being scored."""
    rows = sweetspot.score(read("data/frozen_predictions.json"), read("data/sweetspot_h100.json"))
    return {"sweetspot_7b_up": share(grouped((r["model"], r["inside"]) for r in rows if r["size"] >= 7)),
            "tsinghua": share(grouped((r["id"], r["inside"]) for r in tsinghua.score(tsinghua.load())))}


def outside_rate(tests: dict[str, dict]) -> float:
    return sum(t["hits"] for t in tests.values()) / sum(t["n"] for t in tests.values())


def servers() -> list[dict]:
    """The 21 busy MLPerf chat runs, with log(reading / estimate) for two estimators."""
    rows = mlperf.load()
    vendors = {r["submitter"] for r in rows}
    refs = [x for x in mlperf.candidate.references(read("reports/Throughput references.json")) if x.vendor not in vendors]
    out = []
    for r in rows:
        if r["workload"] in WORK:
            low, mid, high = mlperf.band(r)
            read_j = mlperf.measured_j(r)
            forecast = estimate(Case(r["gpu"], r["workload"], r["scenario"], r["cap_w"]), refs)
            out.append({"system": r["system"], "inside": low <= read_j <= high,
                        "default": math.log(read_j / mid), "forecast": math.log(read_j / forecast)})
    return out


def hybrid_by_system() -> dict[str, list[bool]]:
    """The nominal 90% ranges in the hybrid experiment, regrouped by server."""
    names = {(r["gpu"], r["workload"], r["scenario"]): r["system"] for r in mlperf.load() if r["in_frozen_18"]}
    return grouped((names[r["gpu"], r["workload"], r["mode"]],
                    r["interval"]["energy"][0] <= r["actual"]["energy"] <= r["interval"]["energy"][1])
                   for r in read("reports/Hybrid validation.json")["rows"])


def t_range(means: list[float], normal: bool = False) -> tuple[float, float]:
    """A 90% range for the average error of one new server, given the average error of each known one."""
    k, centre, spread = len(means), stats.mean(means), stats.stdev(means)
    half = Z90 * spread if normal else T90[k - 1] * math.sqrt(1 + 1 / k) * spread
    return centre - half, centre + half


def leave_one_out(rows: list[dict], key: str, normal: bool = False) -> dict:
    systems = defaultdict(list)
    for r in rows:
        systems[r["system"]].append(r[key])
    means = {k: stats.mean(v) for k, v in systems.items()}
    runs, averages, widths = 0, 0, []
    for name, values in systems.items():
        low, high = t_range([m for k, m in means.items() if k != name], normal)
        runs += sum(low <= x <= high for x in values)
        averages += low <= means[name] <= high
        widths.append(high - low)
    low, high = t_range(list(means.values()), normal)
    return {"runs": runs, "n": len(rows), "systems": averages, "k": len(systems), "width": math.exp(stats.mean(widths)),
            "low": math.exp(low), "high": math.exp(high)}


def at_most(hits: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(hits + 1))


def servers_needed(truth: float, power: float = 0.8, level: float = 0.05) -> int:
    """Fewest independent servers that would expose `truth` coverage behind a nominal 90% range."""
    if truth >= NOMINAL:
        raise ValueError("A range that holds its nominal share has nothing to expose")
    n = 1
    while True:
        n += 1
        cut = max((h for h in range(n + 1) if at_most(h, n, NOMINAL) <= level), default=None)
        if cut is not None and at_most(cut, n, truth) >= power:
            return n


def report() -> str:
    fit, out, rows, hybrid = fitted(), outside(), servers(), hybrid_by_system()
    wall = share(grouped((r["system"], r["inside"]) for r in rows))
    h = share(hybrid)
    k = wall["groups"]
    fc, fc_z, df, df_z = (leave_one_out(rows, key, z) for key in ("forecast", "default") for z in (False, True))
    need = math.ceil(NOMINAL / (1 - NOMINAL) - 1e-9)

    def line(label, used, unit, s):
        return (f"| {label} | {used} | {s['hits']} of {s['n']} ({s['hits'] / s['n']:.0%}) | {s['groups']} {unit} | {s['by_group']:.0%} "
                f"| {s['all_in']} | {s['none_in']} |")

    def test(label, s):
        return f"| {label} | {s['runs']} of {s['n']} | {s['systems']} of {s['k']} | {s['width']:.1f}× |"

    return "\n".join([
        "# How often our ranges hold the reading", "",
        f"Our GPU energy ranges held {min(s['hits'] / s['n'] for s in fit.values()):.0%} to {max(s['hits'] / s['n'] for s in fit.values()):.0%} of the GPU readings we used to fit them. The ML.ENERGY groups are chats with a limit of 16 to 256 requests at once. "
        "With every task and limit counted, they fall to about 52% to 73%. "
        f"**On GPU readings we did not fit, they held {outside_rate(out):.0%}.** On busy whole servers they held {wall['hits']} of {wall['n']}. No estimates change here.", "",
        "Runs on one server, or settings of one model, tend to miss together. So we also count each model or server once.", "",
        "## The default range", "",
        "| Test | Used to fit? | Readings inside | Groups | Average share per group | Groups all inside | Groups all outside |",
        "|---|---|---:|---:|---:|---:|---:|",
        line("ML.ENERGY, dense models, H100 GPU", "Yes", "models", fit["dense_h100_B16_256"]),
        line("ML.ENERGY, dense models, B200 GPU", "Yes", "models", fit["dense_b200_B16_256"]),
        line("ML.ENERGY, mixture-of-experts, H100 GPU", "Yes", "models", fit["moe_h100_B16_256"]),
        line("ML.ENERGY, mixture-of-experts, B200 GPU", "Yes", "models", fit["moe_b200_B16_256"]),
        line("InferenceX, mixture-of-experts, GPU", "Yes", "models", fit["inferencex_moe_tier4_p50"]),
        line("SweetSpot, 7B and over, H100 GPU", "No, predicted first", "models", out["sweetspot_7b_up"]),
        line("Tsinghua benchmark, GPU", "No, but seen before scoring", "models", out["tsinghua"]),
        line("MLPerf chat runs, whole server", "No, but informed the design", "servers", wall), "",
        "SweetSpot models under 7B are left out. We changed the formula because of those readings, so they no longer test it. "
        "The frozen prediction held 61 of 392 of them ([report](SweetSpot%20GPU%20validation.md)).", "",
        "## Where the 12 of 18 came from", "",
        f"The [hybrid experiment](Hybrid%20validation.md) gave ranges meant to hold 90% of readings, and they held {h['hits']} of {h['n']}. "
        f"The runs come from {h['groups']} servers, so this is not {h['n']} separate tests.", "",
        "| Server | Runs inside |", "|---|---:|",
        *(f"| {name} | {sum(v)} of {len(v)} |" for name, v in sorted(hybrid.items())), "",
        "Every miss is Llama 2 70B on an H100 server. Those servers had the narrowest ranges, because the errors on the other GPUs were smaller. "
        "It is one repeated failure on one GPU family, and not six chance misses.", "",
        "## A simple range from few servers", "",
        "For each server we average the error of its runs. We leave one server out, take the average and spread of the others, and use a Student t range, "
        "which is wider than a normal one when there are few servers. Then we see if the server left out falls inside.", "",
        "| Estimate and range | Runs inside | Server averages inside | Average width, high ÷ low |", "|---|---:|---:|---:|",
        test("Loaded-server forecast, t range", fc), test("Loaded-server forecast, normal range", fc_z),
        test("Default, t range", df), test("Default, normal range", df_z), "",
        f"With all {fc['k']} servers, the average reading on a new busy server would be {fc['low']:.2f} to {fc['high']:.2f} times the loaded-server forecast, "
        f"or {df['low']:.2f} to {df['high']:.2f} times the default. The forecast needs to know the GPU, the workload and that the server is full.", "",
        "This is a first check, and not a guarantee. The range is for a server's average, so single runs can fall outside it more often. "
        "We had seen these runs when we designed the forecast. The servers also share GPUs, models and software, so they are less varied than the number suggests.", "",
        f"## What {k} servers cannot show", "",
        f"- **A 90% range without assuming a distribution.** Taking the largest error from {k} servers gives at most {k / (k + 1):.0%}, if a new server is like the old ones. With {need}, that average reaches 90%. To be 95% sure that a range really holds 90%, it takes {math.ceil(math.log(0.05) / math.log(0.9))}.",
        f"- **Whether a range works.** If ranges meant to hold 90% really held two thirds, it would take {servers_needed(0.67)} independent servers to notice four times in five. If they held 75%, it would take {servers_needed(0.75)}.",
        "- **Anything about new kinds of hardware or quiet servers.** All of these are busy eight-GPU NVIDIA machines.", "",
        "One more server tells us more than more runs on these.", "",
        "Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_ranges.py --write`. Sources and licences are in the linked reports and [MLPerf power validation](MLPerf%20power%20validation.md).",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report()
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:
        print("Range check report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
