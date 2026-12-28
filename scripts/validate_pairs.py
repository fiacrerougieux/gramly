#!/usr/bin/env python3
"""When two kinds of GPU run the same model, do our estimates rank them correctly, and is their error shared?

Errors that two hosts share cancel when we compare them. This script measures how much is shared in
public readings, then replays the router's 17 models to see what sharing would change.

    python3 scripts/validate_pairs.py --check
    python3 scripts/validate_pairs.py --write
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import statistics as stats
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import router  # noqa: E402
import token_carbon as tc  # noqa: E402
from scripts import routing_study  # noqa: E402
from scripts import validate_mlperf_power as mlperf  # noqa: E402
from scripts import validate_model as model  # noqa: E402
from scripts.serving_candidate import WORK  # noqa: E402

REPORT = ROOT / "reports/Same model on two GPUs.md"
THRESHOLD = 0.85
Z = 1.645


class Reading(NamedTuple):
    model: str
    setting: tuple  # must match for two readings to be compared
    gpu: str
    load: object
    measured: float
    estimate: float


class Pair(NamedTuple):
    model: str
    gap: float  # log ratio of the two estimates
    truth: float  # log ratio of the two readings
    errors: tuple[float, float]  # log(reading / estimate) for each side

    @property
    def right(self) -> bool:
        return self.gap * self.truth > 0


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def pairs(readings: list[Reading], same_load: bool) -> list[Pair]:
    """Every pair with one model and setting but different GPUs. Skips pairs we estimate as equal."""
    groups = defaultdict(list)
    for r in readings:
        groups[r.model, r.setting].append(r)
    out = []
    for rows in groups.values():
        for a, b in itertools.combinations(rows, 2):
            if a.gpu == b.gpu or (a.load == b.load) != same_load or math.isclose(a.estimate, b.estimate):
                continue
            out.append(Pair(a.model, math.log(a.estimate / b.estimate), math.log(a.measured / b.measured),
                            (math.log(a.measured / a.estimate), math.log(b.measured / b.estimate))))
    return out


def shared(ps: list[Pair]) -> float:
    """Correlation between the two errors in a pair, about one common mean. 1 means it all cancels."""
    errors = [e for p in ps for e in p.errors]
    centre = stats.mean(errors)
    return stats.mean((p.errors[0] - centre) * (p.errors[1] - centre) for p in ps) / stats.pvariance(errors)


def summary(ps: list[Pair]) -> dict:
    by = defaultdict(list)
    for p in ps:
        by[p.model].append(p.right)
    return {"n": len(ps), "right": sum(p.right for p in ps), "models": len(by),
            "by_model": stats.mean(stats.mean(v) for v in by.values()), "shared": shared(ps)}


def mlenergy(dense: bool) -> list[Reading]:
    out = []
    for r in read("data/mlenergy_v3.json")["rows"]:
        name = r["openrouter_id"]
        if (r["is_dense"] != dense or r["basis"] != "gpu_measured" or r.get("known_artefact") or not 16 <= r["max_num_seqs"] <= 256
                or not (dense or name in tc.MOE_ROUTING)):
            continue
        band = model.gpu_band_j(name, float(r["total_params_b"]), float(r["active_params_b"]), int(round(r.get("avg_output_len") or 400)), 300,
                                tc.QUANT_TO_BITS[r["precision"]], r["gpu_model"].lower())
        out.append(Reading(name, (r["task"], r["precision"]), r["gpu_model"], r["max_num_seqs"], r["energy_per_token_joules"], band[1]))
    return out


def inferencex() -> list[Reading]:
    """Median and quartile operating points. The quartiles stand in for hosts at different load."""
    hardware, out = read("data/provider_hardware.json")["hardware"], []
    for name, entry in read("data/inferencex_power.json")["models"].items():
        if name not in tc.MOE_ROUTING:
            continue
        for r in entry["rows"]:
            if r["gpu_family"] in hardware and model.measured_ix_gpu(r):
                band = model.gpu_band_j(name, *tc.MODELS[name], 1000, 1000 if r["scenario"] == "1k/1k" else 8000,
                                        tc.QUANT_TO_BITS[r["precision"]], r["gpu_family"])
                out += [Reading(name, (r["scenario"], r["precision"]), r["gpu_family"], q, r[f"gpu_j_{q}"], band[1]) for q in ("p25", "p50", "p75")]
    return out


def servers() -> list[Reading]:
    return [Reading(r["workload"], (r["scenario"],), r["gpu"], "full", mlperf.measured_j(r), mlperf.band(r)[1])
            for r in mlperf.load() if r["workload"] in WORK]


def tests() -> dict[str, dict]:
    dense, moe, ix = mlenergy(True), mlenergy(False), inferencex()
    ends = [r for r in ix if r.load != "p50"]
    return {"dense_same": summary(pairs(dense, True)), "moe_same": summary(pairs(moe, True)),
            "ix_same": summary(pairs([r for r in ix if r.load == "p50"], True)), "wall_same": summary(pairs(servers(), True)),
            "dense_other": summary(pairs(dense, False)), "moe_other": summary(pairs(moe, False)), "ix_other": summary(pairs(ends, False))}


def spread(low: float, mid: float, high: float) -> float:
    return max(math.log(mid / low), math.log(high / mid)) / Z


def score(a, b, share: float, location_known: bool) -> float:
    """The router's score with a chosen share of energy error cancelled, and location kept or removed.

    The middle figures stay the same. "Known" therefore means that each host really is at its middle figure.
    """
    ea, eb = (spread(s.it_wh_low, s.it_wh_mid, s.it_wh_high) for s in (a, b))
    variance = ea**2 + eb**2 - 2 * share * ea * eb
    if not location_known:
        variance += sum(spread(s.intensity_low * s.pue_low, s.intensity_mid * s.pue, s.intensity_high * s.pue_high) ** 2 for s in (a, b))
    gap = math.log(b.carbon_g_mid / a.carbon_g_mid)
    if variance < 1e-15:
        return 0.5 if abs(gap) < 1e-9 else float(gap > 0)
    return 0.5 * (1 + math.erf(gap / math.sqrt(2 * variance)))


def choices(groups: dict) -> dict[str, list]:
    """Models with a real choice between hosts, leaving out other listings of the leader's own host."""
    return {name: [s[0], *(b for b in s[1:] if not router.same_listing(s[0], b))] for name, s in groups.items()
            if not all(router.same_listing(s[0], b) for b in s[1:])}


def replay(groups: dict, share: float, location_known: bool) -> tuple[int, int]:
    """Models whose leader clears the score, then those whose lead moderate load could not reverse."""
    clear = [s for s in groups.values() if all(score(s[0], b, share, location_known) >= THRESHOLD for b in s[1:])]
    safe = [s for s in clear if all((c := tc.load_check(s[0].carbon_g_mid, b.carbon_g_mid)) and c["holds_at_moderate_load"] for b in s[1:])]
    return len(clear), len(safe)


def report() -> str:
    t, groups = tests(), routing_study.inputs()[0]
    real = choices(groups)
    one = [name for name in groups if name not in real]
    same, other = ([t[k] for k in t if k.endswith(end)] for end in ("_same", "_other"))
    pct = [s["right"] / s["n"] for s in same], [s["right"] / s["n"] for s in other]
    measured = t["dense_same"]["shared"]
    cases = [("Nothing shared, locations as published", 0.0, False), (f"{measured:.0%} shared, the most we measured", measured, False),
             ("All shared", 1.0, False), ("Nothing shared, locations known", 0.0, True),
             (f"{measured:.0%} shared, locations known", measured, True), ("All shared, locations known", 1.0, True)]
    runs = [(label, *replay(real, s, known)) for label, s, known in cases]

    def line(label, fitted, s):
        return f"| {label} | {fitted} | {s['right']} of {s['n']} ({s['right'] / s['n']:.0%}) | {s['models']} | {s['by_model']:.0%} | {s['shared']:.2f} |"

    head = ["| Readings | Used to fit? | Pairs ranked correctly | Models | Average per model | Error shared |", "|---|---|---:|---:|---:|---:|"]
    return "\n".join([
        "# Do we rank two GPUs correctly when they run the same model?", "",
        f"**Usually, if both are equally loaded: {min(pct[0]):.0%} to {max(pct[0]):.0%} of pairs. If their load differs, {min(pct[1]):.0%} to {max(pct[1]):.0%}, not far from a coin toss.** "
        "Hosts do not publish their load, so the router is right to be cautious. No estimates or picks change here.", "",
        "Two hosts running one model share some of our error, such as a wrong guess about the model. Shared error cancels when we compare them. "
        "Here we measure how much is shared, and whether it would let the router make more picks.", "",
        "## At the same load", "", *head,
        line("ML.ENERGY, dense models, H100 against B200", "Yes", t["dense_same"]),
        line("ML.ENERGY, mixture-of-experts, H100 against B200", "Yes", t["moe_same"]),
        line("InferenceX, mixture-of-experts, nine GPU types", "Yes", t["ix_same"]),
        line("MLPerf chat runs, whole server", "No, but informed the design", t["wall_same"]), "",
        "Same load means the same limit on requests at once (ML.ENERGY), the middle of each test's settings (InferenceX), or a full server (MLPerf). "
        "Error shared is the correlation between the two errors: 1 means they cancel completely, and 0 means they do not cancel at all.", "",
        "## At different loads", "", *head,
        line("ML.ENERGY, dense models, H100 against B200", "Yes", t["dense_other"]),
        line("ML.ENERGY, mixture-of-experts, H100 against B200", "Yes", t["moe_other"]),
        line("InferenceX, mixture-of-experts, nine GPU types", "Yes", t["ix_other"]), "",
        "For ML.ENERGY this covers every pair with different limits from 16 to 256 requests at once. For InferenceX it sets the lower quartile of one GPU's settings against the upper quartile of the other's. That pushes the two errors apart, which is why its shared figure is so low.", "",
        "The estimate does not know the load, so load adds a separate error to each side. The shared part no longer helps.", "",
        "## Would sharing error give more picks?", "",
        f"The router makes no pick for any of the {len(groups)} models in the [audit](Router%20baseline%20audit.md). "
        f"For {len(one)} of them there is only one host, listed at several prices, so there is nothing to choose: {', '.join(f'`{x}`' for x in one)}. For the other {len(real)} we changed two assumptions:", "",
        "| Assumption | Models that pass the score | Also safe from moderate load |", "|---|---:|---:|",
        *(f"| {label} | {a} of {len(real)} | {b} of {len(real)} |" for label, a, b in runs), "",
        f"- **Cancelling energy error alone gives {runs[2][1]} picks, even if all of it cancels.** What remains is where the hosts run.",
        f"- **Knowing where hosts run is not enough either.** It gives {runs[3][2]} on its own, and {runs[4][2]} with the most sharing we measured.",
        "- **So the missing facts are location and load.** Hosts would need to publish both.", "",
        "Known location means each host really is at our middle grid figure. The load rule asks for a lead bigger than the spread in our readings at moderate load. "
        "The replay skips the router's other checks, such as different precision, so real picks could be fewer.", "",
        "## What this cannot show", "",
        "- **A success rate for the router.** Its hosts differ in software, precision and region as well as GPU. Nobody has metered two of them on the same work.",
        "- **A blind test.** We fitted the GPU sets, so new pairs may do worse. The MLPerf pairs cover only a few servers, compared with each other several times.",
        "- **Many separate cases.** ML.ENERGY only compares H100 with B200, and our estimate always puts the B200 lower. Those pairs mostly test that one call.",
        "- **Ties.** Pairs we estimate as equal are left out, such as H100 against H100 NVL.", "",
        "Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_pairs.py --write`. Sources and licences are in [`DATA_LICENSES.md`](../DATA_LICENSES.md).",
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
        print("Same model on two GPUs report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
