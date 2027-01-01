"""Keep the headline accuracy figures the same everywhere they are published.

data/headline_results.json is built from the MLPerf, light load and router audit studies. --check fails
when that file is stale or when a public page states a different figure.

    python3 scripts/headline_results.py --check
    python3 scripts/headline_results.py --write
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import audit_router_baselines as routing_audit  # noqa: E402
from scripts import validate_light_load as light  # noqa: E402
from scripts import validate_mlperf_power as power  # noqa: E402

DATA = ROOT / "data/headline_results.json"
PAGES = ("README.md", "METHODOLOGY.md", "docs/index.html", "docs/research.html", "docs/tools.html", "docs/calculator.html",
         "docs/llms.txt", "app/public/dashboard.js", "data/report_template.html", "token_carbon.py",
         "reports/Calibration leaderboard.md", "reports/Light load validation.md")


def two(x: float) -> float:
    return float(f"{x:.2g}")


def scenarios(ev: dict, hours: list[dict], idle: float) -> dict:
    """Lowest and highest meter reading over the default at each load, with how many runs or hours it covers."""
    busy = ev["headline"]
    moderate = [1 / r["ratio"] for r in light.load_test()]
    # Below MIN_EXTRA_RATE the server is close to idle, and energy per token has no useful upper limit.
    groups = [s for _, s in light.bins(hours, idle) if s["rate"] >= light.MIN_EXTRA_RATE]
    quiet = [1 / s["ratio"] for s in groups]
    return {"busy": {"times_default": [two(1 / busy["max"]), two(1 / busy["min"])], "runs": busy["runs"], "systems": busy["systems"]},
            "moderate": {"times_default": [two(min(moderate)), two(max(moderate))], "runs": len(moderate)},
            "light": {"times_default": [two(min(quiet)), two(max(quiet))], "hours": sum(s["hours"] for s in groups)}}


def scenario_problems(d: dict, estimator: tuple, dashboard: str, page: str = "app/public/dashboard.js") -> list[str]:
    """Load scenarios in the estimator or a page of the app that differ from the measurements."""
    found = []
    for key, label, lo, hi, where in estimator:
        want = d["load_scenarios"][key]
        if [lo, hi] != want["times_default"] or any(str(v) not in re.findall(r"\d+", where) for k, v in want.items() if k != "times_default"):
            found.append(f"token_carbon.py: the {key} load scenario should give {want}")
        if f'["{label}", {lo:g}, {hi:g}]' not in dashboard:
            found.append(f"{page}: the {key} load scenario differs from token_carbon.py")
    if not math.isclose(float(re.search(r"IDLE_ALLOWANCE = ([\d.]+)", dashboard)[1]), tc.IDLE_OVERHEAD_MID):
        found.append(f"{page}: IDLE_ALLOWANCE differs from token_carbon.py")
    return found


def build() -> dict:
    ev = power.evaluate(power.load())
    h, frozen = ev["headline"], ev["frozen_18"]
    hours = light.usable(light.load())
    idle = stats.median(light.idle_watts(hours))
    month, active = light.score(hours, idle), light.score([x for x in hours if x["tokens"]], idle)
    replay = routing_audit.verify_manifest()
    if replay["status"] != "reproduced":
        raise ValueError(f"Router audit failed offline replay ({replay['status']}). Check the report and manifest.")
    router = replay["headline"]
    return {
        "_meta": {
            "command": "python3 scripts/headline_results.py --write",
            "run_sets": {
                "6": "Power-limited (MaxQ) runs in reports/Wall validation.md. Part of the 18.",
                "18": "Frozen historical comparison in reports/Candidate validation.md. Part of the 21.",
                "21": "Every public MLPerf chat-model power run with a GPU profile, in reports/MLPerf power validation.md.",
            },
            "interval": "t interval on system means. It belongs with system_mean, not run_mean.",
        },
        "busy": {
            "fleet_idle": False, "system_mean_with_idle": round(ev["with_idle"]["system_mean"], 2),
            "runs": h["runs"], "systems": h["systems"], "in_band": h["in_band"],
            "system_mean": round(h["system_mean"], 2), "interval_95": [round(h["low"], 1), round(h["high"], 1)],
            "run_mean": round(h["mean"], 2), "min": round(h["min"], 2), "max": round(h["max"], 2),
        },
        "frozen_18": {"runs": frozen["runs"], "in_band": frozen["in_band"], "run_mean": round(frozen["mean"], 2)},
        "light_load": {
            "fleet_idle": False, "pooled_bins": sum(s["rate"] >= light.MIN_EXTRA_RATE for _, s in light.bins(hours, idle)),
            "hours": month["hours"], "hours_without_requests": month["hours"] - active["hours"],
            "month_times_low": round(1 / month["ratio"], 1), "active_times_low": round(1 / active["ratio"], 1),
        },
        "load_scenarios": scenarios(ev, hours, idle),
        "router": {"models": router["n_models"], "abstained": router["n_abstain"],
                   "threshold": router["threshold"], "overlap_all": router["n_interval_overlaps_all"]},
    }


def problems(name: str, text: str, d: dict) -> list[str]:
    """Figures in one page that disagree with the results file."""
    busy, load, router = d["busy"], d["light_load"], d["router"]
    text = re.sub(r"</?[a-zA-Z!][^>]*>|\*\*|\]\([^)]*\)|\[|\"\s*\n\s*\"", "", text)
    lo, hi = busy["interval_95"]
    found = []

    def expect(pattern: str, *want: str) -> None:
        for m in re.finditer(pattern, text):
            if m.groups() != want:
                found.append(f"{name}: {m[0]!r} should give {', '.join(want)}")

    expect(r"95% interval (\d+\.\d) to (\d+\.\d)", f"{lo:.1f}", f"{hi:.1f}")
    # The absolute number can be right while the stated baseline is wrong.
    for m in re.finditer(r"average[ds]? (?:about )?(?:3[.]8|4)(?:×|x| times) the (?:measured energy|meter|reading)", text):
        if not busy["fleet_idle"] and "before fleet idle" not in text[max(0, m.start() - 120):m.start()]:
            found.append(f"{name}: identify the busy comparison as before fleet idle")
    if "Load decides the direction" in text or "only what the requests added" in text:
        found.append(f"{name}: the observational comparison cannot establish causality")
    # An interval on system means must sit beside the system mean, never the run mean.
    for m in re.finditer(r"95% interval \d", text):
        if f"{busy['system_mean']:.1f}" not in text[max(0, m.start() - 160):m.start()]:
            found.append(f"{name}: the 95% interval belongs with the system average, {busy['system_mean']:.1f}")
    expect(r"(\d+) busy (?:8-GPU |chat |whole-server |server )*(?:MLPerf )?runs", str(busy["runs"]))
    expect(r"(\d+)/21\b", str(busy["in_band"]))
    expect(r"contained (\d+) of the (\d+) readings", str(busy["in_band"]), str(busy["runs"]))
    expect(r"(\d+) of (\d+) meter readings", str(d["frozen_18"]["in_band"]), str(d["frozen_18"]["runs"]))
    expect(r"(\d+) of (\d+) hours had no requests", str(load["hours_without_requests"]), str(load["hours"]))
    expect(r"(\d+) of (\d+) models", str(router["abstained"]), str(router["models"]))
    expect(r"(\d+)[–-](\d+)% of the GPU readings we fitted", *(f"{100 * v:.0f}" for v in tc.RANGE_COVERAGE))
    expect(r"([01]\.\d+) (?:decision )?threshold", f"{router['threshold']:.2f}")
    expect(r"overlaps every alternative for (\d+) models", str(router["overlap_all"]))
    for m in re.finditer(r"about (\d+)(?: times|×|x) too low", text):
        if not any(abs(int(m[1]) / load[k] - 1) < 0.1 for k in ("month_times_low", "active_times_low")):
            found.append(f"{name}: {m[0]!r} matches neither light load figure")
    if re.search(r"85% confidence|confident pick", text):
        found.append(f"{name}: the router score is not a calibrated confidence")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    try:
        d = build()
    except (OSError, KeyError, ValueError) as exc:
        print(f"Could not build headline results: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(d, indent=1) + "\n"
    if args.write:
        DATA.write_text(text, encoding="utf-8")
    bad = [p for name in PAGES for p in problems(name, (ROOT / name).read_text(encoding="utf-8"), d)]
    for page in ("app/public/dashboard.js", "app/src/summary.ts"):
        bad += scenario_problems(d, tc.LOAD_SCENARIOS, (ROOT / page).read_text(encoding="utf-8"), page)
    if not args.write and DATA.read_text(encoding="utf-8") != text:
        bad.insert(0, "data/headline_results.json is stale")
    for p in bad:
        print(p, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
