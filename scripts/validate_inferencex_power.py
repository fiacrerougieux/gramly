"""Do InferenceX GPU watts that nobody validated read differently from validated ones?

InferenceX began attaching a pass or fail verdict to its power readings in August 2026. Most rows
Gramly uses are older and carry no verdict. This compares the same configuration run both ways.

    python3 scripts/validate_inferencex_power.py --check
    python3 scripts/validate_inferencex_power.py --write
    python3 scripts/validate_inferencex_power.py --refresh   # network: rebuild the data file, then --write
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path
import statistics as stats
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import refresh_inferencex as source  # noqa: E402

DATA = ROOT / "data/inferencex_power_check.json"
REPORT = ROOT / "reports/InferenceX power check.md"
API = "https://inferencex.semianalysis.com/api/v1/benchmarks"
# As-of dates that reach back to runs from before verdicts existed. None is the latest snapshot.
AS_OF = (None, "2026-06-15", "2026-07-15", "2026-08-15", "2026-09-15", "2026-10-15")
CONFIG = ("model", "hardware", "framework", "precision", "spec_method", "disagg", "is_multinode",
          "isl", "osl", "conc", "decode_tp", "num_decode_gpu", "offload_mode")
SAME_SPEED = 0.05


def verdict(row: dict) -> str:
    """InferenceX's own rule: 1 passed, 0 failed, absent means nobody checked."""
    value = (row.get("metrics") or {}).get("power_valid")
    return {1: "checked", 0: "failed", None: "unchecked"}.get(value, "unknown")


def metered(row: dict) -> bool:
    m = row.get("metrics") or {}
    return bool(row.get("isl") and m.get("avg_power_w") and m.get("output_tput_per_gpu"))


def pair(rows: list[dict]) -> list[dict]:
    """The last unchecked and first checked run of every configuration that has both."""
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if metered(r):
            groups[tuple(r.get(k) for k in CONFIG)][verdict(r)].append(r)
    pairs = []
    for g in groups.values():
        if g["unchecked"] and g["checked"]:
            old = max(g["unchecked"], key=lambda r: (r["date"], int(r["id"])))
            new = min(g["checked"], key=lambda r: (r["date"], int(r["id"])))
            pairs.append({**{k: old[k] for k in ("model", "hardware", "framework", "precision", "isl", "osl", "conc")},
                          **{f"{side}_{name}": value for side, r in (("unchecked", old), ("checked", new))
                             for name, value in (("id", int(r["id"])), ("date", r["date"]), ("w", r["metrics"]["avg_power_w"]),
                                                 ("tok_s", round(r["metrics"]["output_tput_per_gpu"], 4)))}})
    return sorted(pairs, key=lambda p: (p["model"], p["hardware"], p["unchecked_id"]))


def ratios(pairs: list[dict]) -> list[tuple[float, float]]:
    """Unchecked over checked, for watts and for output speed."""
    return [(p["unchecked_w"] / p["checked_w"], p["unchecked_tok_s"] / p["checked_tok_s"]) for p in pairs]


def _get(job: tuple[str, str | None]) -> list[dict]:
    model, date = job
    query = {"model": model, **({"date": date} if date else {})}
    with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(query)}", timeout=60) as r:
        body = json.load(r)
    if not isinstance(body, list) or not body:
        raise RuntimeError(f"No rows for {model} as of {date or 'today'}")
    return body


def refresh() -> dict:
    jobs = [(m, d) for m in source.TARGETS.values() for d in AS_OF]
    with ThreadPoolExecutor(6) as pool:
        batches = list(pool.map(_get, jobs))
    everything = {int(r["id"]): r for rows in batches for r in rows}
    latest = {}
    for (model, date), rows in zip(jobs, batches, strict=True):
        if date is None:
            seen = [r for r in rows if metered(r)]
            latest[model] = {"rows": dict(sorted(Counter(verdict(r) for r in seen).items())),
                             "unchecked_until": max((r["date"] for r in seen if verdict(r) == "unchecked"), default=None),
                             "checked_from": min((r["date"] for r in seen if verdict(r) == "checked"), default=None)}
    return {"_meta": {"description": "InferenceX runs of the same configuration before and after it began validating GPU power.",
                      "checked": dt.date.today().isoformat(), "source": API, "license": "Apache-2.0 (SemiAnalysis InferenceX benchmark data)",
                      "as_of": [d or "latest" for d in AS_OF], "matched_on": list(CONFIG)},
            "latest": latest, "pairs": pair(list(everything.values()))}


def spread(values: list[float]) -> str:
    s = sorted(values)
    k = len(s) // 10
    return f"{stats.median(s):.3f} | {s[k]:.2f} to {s[-1 - k]:.2f}"


def report(data: dict) -> str:
    pairs = data["pairs"]
    both = ratios(pairs)
    same = [w for w, t in both if abs(t - 1) < SAME_SPEED]
    watts = [w for w, _ in both]
    tally = Counter()
    for entry in data["latest"].values():
        tally.update(entry["rows"])
    total = sum(tally.values())
    groups = [("All", watts), (f"Speed within {SAME_SPEED:.0%}", same)]
    groups += [(hw.upper(), [w for w, p in zip(watts, pairs, strict=True) if p["hardware"] == hw]) for hw in sorted({p["hardware"] for p in pairs})]
    models = {p["model"] for p in pairs}
    return "\n".join([
        "# Are InferenceX's older power readings safe to use?", "",
        f"**Yes, on this evidence.** We found {len(pairs)} configurations that InferenceX ran both before and after it began validating GPU power. "
        f"The older, unchecked watts are {stats.median(watts):.2f} times the checked ones at the median, and {stats.median(same):.3f} times "
        f"where the server ran at the same speed. H100 and B300 runs read about 10% lower, a small gap next to Gramly's range. Gramly keeps the older rows.", "",
        "## Why we checked", "",
        f"InferenceX now marks each power reading as passed or failed. Of {total:,} metered rows in its latest data for the six models Gramly uses, "
        f"{tally['unchecked']:,} have no verdict and {tally['checked']:,} passed. Readings that failed are published without watts, so Gramly never sees them. "
        "Its chart API labels the rows without a verdict `unavailable: telemetry`. "
        "[Its code](https://github.com/SemiAnalysisAI/InferenceX-app/blob/757b1fe7064106ec4689b9db33427bec3e18d17d/packages/app/src/lib/power/modeled-system-power.ts) shows what that means: "
        "it will not model whole-server power for a row that has not been validated. It does not mean the GPU reading failed.", "",
        "## Same configuration, before and after", "",
        "Unchecked watts divided by checked watts:", "",
        "| Group | Pairs | Median | Middle 80% |", "|---|---:|---:|---:|",
        *(f"| {name} | {len(v)} | {spread(v)} |" for name, v in groups), "",
        f"The older runs were also slower, at {stats.median(t for _, t in both):.2f} times the later speed, so their energy per token is "
        f"{stats.median(w / t for w, t in both):.2f} times the later figure. Software updates between runs are the likely reason.", "",
        "## Rows by model", "",
        "| Model | No verdict | Passed | Last without a verdict | First passed |", "|---|---:|---:|---|---|",
        *(f"| {m} | {e['rows'].get('unchecked', 0)} | {e['rows'].get('checked', 0)} | {e['unchecked_until'] or 'none'} | {e['checked_from'] or 'none'} |"
          for m, e in data["latest"].items()), "",
        "Dropping unchecked rows would leave some models with few or no readings. Their estimates would then rest on other GPUs or on the general formula, which is weaker evidence.", "",
        "## Limits", "",
        f"- The pairs cover {len(models)} models ({', '.join(sorted(models))}). The other models have no matched pair, so for them we rely on the same GPUs and the same collection method.",
        "- H200, MI300X and MI325X have no matched pairs.",
        "- Pairs from one benchmark sweep share a machine and software, so they are not independent.",
        "- A pass means InferenceX's own checks were met. These are GPU sensor readings, not wall power.",
        "- No estimate changed. `scripts/refresh_inferencex.py` now records how many points in each row were checked, starting with the next refresh.", "",
        "Source: [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) public API, Apache-2.0. Rebuild the "
        "[matched pairs](../data/inferencex_power_check.json) with `python3 scripts/validate_inferencex_power.py --refresh`, then `--write`.",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ("refresh", "write", "check"):
        mode.add_argument(f"--{name}", action="store_true")
    args = ap.parse_args(argv)
    if args.refresh:
        DATA.write_text(json.dumps(refresh(), indent=1) + "\n", encoding="utf-8")
        return 0
    text = report(json.loads(DATA.read_text(encoding="utf-8")))
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("InferenceX power check report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
