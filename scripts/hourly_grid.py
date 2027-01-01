"""How far does hourly grid carbon intensity move from the annual average we use offline?

    python3 scripts/hourly_grid.py --check        # report matches data/hourly_grid.json
    python3 scripts/hourly_grid.py --write        # rebuild the report
    python3 scripts/hourly_grid.py --import DIR   # rebuild the data from downloads (needs the files below and openpyxl)

DIR holds EIA930_BALANCE_2025_Jul_Dec.csv and EIA930_BALANCE_2026_Jan_Jun.csv from
https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/, and gb.json, a map of half-hour start to
measured gCO2/kWh from https://api.carbonintensity.org.uk/intensity/{from}/{to}. It also holds
egrid2023_data_rev2.xlsx from https://www.epa.gov/egrid/detailed-data, for EPA's figure for each balancing area,
and the two EIA930_BALANCE_2023 files, to compare EIA's fuel mix with EPA's for the same year.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import grid  # noqa: E402

DATA = ROOT / "data/hourly_grid.json"
REPORT = ROOT / "reports/Hourly grid variation.md"
ANNUAL = json.loads((ROOT / "data/annual_intensity.json").read_text())["zones"]
EIA_FILES = ("EIA930_BALANCE_2025_Jul_Dec.csv", "EIA930_BALANCE_2026_Jan_Jun.csv")
EIA_2023_FILES = ("EIA930_BALANCE_2023_Jan_Jun.csv", "EIA930_BALANCE_2023_Jul_Dec.csv")
EPA_FILE = "egrid2023_data_rev2.xlsx"
LB_PER_MWH = 0.45359237   # to g/kWh
# eGRID resource mix columns for a balancing area (BACLPR and so on) -> our fuel names
EPA_FUELS = {"CL": "coal", "OL": "oil", "GS": "gas", "NC": "nuclear", "HY": "hydro", "BM": "biomass", "WI": "wind",
             "SO": "solar", "GT": "geothermal", "OF": "unknown", "OP": "unknown"}
FOSSIL = ("coal", "oil", "gas", "unknown")
BIG_IMPORTER = 0.15       # net imports over demand, above which local generation is a poor guide to what a site uses
WORDS = (("excluding pumped", "hydro"), ("hydropower and pumped", "hydro"), ("pumped", "storage"), ("solar", "solar"), ("wind", "wind"), ("coal", "coal"),
         ("natural gas", "gas"), ("nuclear", "nuclear"), ("petroleum", "oil"), ("storage", "storage"), ("geothermal", "geothermal"))


def fuel(column: str) -> str:
    """Our fuel name for an EIA-930 generation column. Solar and wind with batteries count as solar and wind."""
    name = column.lower()
    return next((f for word, f in WORDS if word in name), "unknown")


def off_by(values: list[float], reference: float) -> float:
    """Typical factor between readings and a reference, in either direction."""
    return math.exp(stats.median(abs(math.log(v / reference)) for v in values))


def summarise(hours: list[tuple[int, float, float]], annual: float) -> dict:
    """hours: (hour of day, gCO2e/kWh, weight)."""
    values = [v for _, v, _ in hours]
    mean = sum(v * w for _, v, w in hours) / sum(w for _, _, w in hours)
    cuts = stats.quantiles(values, n=20)
    by_hour = defaultdict(list)
    for h, v, _ in hours:
        by_hour[h].append(v)
    return {"readings": len(values), "annual_factor": annual, "year_mean": round(mean, 1),
            "p5": round(cuts[0], 1), "p95": round(cuts[-1], 1), "typical_off_year": round(off_by(values, mean), 3),
            "typical_off_annual": round(off_by(values, annual), 3),
            "by_hour": [round(stats.mean(by_hour[h]), 1) for h in range(24)]}


def epa_area(row: dict) -> dict:
    """EPA's measured CO2e rate for one balancing area, with fuel supply and construction added.

    Fossil emissions are scaled by the lifecycle/direct ratio of that area's fuel mix. Other fuels add
    their lifecycle factor. This is how the regional figures in annual_intensity.json were built.
    """
    mix: Counter = Counter()
    for code, kind in EPA_FUELS.items():
        mix[kind] += row[f"BA{code}PR"] or 0.0
    total = sum(mix.values())
    life, direct = grid.FACTORS["lifecycle"], grid.FACTORS["direct"]
    burnt = sum(mix[k] * direct[k] for k in FOSSIL)
    uplift = sum(mix[k] * life[k] for k in FOSSIL) / burnt if burnt else 1.0
    rest = sum(v * life[k] for k, v in mix.items() if k not in FOSSIL) / total
    rate = row["BAC2ERTA"] * LB_PER_MWH
    return {"direct": round(rate, 1), "lifecycle": round(rate * uplift + rest, 1),
            "fossil_scale": round(rate * total / burnt, 3) if burnt else None}


def other_shares(row: dict) -> tuple[float, float]:
    """Biomass and geothermal shares of what EIA's hourly readings call "Other", from EPA's mix for the area."""
    kinds = [max(0.0, row[f"BA{code}PR"] or 0.0) for code in ("BM", "GT", "OF", "OP")]
    total = sum(kinds)
    return (round(kinds[0] / total, 2), round(kinds[1] / total, 2)) if total else (0.0, 0.0)


def generation_columns(head: list[str]) -> list[tuple[int, str]]:
    return [(i, fuel(c)) for i, c in enumerate(head) if "Net Generation (MW) from" in c and "(Adjusted)" in c]


def storage_areas(folder: Path) -> set[str]:
    """Areas whose "Other" goes negative at least half as much as positive, as only storage can."""
    ups, downs = Counter(), Counter()
    zones = {ba: z for z, ba in grid._CODES["eia"].items() if z.startswith("US-")}
    for name in EIA_FILES:
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            cols = [i for i, kind in generation_columns(next(rows)) if kind == "unknown"]
            for row in rows:
                if row[0] in zones:
                    value = sum(number(row[i]) for i in cols)
                    (ups if value > 0 else downs)[zones[row[0]]] += abs(value)
    return {z for z in ups if downs[z] >= 0.5 * ups[z] > 0}


def corrections(folder: Path, epa: dict[str, dict]) -> tuple[dict[str, float], dict[str, tuple[float, float]], set[str]]:
    """The tables in grid.py: how each area's fossil plants compare with our factors, and what its "Other" is."""
    storage = storage_areas(folder)
    areas = {ba: z for z, ba in grid._CODES["eia"].items() if z.startswith("US-") and epa.get(ba, {}).get("BAC2ERTA")}
    mixes: dict[str, Counter] = defaultdict(Counter)
    for name in EIA_2023_FILES:
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            cols = generation_columns(next(rows))
            for row in rows:
                if row[0] in areas:
                    for i, kind in cols:
                        mixes[row[0]][kind] += max(0.0, number(row[i]))
    direct = grid.FACTORS["direct"]
    scales, others = {}, {}
    for ba, zone in sorted(areas.items(), key=lambda a: a[1]):
        row, mix = epa[ba], mixes[ba]
        biomass, geothermal = other_shares(row)
        if (biomass or geothermal) and zone not in storage:
            others[zone] = (biomass, geothermal)
        share = {kind: sum(max(0.0, row[f"BA{c}PR"] or 0.0) for c, k in EPA_FUELS.items() if k == kind) for kind in FOSSIL}
        if sum(share.values()) < 0.05:
            continue
        scale = epa_area(row)["fossil_scale"]
        total = sum(mix.values())
        mix["unknown"] *= 1 - biomass - geothermal
        made, burnt = row["BANGENAN"], sum(mix[k] for k in FOSSIL)
        if all(abs(a / b - 1) <= 0.1 for a, b in ((total, made), (burnt, made * sum(share.values())))):
            fitted = round(row["BAC2ERTA"] * LB_PER_MWH * total / sum(mix[k] * direct[k] for k in FOSSIL), 3)
            scale = fitted if 0.9 <= fitted <= 1.6 else scale
        if 0.9 <= scale <= 1.6:
            scales[zone] = scale
    return scales, others, storage


def read_epa(path: Path) -> dict[str, dict]:
    import openpyxl  # only needed to rebuild the data

    rows = openpyxl.load_workbook(path, read_only=True, data_only=True)["BA23"].iter_rows(values_only=True)
    next(rows)
    codes = next(rows)
    return {row["BACODE"]: row for row in (dict(zip(codes, r, strict=True)) for r in rows) if row["BACODE"]}


def number(text: str) -> float:
    return float(text.replace(",", "") or 0)


def import_data(folder: Path) -> dict:
    epa = read_epa(folder / EPA_FILE)
    scales, others, storage = corrections(folder, epa)
    if (scales, others, storage) != (grid.EIA_FOSSIL_SCALE, grid.EIA_OTHER, grid.EIA_OTHER_STORAGE):
        raise SystemExit(f"Update grid.py first:\nEIA_FOSSIL_SCALE = {scales}\nEIA_OTHER = {others}\nEIA_OTHER_STORAGE = {storage}")
    zones = {ba: z for z, ba in grid._CODES["eia"].items() if z in ANNUAL and z.startswith("US-")}
    hours = defaultdict(list)
    demand: Counter = Counter()
    exports: Counter = Counter()
    for name in EIA_FILES:
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            head = next(rows)
            cols = generation_columns(head)
            used, sent = head.index("Demand (MW) (Adjusted)"), head.index("Total Interchange (MW) (Adjusted)")
            for row in rows:
                zone = zones.get(row[0])
                if not zone:
                    continue
                if row[used] and row[sent]:
                    demand[zone] += number(row[used])
                    exports[zone] += number(row[sent])
                mix: Counter = Counter()
                for i, kind in cols:
                    if value := row[i].replace(",", ""):
                        mix[kind] += max(0.0, float(value))
                intensity = grid._eia_intensity(mix, zone, "lifecycle")
                if intensity:
                    hours[zone].append(((int(row[2]) - 1) % 24, intensity, sum(mix.values())))
    hours["GB"] = [(int(t[11:13]), float(v), 1.0) for t, v in json.loads((folder / "gb.json").read_text()).items() if v]
    summary = {z: summarise(hours[z], ANNUAL[z]["intensity"]) for z in sorted(hours)}
    for ba, zone in zones.items():
        if zone in summary:
            summary[zone] |= {"net_imports": round(-exports[zone] / demand[zone], 3), "epa_2023": epa_area(epa[ba])}
    return {"_meta": {"description": "One year of hourly grid carbon intensity against the annual factor used offline.",
                      "period": "2025-07-01 to 2026-06-30", "fetched": "2027-01-01",
                      "sources": {"US": "https://www.eia.gov/electricity/gridmonitor/ (EIA-930, adjusted generation by fuel)",
                                  "GB": "https://api.carbonintensity.org.uk/ (NESO Carbon Intensity API, CC BY 4.0)",
                                  "EPA": "https://www.epa.gov/egrid/detailed-data (eGRID2023 Rev 2, balancing area sheet BA23)"}},
            "zones": summary}


def report(data: dict) -> str:
    z = data["zones"]
    us = {k: v for k, v in z.items() if k != "GB"}
    spread = {k: v["p95"] / v["p5"] for k, v in z.items()}
    swing = {k: max(v["by_hour"]) / min(v["by_hour"]) for k, v in z.items()}
    ordered = sorted(z, key=lambda k: -z[k]["typical_off_year"])
    widest = max(spread, key=spread.__getitem__)
    level = {k: v["annual_factor"] / v["year_mean"] for k, v in us.items()}
    far = sorted((k for k in level if not 1 / 1.25 <= level[k] <= 1.25), key=lambda k: -level[k])
    epa = {k: v["annual_factor"] / v["epa_2023"]["lifecycle"] for k, v in us.items()}
    regional = [k for k in far if 1 / 1.1 <= us[k]["epa_2023"]["lifecycle"] / us[k]["year_mean"] <= 1.1]
    unclear = [k for k in far if k not in regional and us[k]["epa_2023"]["lifecycle"] > 1.1 * us[k]["year_mean"] and epa[k] > 1]
    close = [k for k in epa if 1 / 1.1 <= epa[k] <= 1.1]
    apart = sorted((k for k in epa if k not in close), key=lambda k: -epa[k])
    importers = [k for k in us if us[k]["net_imports"] > BIG_IMPORTER]
    lines = [
        "# How much does the grid change by the hour?", "",
        "*Generated by `scripts/hourly_grid.py --write` from [`data/hourly_grid.json`](../data/hourly_grid.json).*", "",
        f"Without a live grid key, we use one annual figure per zone. We compared it with a year of hourly readings, {data['_meta']['period']}, "
        f"for {len(us)} US zones and Great Britain. That is {len(z)} of our {len(ANNUAL)} zones.", "",
        f"- **The hour matters a lot in some places and little in others.** A typical hour is {min(v['typical_off_year'] for v in z.values()):.2f} to "
        f"{max(v['typical_off_year'] for v in z.values()):.2f} times off that year's own average, depending on the zone. "
        f"In {widest} the dirtiest hours are {spread[widest]:.1f} times the cleanest (95th against 5th percentile).",
        f"- **Our annual figures also differ from the past year.** {len(far)} of {len(us)} US figures are more than 1.25 times away from the hourly average: "
        + ", ".join(f"{k} ({level[k]:.2f}×)" for k in far) + ". Above 1 means ours is higher.",
        f"- **EPA's figures for each balancing area are a second check.** They use emissions measured in 2023. {len(close)} of our {len(us)} US figures are within 10% of them. "
        f"In {' and '.join(regional)}, EPA's figure is close to the hourly average and ours is not, because ours covers a wider region.",
        *([f"- **In {' and '.join(unclear)}, the two checks disagree.** The hourly average is below EPA's figure by more than 10%, and ours is above both."] if unclear else []), "",
        "Server load still matters more: it moves energy per token by up to 153 times in our readings.", "",
        "| Zone | Our annual figure | Average over the year | 5th to 95th percentile | Typical hour against that average | Typical hour against our figure | Dirtiest over cleanest time of day |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {k} | {z[k]['annual_factor']:.0f} | {z[k]['year_mean']:.0f} | {z[k]['p5']:.0f} to {z[k]['p95']:.0f} | {z[k]['typical_off_year']:.2f}× | "
          f"{z[k]['typical_off_annual']:.2f}× | {swing[k]:.2f}× |" for k in ordered), "",
        "## Is each US figure for the right area?", "",
        "EPA reports by region and by balancing area. A region can be a poor match for the area a site sits in, so we compared both. "
        "The last two columns use the same year, source and method, apart from the area covered.", "",
        "| Zone | Net imports, share of demand | Our annual figure | EPA figure for the balancing area | Ours over EPA |", "|---|---:|---:|---:|---:|",
        *(f"| {k} | {us[k]['net_imports']:.0%} | {us[k]['annual_factor']:.0f} | {us[k]['epa_2023']['lifecycle']:.0f} | {epa[k]:.2f}× |"
          for k in sorted(us, key=lambda k: -abs(math.log(epa[k])))), "",
        "- **Three figures now use the balancing area.** Tennessee (`US-TEN-TVA`) was 501, because its EPA region includes Kentucky utilities outside TVA. "
        "Nevada (`US-NW-NEVP`) and PacifiCorp East (`US-NW-PACE`) were both 354, the Northwest average. The hourly readings point the same way in all three.",
        f"- **PacifiCorp East is probably high for today.** Its figure is {us['US-NW-PACE']['annual_factor']:.0f} for 2023, against an hourly average of {us['US-NW-PACE']['year_mean']:.0f}. "
        "Coal's share there has fallen since 2023. The old 354 was too low on either method.",
        f"- **{len(apart)} still differ by more than 10%:** " + ", ".join(f"{k} ({epa[k]:.2f}×)" for k in apart) + ".",
        f"- **We left big importers alone.** {', '.join(importers)} import more than {BIG_IMPORTER:.0%} of their demand, so local power stations are a poor guide to what a site there uses. "
        "Their figures stay regional.",
        "- **`US-NW-BPAT` is unsettled.** EPA places a coal plant and several gas plants in Bonneville's area. Bonneville's hourly readings show no coal and little gas. "
        "Our 56 is close to the hourly average and well below EPA's figure.", "",
        "## What this can't tell you", "",
        "- US readings cover power generated in each zone, not power imported from its neighbours. In a zone that imports a lot, such as California, that can be quite different from the power people use. "
        "Our annual figures use 2023 data. A gap is not proof that our figure is wrong.",
        f"- Each US area has one correction for its fossil power stations, from EPA's 2023 measurements. It multiplies their emissions by {min(grid.EIA_FOSSIL_SCALE[k] for k in us):.2f} to {max(grid.EIA_FOSSIL_SCALE[k] for k in us):.2f}. "
        "It is the same every hour, so an hour with only old plants running is dirtier than we show.",
        "- Britain's readings include imports but leave out fuel supply and construction emissions. Our figure includes them, so compare its hours with each other and not with our figure.",
        "- EIA counts geothermal and biomass plants as \"Other\" in many areas. We split it with EPA's 2023 mix for the area and keep that split all year. "
        "In California it is mostly batteries, because it goes negative at midday and positive in the evening. We treat it as storage there.",
        "- EIA started listing California's geothermal plants separately on 16 December 2025. Before that they were probably counted as gas, which makes our average there about 3% too high.",
        "- In a few areas EIA and EPA assign different power stations, so our live readings can be 15% to 50% away from EPA's yearly figure: Public Service Company of Colorado and of New Mexico, Duke Energy Progress East, and Sacramento.",
        "- US fuels use the same emission factors as our live readings. Hours are local in the US and UTC in Britain.",
        "- We couldn't get hourly data for the other zones.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--import", dest="folder", type=Path)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.folder:
        DATA.write_text(json.dumps(import_data(args.folder), indent=1) + "\n", encoding="utf-8")
    text = report(json.loads(DATA.read_text(encoding="utf-8")))
    if args.check:
        if REPORT.read_text(encoding="utf-8") != text:
            print("Hourly grid report is stale", file=sys.stderr)
            return 1
        return 0
    REPORT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
