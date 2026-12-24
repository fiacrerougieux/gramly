#!/usr/bin/env python3
"""Build the provider disclosure scorecard from data/disclosure.json and the estimator.

For each provider it records the hand grades (with evidence) and three estimates of one
reference request, so the page can show what disclosure buys:

  name_only  the provider's name and nothing else: worldwide grid mix, default PUE band,
             fleet-average hardware.
  today      only what the provider itself publishes, per its grades: location at grade >= 2
             uses its region or zone list, grade 1 its declared country, grade 0 the worldwide
             mix; PUE at grade >= 1 uses its published figure (per region at grade >= 2);
             hardware at grade >= 1 uses its stated fleet mix.
  full       as if location, PUE and hardware were all disclosed for this request: one zone,
             one PUE, one chip. The energy model's own band remains; a metered per-request
             figure (grade 3) would replace it with the provider's number.

The reference request is the same for every row (REF below), so rows compare infrastructure
disclosure on equal terms. Whether a provider's own closed models can be estimated at all is
the separate model_size grade.

Writes data/scorecard.json and data/scorecard.csv. Deterministic and offline: grid lookups use
the sourced annual intensities, never live APIs.

Usage:
    python3 scripts/scorecard.py           # rebuild outputs
    python3 scripts/scorecard.py --check   # exit 1 if outputs are stale
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts.sync_web_constants import CLOUD_MAP  # noqa: E402

DISCLOSURE = ROOT / "data" / "disclosure.json"
OUT_JSON = ROOT / "data" / "scorecard.json"
OUT_CSV = ROOT / "data" / "scorecard.csv"

CRITERIA = ["location", "pue", "hardware", "model_size", "per_request_energy", "accounting", "water_embodied", "training"]
# Impact weights reflecting each criterion's leverage on per-request CO2e uncertainty:
# model_size / per_request_energy (10-30x) and location (5-15x) carry 4x; hardware (2-4x) carries 2x;
# PUE (1.1-1.3x), accounting, water/embodied and training carry 1x.
CRITERIA_WEIGHTS = {
    "location": 4,
    "pue": 1,
    "hardware": 2,
    "model_size": 4,
    "per_request_energy": 4,
    "accounting": 1,
    "water_embodied": 1,
    "training": 1,
}
REF = {"model": "openai/gpt-oss-120b", "tokens_prompt": 500, "tokens_completion": 500}
SC = "__scorecard__"


def _dcs() -> dict:
    return {k.replace(":", "-"): {"zoneKey": v} for k, v in CLOUD_MAP.items()}


def _grade(e: dict, crit: str) -> int:
    g = e.get("grades", {}).get(crit, {}).get("g")
    return g if isinstance(g, int) else 0


def _real_zones(name: str) -> list[str]:
    hit = tc.provider_zones(name)
    return list(hit[0]) if hit else list(tc._DB["groups"]["GLOBAL"])


def _run(entry: dict | None, hw_defaults: dict | None, *, zones=None, pue=None, hardware=None) -> dict:
    """Footprint of REF under a synthetic provider; returns grams and the inputs used."""
    pz = dict(tc.PROVIDER_ZONES)
    hwd = copy.deepcopy(tc.PROVIDER_HARDWARE)
    if entry is not None:
        pz[SC] = entry
    if hw_defaults is not None:
        hwd.setdefault("provider_defaults", {})[SC] = hw_defaults
    gen = {"model": REF["model"], "provider_name": SC if entry is not None else "Unknown provider",
           "tokens_prompt": REF["tokens_prompt"], "tokens_completion": REF["tokens_completion"]}
    with mock.patch.object(tc, "PROVIDER_ZONES", pz), mock.patch.object(tc, "PROVIDER_HARDWARE", hwd), \
            mock.patch("grid.intensity", return_value=None), mock.patch("grid.data_centers", return_value=_dcs()):
        fp = tc.footprint(gen, zones=zones, pue=pue, hardware=hardware)
    emb = fp.embodied_g
    return {"energy_method": fp.provenance["energy_method"],
            "lo": round(fp.usage_g_low + emb, 5), "mid": round(fp.usage_g_mid + emb, 5),
            "hi": round(fp.usage_g_high + emb, 5),
            "zones": sorted({z["zone"] for z in fp.zones}), "pue": [round(x, 3) for x in fp.pue_band]}


def bars(label: str, e: dict) -> dict:
    name = e.get("zones_key", label)  # provider_zones.json / provider_hardware.json key
    real = tc.PROVIDER_ZONES.get(name, {})
    loc, pue_g, hw_g = _grade(e, "location"), _grade(e, "pue"), _grade(e, "hardware")

    name_only = _run({"zones": ["@GLOBAL"], "confidence": "unknown"}, None)

    if loc >= 2:
        t_zones = _real_zones(name)
    elif loc == 1:
        t_zones = list(e.get("country_zones") or _real_zones(name))
    else:
        t_zones = ["@GLOBAL"]
    t_entry = {"zones": t_zones, "confidence": "official"}
    if pue_g >= 1:
        for k in ("pue", "pue_band"):
            if k in real:
                t_entry[k] = real[k]
        if pue_g >= 2 and "pue_by_zone" in real:
            t_entry["pue_by_zone"] = real["pue_by_zone"]
    pdef = tc.PROVIDER_HARDWARE.get("provider_defaults", {}).get(name) if hw_g >= 1 else None
    today = _run(t_entry, pdef)

    # Full: one zone (the median-intensity candidate of the provider's real list), one PUE, one chip.
    cands = _real_zones(name)
    with mock.patch("grid.intensity", return_value=None), mock.patch("grid.data_centers", return_value=_dcs()):
        scored = [(tc.grid_intensity(z)["carbonIntensity"], z) for z in cands]
    scored = sorted((i, z) for i, z in scored if i is not None)
    one_zone = scored[(len(scored) - 1) // 2][1] if scored else "US-MIDA-PJM"
    band, _ = tc.provider_pue_band(name if name in tc.PROVIDER_ZONES else None, zones=[one_zone])
    full_pdef = tc.PROVIDER_HARDWARE.get("provider_defaults", {}).get(name) or tc.PROVIDER_HARDWARE.get("global_fallback", {})
    mix = full_pdef.get("large_moe") or {}
    if isinstance(mix, str):
        mix = {mix: 1.0}
    elif isinstance(mix, list):
        mix = {k: v for k, v in mix}
    # Largest share; a tie goes to the chip listed last (fleet mixes list older chips first).
    chip = max(enumerate(mix.items()), key=lambda t: (t[1][1], t[0]))[1][0] if mix else "h100"
    p = band[1]
    full = _run({"zones": [one_zone], "confidence": "official", "pue": p, "pue_band": [p, p, p]},
                {"large_moe": {chip: 1.0}, "dense_or_small": {chip: 1.0}})
    full["chip"] = chip
    return {"name_only": name_only, "today": today, "full": full}


def build() -> dict:
    disc = json.loads(DISCLOSURE.read_text())
    rows = []
    for name, e in disc["providers"].items():
        grades = {}
        for c in CRITERIA:
            g = e.get("grades", {}).get(c, {})
            grades[c] = {k: g.get(k) for k in ("g", "src", "quote", "date", "checked", "note") if g.get(k) is not None}
        applicable = [c for c in CRITERIA if grades[c].get("g") != "na"]
        published = [c for c in applicable if isinstance(grades[c].get("g"), int) and grades[c]["g"] >= 1]
        b = bars(name, e)
        spread = lambda x: round(x["hi"] / x["lo"], 2) if x["lo"] > 0 else None  # noqa: E731
        rows.append({
            "name": name, "role": e["role"], "main_model": e.get("main_model", {}).get("name"), "grades": grades,
            "published": len(published), "applicable": len(applicable),
            "points": sum(grades[c]["g"] * CRITERIA_WEIGHTS[c] for c in published),
            "max_points": sum(3 * CRITERIA_WEIGHTS[c] for c in applicable),
            "own_models_estimable": (
                e["role"] != "maker"
                or (isinstance(grades["model_size"].get("g"), int) and grades["model_size"]["g"] >= 2)
                or (isinstance(grades["per_request_energy"].get("g"), int) and grades["per_request_energy"]["g"] >= 3)
            ),
            "published_figures": e.get("published_figures", []),
            "bars": b, "spread": {k: spread(v) for k, v in b.items()},
        })
    rows.sort(key=lambda r: (r["role"], -r["points"], r["name"]))
    return {"_meta": {"version": disc["_meta"]["version"], "as_of": disc["_meta"]["as_of"],
                      "reference_request": REF, "criteria": CRITERIA, "weights": CRITERIA_WEIGHTS,
                      "rubric": disc["_meta"]["rubric"],
                      "method": "scripts/scorecard.py; impact-weighted grades from data/disclosure.json"},
            "rows": rows}


def to_csv(sc: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["provider", "role", "published", "applicable", "points", "max_points"] + CRITERIA
               + ["name_only_lo_g", "name_only_hi_g", "today_lo_g", "today_hi_g", "full_lo_g", "full_hi_g"]
               + [k + "_energy_method" for k in ("name_only", "today", "full")])
    for r in sc["rows"]:
        w.writerow([r["name"], r["role"], r["published"], r["applicable"], r["points"], r["max_points"]]
                   + [r["grades"][c].get("g", "") for c in CRITERIA]
                   + [r["bars"][k][x] for k in ("name_only", "today", "full") for x in ("lo", "hi")]
                   + [r["bars"][k]["energy_method"] for k in ("name_only", "today", "full")])
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the provider disclosure scorecard.")
    ap.add_argument("--check", action="store_true", help="Exit 1 if data/scorecard.json or .csv is stale.")
    a = ap.parse_args(argv)
    sc = build()
    js, cs = json.dumps(sc, indent=1, ensure_ascii=False) + "\n", to_csv(sc)
    if a.check:
        ok = OUT_JSON.exists() and OUT_JSON.read_text() == js and OUT_CSV.exists() and OUT_CSV.read_text() == cs
        print("OK: scorecard outputs are current." if ok else "STALE: run python3 scripts/scorecard.py")
        return 0 if ok else 1
    OUT_JSON.write_text(js)
    OUT_CSV.write_text(cs)
    print(f"Wrote {OUT_JSON.relative_to(ROOT)} and {OUT_CSV.relative_to(ROOT)} ({len(sc['rows'])} providers).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
