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
             one PUE, one chip. The energy model's own band remains. A grade 3 allocation
             can cover a narrower boundary than the estimate.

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
from datetime import date
import copy
import csv
import io
import json
import sys
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from disclosure import CRITERIA_WEIGHTS, company_grades, grade_totals, usage_mix  # noqa: E402

DISCLOSURE = ROOT / "data" / "disclosure.json"
OUT_JSON = ROOT / "data" / "scorecard.json"
OUT_CSV = ROOT / "data" / "scorecard.csv"

CRITERIA = list(CRITERIA_WEIGHTS)
REF = {"model": "openai/gpt-oss-120b", "tokens_prompt": 500, "tokens_completion": 500}
SC = "__scorecard__"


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
            tc.grid.offline_mode(pinned=True):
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
    with tc.grid.offline_mode(pinned=True):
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


def _attach_review(name: str, grades: dict, review: dict) -> None:
    """Keep pages checked for zero grades separate from evidence that earns points."""
    pages, keys = review.get("sources"), review.get("criteria")
    if not isinstance(pages, dict) or not pages or not all(label.strip() for label in pages):
        raise ValueError(f"Expected labelled review sources for {name}")
    if not isinstance(keys, list) or not keys or len(set(keys)) != len(keys):
        raise ValueError(f"Expected distinct review criteria for {name}")
    urls = list(pages.values())
    if "unreadable" in review:
        if review["unreadable"] in urls:
            raise ValueError(f"A reviewed page cannot also be unreadable for {name}")
        urls.append(review["unreadable"])
    for url in urls:
        parsed = urlsplit(url) if isinstance(url, str) else None
        if not parsed or parsed.scheme not in ("https", "http") or not parsed.hostname:
            raise ValueError(f"Invalid review URL for {name}")
    for key in keys:
        item = grades.get(key, {})
        if item.get("g") != 0 or "reviewed" in item or item.get("src") or item.get("quote"):
            raise ValueError(f"Expected one review for a zero grade: {name} {key}")
        if "unreadable" in review and not item.get("recheck_failed"):
            raise ValueError(f"Missing failed recheck date for {name} {key}")
    for key in keys:
        grades[key]["reviewed"] = pages
        if "unreadable" in review:
            grades[key]["unreadable"] = review["unreadable"]


# The reviewed rubric also awards a headline point for CO2e without Wh.
# Keep physical quantities independent of the ordinal disclosure grade.
ENERGY_KINDS = {
    "product_statistic": "Product energy statistic per request",
    "modelled_request": "Modelled energy per request",
    "allocated_gpu_reading": "Allocated GPU energy per request, with possible fallback",
    "benchmark_per_output_token": "Benchmark energy per output token",
    "per_million_tokens": "Energy per million tokens",
    "emissions_only": "Emissions per response without electricity data",
}


def check_energy_kind(name: str, grade: dict) -> None:
    kind, value = grade.get("evidence_kind"), grade["g"]
    api = grade.get("api_evidence")
    if value == 3 and not api:
        raise ValueError(f"{name}: grade 3 needs documented API evidence")
    if "api_evidence" in grade:
        keys = {"source", "field", "boundary", "method", "fallback", "checked"}
        if (kind not in ("allocated_gpu_reading", "modelled_request")
                or not isinstance(api, dict) or set(api) != keys
                or any(not isinstance(v, str) or not v.strip() for v in api.values())):
            raise ValueError(f"{name}: incomplete or incompatible API evidence")
        parsed = urlsplit(api["source"])
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError(f"{name}: invalid API evidence URL")
        if date.fromisoformat(api["checked"]).isoformat() != api["checked"]:
            raise ValueError(f"{name}: use YYYY-MM-DD for API evidence")
    if not value and kind is None:
        return
    if not value or kind not in ENERGY_KINDS:
        raise ValueError(f"{name}: specify the physical basis of the request energy grade")
    if (value == 3) != (kind == "allocated_gpu_reading"):
        raise ValueError(f"{name}: API telemetry must be distinguished from estimates")
    if kind in ("emissions_only", "modelled_request") and value != 1:
        raise ValueError(f"{name}: emissions alone or modelled energy can earn at most one point")


def build() -> dict:
    disc = json.loads(DISCLOSURE.read_text())
    rows = []
    for name, e in disc["providers"].items():
        check_energy_kind(name, e["grades"]["per_request_energy"])
        for model in e.get("other_models", []):
            check_energy_kind(model["name"], model["grades"]["per_request_energy"])
        grades = {}
        for c in CRITERIA:
            g = e.get("grades", {}).get(c, {})
            fields = ("g", "src", "source_label", "quote", "date", "checked", "recheck_failed", "note", "evidence_kind", "api_evidence")
            grades[c] = {k: g[k] for k in fields if g.get(k) is not None}
        for review in e.get("reviews", []):
            _attach_review(name, grades, review)
        scored = company_grades(e)
        points, possible, estimable = grade_totals(e["role"], {c: scored.get(c) for c in CRITERIA})
        applicable = [c for c in CRITERIA if grades[c]["g"] != "na"]
        published = [c for c in applicable if scored[c] > 0]
        b = bars(name, e)
        spread = lambda x: round(x["hi"] / x["lo"], 2) if x["lo"] > 0 else None  # noqa: E731
        rows.append({
            "name": name, "role": e["role"], "main_model": e.get("main_model", {}).get("name"), "grades": grades,
            "scored": {c: scored[c] for c in CRITERIA}, "mix": usage_mix(e),
            "published": len(published), "applicable": len(applicable),
            "points": points,
            "max_points": possible,
            "own_models_estimable": estimable,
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
                   + [r["scored"][c] for c in CRITERIA]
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
