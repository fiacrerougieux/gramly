#!/usr/bin/env python3
"""Build the versioned AI Inference Disclosure Index, changelog, and static explorer.

Promotes Gramly's curated provider infrastructure and disclosure datasets into a
single versioned, schema-validated, machine-readable release bundle:

  - data/disclosure_index.json             (validated against data/disclosure_index.schema.json)
  - data/disclosure_index_companies.csv    (flat company disclosure scorecard)
  - data/disclosure_index_providers.csv    (flat provider endpoint infrastructure table)
  - data/disclosure_history.json           (versioned snapshots for longitudinal diffing)
  - reports/Disclosure changelog.md        (automated human-readable disclosure diff log)
  - docs/index.html                        (provider rankings)
  - docs/disclosure-index.html             (self-contained offline explorer page)

Deterministic and strictly offline under scripts/no_network.py.

Usage:
    python3 scripts/build_disclosure_index.py                 # rebuild all derived artifacts
    python3 scripts/build_disclosure_index.py --check         # exit 1 if stale or schema-invalid
    python3 scripts/build_disclosure_index.py --diff A B      # print Markdown diff of two index JSONs
    python3 scripts/build_disclosure_index.py --record-snapshot --note "..."
    python3 scripts/build_disclosure_index.py --seed-git-history
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import subprocess
import sys
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import grid  # noqa: E402
import token_carbon as tc  # noqa: E402
from scripts.site_assets import versioned  # noqa: E402
from scripts.site_nav import menu  # noqa: E402
from scripts import host_facts, scorecard, validate_rankings  # noqa: E402
from disclosure import CRITERIA_WEIGHTS, TIERS, USAGE_CRITERIA, company_grades, grade_level, grade_totals, tier_for_share  # noqa: E402

SCHEMA_VERSION = "1.7.0"
REPO_URL = "https://github.com/fiacrerougieux/gramly"

INPUT_FILES = [
    "data/disclosure.json",
    "data/scorecard.json",
    "data/provider_catalogue.json",
    "data/provider_zones.json",
    "data/provider_hardware.json",
    "data/annual_intensity.json",
    "data/google_cfe.json",
]

OUT_JSON = ROOT / "data" / "disclosure_index.json"
OUT_SCHEMA = ROOT / "data" / "disclosure_index.schema.json"
OUT_COMPANIES_CSV = ROOT / "data" / "disclosure_index_companies.csv"
OUT_PROVIDERS_CSV = ROOT / "data" / "disclosure_index_providers.csv"
OUT_HISTORY = ROOT / "data" / "disclosure_history.json"
OUT_CHANGELOG = ROOT / "reports" / "Disclosure changelog.md"
OUT_HTML = ROOT / "docs" / "disclosure-index.html"

CONFIDENCE_ORDER = ("official", "declared", "reported", "inferred", "unknown")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_hw_mix(val: Any) -> dict[str, float] | None:
    if val is None:
        return None
    if isinstance(val, str):
        return {val: 1.0}
    if isinstance(val, list):
        out: dict[str, float] = {}
        for item in val:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out[str(item[0])] = round(float(item[1]), 4)
        return out or None
    if isinstance(val, dict):
        return {str(k): round(float(v), 4) for k, v in sorted(val.items())}
    return None


def _latest_as_of(*dates: str) -> str:
    valid = [d for d in dates if isinstance(d, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)]
    return max(valid) if valid else "2026-12-18"


def _boundary_transparency(raw_co: dict[str, Any], zones_entry: dict[str, Any]) -> dict[str, Any]:
    """Evaluate ISO/IEC 30134-2 PUE category & per-request meter boundary disclosure."""
    grades = raw_co.get("grades", {})
    pue_g = grades.get("pue", {}).get("g")
    req_entry = grades.get("per_request_energy", {})
    req_g = req_entry.get("g")
    req_blob = " ".join(str(req_entry.get(k, "")) for k in ("note", "quote", "src")).lower()

    raw_cat = zones_entry.get("pue_category")
    pue_cat = str(raw_cat) if raw_cat in {"PUE_1", "PUE_2", "PUE_3"} else "undisclosed"
    pue_disclosed = isinstance(pue_g, int) and pue_g >= 2

    if stated := raw_co.get("request_boundary"):
        # A published method can still earn grade 1, when the length of the request is missing.
        req_boundary = str(stated)
    elif isinstance(req_g, int) and req_g >= 2:
        if "2508.15734" in req_blob or ("idle" in req_blob and "pue" in req_blob):
            req_boundary = "point_a_incl_idle"
        else:
            req_boundary = "published_method"
    elif isinstance(req_g, int) and req_g == 1:
        req_boundary = "headline_only_unbounded"
    else:
        req_boundary = "undisclosed"

    score = (
        (1 if pue_disclosed else 0)
        + (1 if pue_cat != "undisclosed" else 0)
        + (1 if req_boundary in {"point_a_incl_idle", "published_method"} else 0)
    )
    missing_parts: list[str] = []
    if pue_cat == "undisclosed":
        missing_parts.append("ISO/IEC 30134-2 PUE category (PUE_1 vs PUE_3)")
    if not pue_disclosed:
        missing_parts.append("site or region PUE")
    if req_boundary not in {"point_a_incl_idle", "published_method"}:
        missing_parts.append("per-token meter boundary (host CPU/DRAM, cluster fabric, fleet idle, and PUE)")
    rfp_q = (
        "Ask vendor to disclose " + "; ".join(missing_parts) + "."
        if missing_parts
        else "Request assured site-level PUE_3 and per-endpoint API energy telemetry."
    )
    return {
        "pue_category": pue_cat,
        "pue_boundary_disclosed": pue_disclosed,
        "per_request_boundary": req_boundary,
        "boundary_score": score,
        "max_boundary_score": 3,
        "rfp_question": rfp_q,
    }


MODEL_CRITERIA = ("model_size", "per_request_energy", "training")


def model_rows(maker: str, entry: dict[str, Any], criteria: list[str]) -> list[dict[str, Any]]:
    """One row per model. A maker's models share its company grades and differ on MODEL_CRITERIA."""
    versions = [(entry["main_model"], entry["grades"], True)]
    versions += [(m, entry["grades"] | m["grades"], False) for m in entry.get("other_models", [])]
    rows = []
    for model, grades, is_main in versions:
        points, max_points, estimable = grade_totals("maker", {c: grades[c]["g"] for c in criteria})
        rows.append({
            "name": model["name"],
            "maker": maker,
            "released": model["released"],
            "main": is_main,
            "tier": tier_for_share(points / max_points, estimable=estimable)[0],
            "points": points,
            "max_points": max_points,
            "share_pct": round(points / max_points * 100.0, 1),
            "estimable": estimable,
            "grades": {c: grades[c] for c in MODEL_CRITERIA},
        })
    return rows


def _ungraded(company: dict[str, Any]) -> list[dict[str, Any]]:
    """Widely used models left out of a maker's average because we have not graded them."""
    used = company.get("usage", {}).get("models", [])
    total = sum(m["tokens"] for m in used)
    known = {m["name"] for m in [company.get("main_model") or {"name": ""}, *company.get("other_models", [])]}
    return [{"name": m["name"], "share": m["tokens"] / total} for m in used if m["name"] not in known]


def rank_ranges(grades: list[list[int | float]], weights: list[int]) -> list[tuple[int, int, int]]:
    """Rank each row, then find how far its rank moves if our weights are wrong.

    Every weight is halved, kept or doubled, in every combination. The range covers the
    middle 90% of those combinations. Returns (rank, low, high) and ties share a rank.
    """
    def ranks(scale: tuple[int, ...]) -> list[int]:
        return validate_rankings.place(validate_rankings.points(grades, [a * b for a, b in zip(weights, scale)]))

    # 1, 2 and 4 stand for half, the same and double, so the sums stay whole numbers.
    trials = [ranks(scale) for scale in itertools.product((1, 2, 4), repeat=len(weights))]
    cut = len(trials) // 20
    out = []
    for i, rank in enumerate(ranks((1,) * len(weights))):
        seen = sorted(t[i] for t in trials)
        out.append((rank, seen[cut], seen[-1 - cut]))
    return out


def coverage_by_role(companies: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Count applicable fields once, independent of points, weights and provider aliases."""
    result = {}
    for role in ("host", "maker"):
        group = [c["scored"] for c in companies if c["role"] == role]
        grades = [g for row in group for g in row.values() if g != "na"]
        result[role] = {
            "companies": len(group),
            "applicable_fields": len(grades),
            "published_fields": sum(g > 0 for g in grades),
            "api_energy": sum(row["per_request_energy"] == 3 for row in group),
        }
    return result


def build_index() -> dict[str, Any]:
    """Compile the normalized AI Inference Disclosure Index strictly offline."""
    disc = json.loads((ROOT / "data" / "disclosure.json").read_text(encoding="utf-8"))
    sc = json.loads(scorecard.OUT_JSON.read_text(encoding="utf-8"))
    if sc != scorecard.build():
        raise ValueError("Stale scorecard. Run python3 scripts/scorecard.py before building the index.")
    pz = json.loads((ROOT / "data" / "provider_zones.json").read_text(encoding="utf-8"))
    ph = json.loads((ROOT / "data" / "provider_hardware.json").read_text(encoding="utf-8"))
    ai = json.loads((ROOT / "data" / "annual_intensity.json").read_text(encoding="utf-8"))
    gcfe = json.loads((ROOT / "data" / "google_cfe.json").read_text(encoding="utf-8"))

    input_hashes = {rel: _sha256_file(ROOT / rel) for rel in INPUT_FILES}
    as_of = _latest_as_of(
        disc.get("_meta", {}).get("as_of", ""),
        pz.get("_meta", {}).get("checked", ""),
        ph.get("_meta", {}).get("checked", ""),
        ai.get("_meta", {}).get("fetched", ""),
        gcfe.get("_meta", {}).get("fetched", ""),
    )

    sc_by_name = {r["name"]: r for r in sc["rows"]}
    criteria = list(sc["_meta"]["criteria"])

    # Build companies array (sorted by role, points desc, name asc -- matching scorecard)
    companies: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    company_by_zones_key: dict[str, tuple[str, str]] = {}
    for row in sc["rows"]:
        name = row["name"]
        raw_co = disc["providers"][name]
        zones_key = raw_co.get("zones_key", name)
        share = row["points"] / row["max_points"] if row["max_points"] else 0.0
        t_code, t_label = tier_for_share(share, estimable=bool(row["own_models_estimable"]))
        company_by_zones_key[zones_key] = (name, t_code)
        pz_entry = pz.get("providers", {}).get(zones_key, {})
        bt = _boundary_transparency(raw_co, pz_entry)
        if row["role"] == "maker":
            models.extend(model_rows(name, raw_co, criteria))
        companies.append({
            "name": name,
            "role": row["role"],
            "zones_key": zones_key,
            "main_model": raw_co.get("main_model"),
            "tier": t_code,
            "tier_label": t_label,
            "points": row["points"],
            "max_points": int(row["max_points"]),
            "share_pct": round(share * 100.0, 1),
            "published_criteria": int(row["published"]),
            "applicable_criteria": int(row["applicable"]),
            "own_models_estimable": bool(row["own_models_estimable"]),
            "spread_name_only": row["spread"]["name_only"],
            "spread_today": row["spread"]["today"],
            "spread_full": row["spread"]["full"],
            "grades": row["grades"],
            "scored": row["scored"],
            "mix": row["mix"],
            "ungraded": _ungraded(raw_co),
            "published_figures": row.get("published_figures", []),
            "boundary_transparency": bt,
        })

    for role in ("host", "maker"):
        group = [c for c in companies if c["role"] == role]
        keys = [k for k in criteria if group[0]["grades"][k]["g"] != "na"]
        ranges = rank_ranges([[c["scored"][k] for k in keys] for c in group],
                             [CRITERIA_WEIGHTS[k] for k in keys])
        for company, (rank, low, high) in zip(group, ranges):
            company.update(rank=rank, rank_low=low, rank_high=high)

    models.sort(key=lambda m: (-m["points"], m["name"].casefold()))

    # Build zones array
    ai_sources = ai.get("_meta", {}).get("sources", {})
    annual_zones = ai.get("zones", {})
    zones_list: list[dict[str, Any]] = []
    for zkey in sorted(annual_zones):
        entry = annual_zones[zkey]
        src_id = str(entry.get("source", ""))
        src_name = str(ai_sources.get(src_id, {}).get("name", src_id))
        zones_list.append({
            "zone": zkey,
            "intensity_lifecycle_g_per_kwh": round(float(entry["intensity"]), 1),
            "direct_intensity_g_per_kwh": (
                round(float(entry["direct_intensity"]), 1)
                if entry.get("direct_intensity") is not None
                else None
            ),
            "year": int(entry["year"]),
            "source": src_id,
            "source_name": src_name,
            "basis": str(entry.get("basis", "lifecycle")),
            "note": entry.get("note"),
        })

    # Build providers array
    hw_defaults = ph.get("provider_defaults", {})
    providers_list: list[dict[str, Any]] = []

    with grid.offline_mode(pinned=True):
        for pname in sorted(pz["providers"]):
            entry = pz["providers"][pname]
            zones_raw = list(entry.get("zones", []))
            resolved = list(dict.fromkeys(grid.resolve_zone(z) for z in tc._expand(zones_raw)))

            # These are grid factors, before on-site gas or contract overlays.
            # A partially covered region list must never be treated as the fleet.
            missing = [z for z in resolved if z not in annual_zones]
            if missing:
                raise ValueError(f"{pname} has no annual grid factor for {', '.join(missing)}")
            values = [float(annual_zones[z]["intensity"]) for z in resolved]
            mid, weighted = tc.weighted_zone_mean(resolved, values, tc.zone_weights(resolved, pname))
            if entry.get("annual_span"):
                values.extend(row["intensity"] for row in annual_zones.values())
            if values:
                g_min, g_mid, g_max = (round(v, 1) for v in (min(values), mid, max(values)))
            else:
                g_min = g_mid = g_max = None

            pue_band_tuple, _ = tc.provider_pue_band(pname)
            pue_band = [round(float(x), 3) for x in pue_band_tuple]
            btm = entry.get("btm")
            btm_zones = sorted(btm.get("zones", [])) if isinstance(btm, dict) else []
            proc = entry.get("procurement") if isinstance(entry.get("procurement"), dict) else {}
            pdef = hw_defaults.get(pname) or {}
            co_match = company_by_zones_key.get(pname)
            if not co_match and pname in sc_by_name:
                sc_row = sc_by_name[pname]
                co_match = (
                    pname,
                    tier_for_share(
                        sc_row["points"] / sc_row["max_points"],
                        estimable=bool(sc_row.get("own_models_estimable", True)),
                    )[0],
                )

            providers_list.append({
                "name": pname,
                "confidence": str(entry.get("confidence", "unknown")),
                "zones_raw": zones_raw,
                "resolved_zones": resolved,
                "zone_count": len(resolved),
                "grid_intensity_g_per_kwh": {"min": g_min, "mid": g_mid, "max": g_max},
                "pue_published": float(entry["pue"]) if entry.get("pue") is not None else None,
                "pue_class": entry.get("pue_class"),
                "pue_band": pue_band,
                "pue_source": entry.get("pue_source"),
                "has_zone_pue": bool(entry.get("pue_by_zone")),
                "has_btm_gas": bool(btm_zones),
                "btm_zones": btm_zones,
                "procurement_matching": proc.get("matching"),
                "procurement_claim": proc.get("claim"),
                "procurement_source": proc.get("source"),
                "hardware_default_large_moe": _normalize_hw_mix(pdef.get("large_moe")),
                "hardware_default_dense": _normalize_hw_mix(pdef.get("dense_or_small")),
                "tags": sorted(entry.get("tags", {}).keys()),
                "has_served_catalog": bool(entry.get("serves")),
                "has_zone_weights": bool(entry.get("zone_weights")),
                "grid_midpoint_weighted": weighted,
                "has_zone_dates": bool(entry.get("zone_dates")),
                "disclosure_company": co_match[0] if co_match else None,
                "disclosure_tier": co_match[1] if co_match else None,
            })

    # Build hardware array
    hardware_list: list[dict[str, Any]] = []
    for hid in sorted(ph.get("hardware", {})):
        hw = ph["hardware"][hid]
        hardware_list.append({
            "id": hid,
            "label": str(hw["label"]),
            "rack_profile": str(hw.get("rack_profile", "air_node")),
            "mem_gb": float(hw["mem_gb"]),
            "tdp_w": float(hw["tdp_w"]),
            "fp4_native": bool(hw.get("fp4_native", False)),
            "mult_moe": [float(x) for x in hw["mult_moe"]],
            "mult_dense": [float(x) for x in hw["mult_dense"]],
            "gpu_embodied_kg": float(hw["gpu_embodied_kg"]),
            "server_embodied_kg": float(hw["server_embodied_kg"]),
            "embodied_basis": str(hw.get("embodied_basis", "unknown")),
            "sources": list(hw.get("sources", [])),
        })

    # Summary counts
    tier_counts = {code: 0 for code, _, _ in TIERS}
    for c in companies:
        tier_counts[c["tier"]] += 1

    conf_counts = {k: 0 for k in CONFIDENCE_ORDER}
    for p in providers_list:
        conf_counts[p["confidence"]] = conf_counts.get(p["confidence"], 0) + 1

    mean_share = (
        round(sum(c["share_pct"] for c in companies) / len(companies), 1)
        if companies
        else 0.0
    )

    return {
        "_meta": {
            "schema_version": SCHEMA_VERSION,
            "index_version": f"{tc.__version__}-{as_of}",
            "as_of": as_of,
            "repository": REPO_URL,
            "license": "MIT (index schema & compilations); upstream source terms in DATA_LICENSES.md",
            "citation": (
                f"Rougieux, F. ({as_of[:4]}). Gramly AI Inference Disclosure Index "
                f"(v{tc.__version__}, snapshot {as_of}). {REPO_URL}"
            ),
            "input_hashes": input_hashes,
            "criteria": criteria,
            "weights": CRITERIA_WEIGHTS,
            "has_group_weights": bool(pz.get("group_weights")),
            "rubric": disc["_meta"]["rubric"],
            "usage": disc["_meta"].get("usage"),
            "tiers": [{"code": code, "label": label, "min_share": lo} for code, label, lo in TIERS],
        },
        "summary": {
            "company_count": len(companies),
            "coverage_by_role": coverage_by_role(companies),
            "model_count": len(models),
            "maker_count": sum(1 for c in companies if c["role"] == "maker"),
            "host_count": sum(1 for c in companies if c["role"] == "host"),
            "provider_count": len(providers_list),
            "zone_count": len(zones_list),
            "hardware_count": len(hardware_list),
            "google_cfe_region_count": len(gcfe.get("regions", {})),
            "s_tier_count": tier_counts["S"],
            "mean_company_share_pct": mean_share,
            "tier_counts": tier_counts,
            "confidence_counts": conf_counts,
            "published_pue_provider_count": sum(1 for p in providers_list if p["pue_published"] is not None),
            "btm_gas_provider_count": sum(1 for p in providers_list if p["has_btm_gas"]),
            "hourly_cfe_provider_count": sum(1 for p in providers_list if p["procurement_matching"] == "hourly"),
        },
        "companies": companies,
        "models": models,
        "providers": providers_list,
        "zones": zones_list,
        "hardware": hardware_list,
        "google_cfe": {
            "year": int(gcfe["_meta"]["year"]),
            "source": str(gcfe["_meta"]["source"]),
            "license": str(gcfe["_meta"].get("licence", "Apache-2.0")),
            "regions": dict(sorted(gcfe.get("regions", {}).items())),
        },
    }


# --- Pure-stdlib JSON Schema subset validator -------------------------------

def _matches_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def validate_against_schema(data: Any, schema: dict[str, Any], path: str = "$",
                            *, defs: dict | None = None) -> list[str]:
    """Validate JSON data against our Draft 2020-12 schema subset using stdlib only."""
    errors: list[str] = []
    if defs is None:
        defs = schema.get("$defs", {})
    if "$ref" in schema:
        # Only the local definitions in this repository are supported.
        ref = schema["$ref"]
        name = ref.removeprefix("#/$defs/")
        if name == ref or name not in defs:
            raise ValueError(f"Unsupported schema reference {ref!r}")
        errors.extend(validate_against_schema(data, defs[name], path, defs=defs))
    if "if" in schema and not validate_against_schema(data, schema["if"], path, defs=defs):
        errors.extend(validate_against_schema(data, schema["then"], path, defs=defs))
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_type(data, t) for t in types):
            errors.append(f"{path}: expected type {types}, got {type(data).__name__}")
            return errors
    if "const" in schema and data != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {data!r}")
    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']!r}")
    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(f"{path}: string length {len(data)} < {schema['minLength']}")
        if "maxLength" in schema and len(data) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(data)} > {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], data):
            errors.append(f"{path}: string {data!r} does not match {schema['pattern']!r}")
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: value {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: value {data} > maximum {schema['maximum']}")
    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path}: array length {len(data)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(data)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(data):
                errors.extend(validate_against_schema(item, schema["items"], f"{path}[{idx}]", defs=defs))
    if isinstance(data, dict):
        if len(data) < schema.get("minProperties", 0) or len(data) > schema.get("maxProperties", len(data)):
            errors.append(f"{path}: unexpected number of properties ({len(data)})")
        for key, needs in schema.get("dependentRequired", {}).items():
            if key in data:
                for other in needs:
                    if other not in data:
                        errors.append(f"{path}: {key!r} requires {other!r}")
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in data.items():
            if k in props:
                errors.extend(validate_against_schema(v, props[k], f"{path}.{k}", defs=defs))
            elif addl is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                errors.extend(validate_against_schema(v, addl, f"{path}.{k}", defs=defs))
    return errors


# --- CSV exports ------------------------------------------------------------

def render_companies_csv(index: dict[str, Any]) -> str:
    criteria = index["_meta"]["criteria"]
    buf = io.StringIO()
    cols = [
        "name",
        "role",
        "main_model",
        "zones_key",
        "tier",
        "points",
        "max_points",
        "share_pct",
        "rank",
        "rank_low",
        "rank_high",
        "published_criteria",
        "applicable_criteria",
        "own_models_estimable",
        "spread_name_only",
        "spread_today",
        "spread_full",
        "boundary_score",
        "pue_category",
        "per_request_boundary",
        *criteria,
    ]
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for c in index["companies"]:
        bt = c["boundary_transparency"]
        w.writerow([
            c["name"],
            c["role"],
            (c["main_model"] or {}).get("name", ""),
            c["zones_key"],
            c["tier"],
            c["points"],
            c["max_points"],
            c["share_pct"],
            c["rank"],
            c["rank_low"],
            c["rank_high"],
            c["published_criteria"],
            c["applicable_criteria"],
            "yes" if c["own_models_estimable"] else "no",
            "" if c["spread_name_only"] is None else c["spread_name_only"],
            "" if c["spread_today"] is None else c["spread_today"],
            "" if c["spread_full"] is None else c["spread_full"],
            bt["boundary_score"],
            bt["pue_category"],
            bt["per_request_boundary"],
            *[c["scored"][crit] for crit in criteria],
        ])
    return buf.getvalue()


def render_providers_csv(index: dict[str, Any]) -> str:
    buf = io.StringIO()
    cols = [
        "name",
        "confidence",
        "disclosure_company",
        "disclosure_tier",
        "zone_count",
        "resolved_zones",
        "grid_min_g_per_kwh",
        "grid_mid_g_per_kwh",
        "grid_max_g_per_kwh",
        "pue_published",
        "pue_class",
        "pue_low",
        "pue_mid",
        "pue_high",
        "has_zone_pue",
        "has_btm_gas",
        "btm_zones",
        "procurement_matching",
        "has_zone_weights",
        "has_served_catalog",
        "grid_midpoint_weighted",
        "has_zone_dates",
    ]
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for p in index["providers"]:
        gi = p["grid_intensity_g_per_kwh"]
        w.writerow([
            p["name"],
            p["confidence"],
            p["disclosure_company"] or "",
            p["disclosure_tier"] or "",
            p["zone_count"],
            ";".join(p["resolved_zones"]),
            "" if gi["min"] is None else gi["min"],
            "" if gi["mid"] is None else gi["mid"],
            "" if gi["max"] is None else gi["max"],
            "" if p["pue_published"] is None else p["pue_published"],
            p["pue_class"] or "",
            p["pue_band"][0],
            p["pue_band"][1],
            p["pue_band"][2],
            "yes" if p["has_zone_pue"] else "no",
            "yes" if p["has_btm_gas"] else "no",
            ";".join(p["btm_zones"]),
            p["procurement_matching"] or "",
            "yes" if p["has_zone_weights"] else "no",
            "yes" if p["has_served_catalog"] else "no",
            "yes" if p["grid_midpoint_weighted"] else "no",
            "yes" if p["has_zone_dates"] else "no",
        ])
    return buf.getvalue()


# --- Snapshot & diff engine for longitudinal Disclosure Changelog -----------

HISTORY_METHOD = (
    "We apply today's weights and tier rules to the grades recorded at each review. "
    "Each score includes only the criteria reviewed then. A change can reflect a new "
    "review or a correction to our records."
)


def _score_snapshot(company: dict[str, Any]) -> None:
    points, maximum, estimable = grade_totals(company["role"], company["grades"] | company.get("averaged", {}))
    company.update(tier=tier_for_share(points / maximum, estimable=estimable)[0],
                   points=points, max_points=maximum)


def _averaged(scored: dict[str, Any], main: dict[str, Any]) -> dict[str, int | float]:
    """Grades averaged by use that differ from the main model's own grade."""
    return {c: scored[c] for c in USAGE_CRITERIA if c in main and scored[c] != main[c]}


def compact_snapshot(
    disc: dict[str, Any],
    pz: dict[str, Any],
    *,
    date: str,
    commit: str,
    note: str,
) -> dict[str, Any]:
    """Extract a compact, deterministic disclosure snapshot for longitudinal diffing."""
    criteria = list(disc.get("_meta", {}).get("rubric", {}).keys())
    companies: dict[str, dict[str, Any]] = {}
    for name, entry in sorted(disc.get("providers", {}).items()):
        companies[name] = {
            "role": entry["role"],
            "main_model": (entry.get("main_model") or {}).get("name"),
            "grades": {c: entry["grades"][c]["g"] for c in criteria},
        }
        if averaged := _averaged(company_grades(entry), companies[name]["grades"]):
            companies[name]["averaged"] = averaged
        _score_snapshot(companies[name])

    providers: dict[str, dict[str, Any]] = {}
    for pname, entry in sorted(pz.get("providers", {}).items()):
        btm = entry.get("btm")
        proc = entry.get("procurement") if isinstance(entry.get("procurement"), dict) else {}
        providers[pname] = {
            "confidence": entry.get("confidence", "unknown"),
            "zones": list(entry.get("zones", [])),
            "pue": entry.get("pue"),
            "pue_class": entry.get("pue_class"),
            "has_zone_pue": bool(entry.get("pue_by_zone")),
            "btm_zones": sorted(btm.get("zones", [])) if isinstance(btm, dict) else [],
            "procurement_matching": proc.get("matching"),
            "has_zone_weights": bool(entry.get("zone_weights")),
            "has_zone_dates": bool(entry.get("zone_dates")),
        }

    return {
        "date": date,
        "commit": commit,
        "note": note,
        "criteria": criteria,
        "has_group_weights": bool(pz.get("group_weights")),
        "companies": companies,
        "providers": providers,
    }


def snapshot_from_index(index: dict[str, Any], *, commit: str = "working-tree", note: str = "") -> dict[str, Any]:
    """Convert a built disclosure_index.json into the same compact snapshot format."""
    criteria = list(index["_meta"]["criteria"])
    companies: dict[str, dict[str, Any]] = {}
    for c in index["companies"]:
        companies[c["name"]] = {
            "role": c["role"],
            "main_model": (c.get("main_model") or {}).get("name"),
            "tier": c["tier"],
            "points": c["points"],
            "max_points": c["max_points"],
            "grades": {crit: c["grades"][crit]["g"] for crit in criteria},
        }
        if averaged := _averaged(c["scored"], companies[c["name"]]["grades"]):
            companies[c["name"]]["averaged"] = averaged
    providers: dict[str, dict[str, Any]] = {}
    for p in index["providers"]:
        providers[p["name"]] = {
            "confidence": p["confidence"],
            "zones": list(p["zones_raw"]),
            "pue": p["pue_published"],
            "pue_class": p["pue_class"],
            "has_zone_pue": p["has_zone_pue"],
            "btm_zones": list(p["btm_zones"]),
            "procurement_matching": p["procurement_matching"],
            "has_zone_weights": p["has_zone_weights"],
            "has_zone_dates": p.get("has_zone_dates"),
        }
    return {
        "date": index["_meta"]["as_of"],
        "commit": commit,
        "note": note,
        "criteria": criteria,
        "has_group_weights": index["_meta"].get("has_group_weights"),
        "companies": companies,
        "providers": providers,
    }


def diff_snapshots(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Compute structured disclosure & infrastructure diffs between two snapshots."""
    old_crit = set(old.get("criteria", []))
    new_crit = set(new.get("criteria", []))
    criteria_added = sorted(new_crit - old_crit)
    criteria_removed = sorted(old_crit - new_crit)

    old_cos = old.get("companies", {})
    new_cos = new.get("companies", {})
    companies_added = sorted(set(new_cos) - set(old_cos))
    companies_removed = sorted(set(old_cos) - set(new_cos))
    company_changes: list[dict[str, Any]] = []
    for name in sorted(set(old_cos) & set(new_cos)):
        oc, nc = old_cos[name], new_cos[name]
        grade_diffs: list[dict[str, Any]] = []
        for crit in sorted(old_crit | new_crit):
            ov = oc.get("grades", {}).get(crit)
            nv = nc.get("grades", {}).get(crit)
            if ov != nv:
                grade_diffs.append({"criterion": crit, "old": ov, "new": nv})
        # Older snapshots did not identify the main model. Absence of that
        # metadata is not evidence that the company switched models.
        model_changed = bool(oc.get("main_model") and nc.get("main_model")
                             and oc["main_model"] != nc["main_model"])
        if grade_diffs or model_changed or any(oc.get(k) != nc.get(k) for k in ("tier", "points", "max_points", "role", "averaged")):
            company_changes.append({
                "company": name,
                "role_old": oc.get("role"),
                "role_new": nc.get("role"),
                "model_old": oc.get("main_model"),
                "model_new": nc.get("main_model"),
                "tier_old": oc.get("tier"),
                "tier_new": nc.get("tier"),
                "points_old": oc.get("points"),
                "points_new": nc.get("points"),
                "max_points_old": oc.get("max_points"),
                "max_points_new": nc.get("max_points"),
                "grades": grade_diffs,
                "averaged_old": oc.get("averaged", {}),
                "averaged_new": nc.get("averaged", {}),
            })

    old_provs = old.get("providers", {})
    new_provs = new.get("providers", {})
    providers_added = sorted(set(new_provs) - set(old_provs))
    providers_removed = sorted(set(old_provs) - set(new_provs))
    provider_changes: list[dict[str, Any]] = []
    for pname in sorted(set(old_provs) & set(new_provs)):
        op, np = old_provs[pname], new_provs[pname]
        changes: list[str] = []
        if op.get("confidence") != np.get("confidence"):
            changes.append(f"confidence: {op.get('confidence')} -> {np.get('confidence')}")
        oz = set(op.get("zones", []))
        nz = set(np.get("zones", []))
        if oz != nz:
            added_z = sorted(nz - oz)
            removed_z = sorted(oz - nz)
            if added_z:
                changes.append("zones added: " + ", ".join(added_z))
            if removed_z:
                changes.append("zones removed: " + ", ".join(removed_z))
        if op.get("pue") != np.get("pue"):
            changes.append(f"PUE: {op.get('pue')} -> {np.get('pue')}")
        if op.get("pue_class") != np.get("pue_class"):
            changes.append(f"PUE class: {op.get('pue_class')} -> {np.get('pue_class')}")
        if op.get("has_zone_pue") != np.get("has_zone_pue"):
            changes.append(f"per-zone PUE: {op.get('has_zone_pue')} -> {np.get('has_zone_pue')}")
        if op.get("btm_zones") != np.get("btm_zones"):
            old_b = ", ".join(op.get("btm_zones") or []) or "none"
            new_b = ", ".join(np.get("btm_zones") or []) or "none"
            changes.append(f"on-site gas zones: {old_b} -> {new_b}")
        if op.get("procurement_matching") != np.get("procurement_matching"):
            changes.append(
                f"procurement matching: {op.get('procurement_matching')} -> {np.get('procurement_matching')}"
            )
        if op.get("has_zone_weights") != np.get("has_zone_weights"):
            changes.append(f"zone weights: {op.get('has_zone_weights')} -> {np.get('has_zone_weights')}")
        if None not in (op.get("has_zone_dates"), np.get("has_zone_dates")) and op["has_zone_dates"] != np["has_zone_dates"]:
            changes.append(f"site launch dates: {op.get('has_zone_dates')} -> {np.get('has_zone_dates')}")
        if changes:
            provider_changes.append({"provider": pname, "changes": changes})

    weights = old.get("has_group_weights"), new.get("has_group_weights")
    group_weights_changed = None not in weights and weights[0] != weights[1]
    has_any = any([
        criteria_added,
        criteria_removed,
        companies_added,
        companies_removed,
        company_changes,
        providers_added,
        providers_removed,
        provider_changes,
        group_weights_changed,
    ])
    return {
        "has_changes": has_any,
        "criteria_added": criteria_added,
        "criteria_removed": criteria_removed,
        "companies_added": companies_added,
        "companies_removed": companies_removed,
        "company_changes": company_changes,
        "providers_added": providers_added,
        "providers_removed": providers_removed,
        "provider_changes": provider_changes,
        "group_weights_changed": group_weights_changed,
        "has_group_weights": weights[1],
    }


def format_diff_markdown(diff: dict[str, Any]) -> list[str]:
    """Render a structured diff as concise Markdown bullet lines (zero em-dashes)."""
    lines: list[str] = []
    if diff["criteria_added"]:
        lines.append(f"- Rubric criteria added: {', '.join(diff['criteria_added'])}")
    if diff["criteria_removed"]:
        lines.append(f"- Rubric criteria removed: {', '.join(diff['criteria_removed'])}")
    if diff["companies_added"]:
        lines.append(f"- Companies added ({len(diff['companies_added'])}): {', '.join(diff['companies_added'])}")
    if diff["companies_removed"]:
        lines.append(f"- Companies removed ({len(diff['companies_removed'])}): {', '.join(diff['companies_removed'])}")
    for ch in diff["company_changes"]:
        parts = []
        if ch["role_old"] != ch["role_new"]:
            parts.append(f"role {ch['role_old']} -> {ch['role_new']}")
        if ch["model_old"] and ch["model_new"] and ch["model_old"] != ch["model_new"]:
            parts.append(f"main model {ch['model_old']} -> {ch['model_new']}")
        if ch["tier_old"] != ch["tier_new"]:
            parts.append(f"tier {ch['tier_old']} -> {ch['tier_new']}")
        if ch["points_old"] != ch["points_new"] or ch["max_points_old"] != ch["max_points_new"]:
            parts.append(f"score {ch['points_old']}/{ch['max_points_old']} -> {ch['points_new']}/{ch['max_points_new']}")
        gparts = [
            f"{g['criterion']} ({g['old'] if g['old'] is not None else 'none'} -> {g['new']})"
            for g in ch["grades"]
        ]
        if gparts:
            parts.append("; ".join(gparts))
        if ch["averaged_old"] != ch["averaged_new"]:
            shown = ", ".join(f"{c} {g}" for c, g in ch["averaged_new"].items()) or "none"
            parts.append(f"averaged over the models in use: {shown}")
        lines.append(f"- Company **{ch['company']}**: " + ", ".join(parts))
    if diff["providers_added"]:
        lines.append(f"- Providers added ({len(diff['providers_added'])}): {', '.join(diff['providers_added'])}")
    if diff["providers_removed"]:
        lines.append(f"- Providers removed ({len(diff['providers_removed'])}): {', '.join(diff['providers_removed'])}")
    for ch in diff["provider_changes"]:
        lines.append(f"- Provider **{ch['provider']}**: " + "; ".join(ch["changes"]))
    if diff["group_weights_changed"]:
        action = "added" if diff["has_group_weights"] else "removed"
        lines.append(f"- Macro grid groups (`@US`, `@EU`, `@GLOBAL`): {action} operating-capacity midpoint priors")
    if not lines:
        lines.append("- No structural grade, tier, or provider infrastructure changes detected.")
    return lines


def seed_history_from_git() -> dict[str, Any]:
    """Extract verified historical disclosure snapshots from git history."""
    commits = subprocess.check_output(
        ["git", "log", "--reverse", "--format=%h\t%cs\t%s", "--", "data/disclosure.json", "data/provider_zones.json"],
        cwd=ROOT,
        text=True,
    ).strip().splitlines()
    snapshots: list[dict[str, Any]] = []
    for line in commits:
        sha, date, msg = line.split("\t", 2)
        try:
            disc_raw = subprocess.check_output(
                ["git", "show", f"{sha}:data/disclosure.json"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            pz_raw = subprocess.check_output(
                ["git", "show", f"{sha}:data/provider_zones.json"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            continue  # before disclosure.json existed
        snap = compact_snapshot(json.loads(disc_raw), json.loads(pz_raw), date=date, commit=sha, note=msg)
        if snapshots:
            d = diff_snapshots(snapshots[-1], snap)
            if not d["has_changes"]:
                continue
        snapshots.append(snap)
    return {
        "_meta": {
            "description": "Verified longitudinal snapshots of data/disclosure.json and data/provider_zones.json for automated disclosure diffs.",
            "schema_version": SCHEMA_VERSION,
        },
        "snapshots": snapshots,
    }


def render_changelog(index: dict[str, Any], history: dict[str, Any]) -> str:
    """Render reports/Disclosure changelog.md deterministically (zero em-dashes)."""
    s = index["summary"]
    m = index["_meta"]
    lines = [
        "# AI Inference Disclosure Changelog",
        "",
        f"*Index version:* `{m['index_version']}` (schema `{m['schema_version']}`, data as of `{m['as_of']}`).",
        "",
        "This log tracks public disclosure grades, tier transitions, and provider infrastructure updates across the "
        f"**{s['company_count']} graded companies**, **{s['provider_count']} mapped endpoints**, and **{s['zone_count']} grid zones** "
        "in the Gramly AI Inference Disclosure Index (`data/disclosure_index.json`). "
        "It is generated mechanically from `data/disclosure_history.json` and the current repository data by "
        "`python3 scripts/build_disclosure_index.py`.",
        "",
        "## Current index snapshot",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Graded companies (makers / hosts) | {s['company_count']} ({s['maker_count']} / {s['host_count']}) |",
        f"| Companies reaching Tier S (>=75% of disclosure points) | {s['s_tier_count']} |",
        f"| Mean company disclosure score | {s['mean_company_share_pct']:.1f}% |",
        f"| Mapped inference providers / endpoints | {s['provider_count']} |",
        f"| Providers with official location docs | {s['confidence_counts'].get('official', 0)} |",
        f"| Providers with published PUE | {s['published_pue_provider_count']} |",
        f"| Providers with documented on-site fossil gas (BTM) | {s['btm_gas_provider_count']} |",
        f"| Providers with hourly CFE disclosures | {s['hourly_cfe_provider_count']} |",
        f"| Harmonised lifecycle grid zones | {s['zone_count']} |",
        "",
        "### Tier distribution",
        "",
        "| Tier | Threshold | Meaning | Companies |",
        "| :--- | :--- | :--- | ---: |",
    ]
    lowest = min(t["min_share"] for t in m["tiers"] if t["min_share"] > 0)
    for t in m["tiers"]:
        thresh = f">= {t['min_share']:.0%}" if t["min_share"] > 0 else f"< {lowest:.0%}"
        lines.append(f"| **{t['code']}** | {thresh} | {t['label']} | {s['tier_counts'][t['code']]} |")

    lines.extend([
        "",
        "## Longitudinal changelog",
        "",
        HISTORY_METHOD,
        "",
    ])

    snaps = history.get("snapshots", [])
    if not snaps:
        lines.append("No historical snapshots recorded yet.")
    else:
        # Newest first for readability
        for idx in range(len(snaps) - 1, -1, -1):
            cur = snaps[idx]
            lines.append(f"### {cur['date']} (`{cur['commit']}`)")
            lines.append("")
            if cur.get("note"):
                lines.append(f"*{cur['note']}*")
                lines.append("")
            if idx == 0:
                n_co = len(cur["companies"])
                n_pr = len(cur["providers"])
                n_cr = len(cur["criteria"])
                lines.append(
                    f"- Baseline index snapshot: {n_co} companies graded across {n_cr} criteria "
                    f"({', '.join(cur['criteria'])}) and {n_pr} mapped inference providers."
                )
            else:
                diff = diff_snapshots(snaps[idx - 1], cur)
                lines.extend(format_diff_markdown(diff))
            lines.append("")

    lines.extend([
        "## Reproduce, consume, or submit a correction",
        "",
        "- Machine-readable index: [`data/disclosure_index.json`](../data/disclosure_index.json) "
        "(validated against [`data/disclosure_index.schema.json`](../data/disclosure_index.schema.json)).",
        "- Tabular exports: [`data/disclosure_index_companies.csv`](../data/disclosure_index_companies.csv) and "
        "[`data/disclosure_index_providers.csv`](../data/disclosure_index_providers.csv).",
        "- Interactive explorer: [AI Inference Disclosure Index](https://fiacrerougieux.github.io/gramly/disclosure-index.html).",
        "- Verify offline: `python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py --check`.",
        "- Compare two snapshots: `python3 scripts/build_disclosure_index.py --diff old.json new.json`.",
        "- Provider corrections: open a [Provider data correction issue](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml) "
        "with a primary public URL and quote.",
        "",
    ])
    return "\n".join(lines)


# --- Self-contained offline static web explorer -----------------------------

# The order also defines the columns of the grade strip in each ranking.
CRITERION_NAMES = {
    "per_request_energy": "Request energy",
    "location": "Location",
    "hardware": "Hardware",
    "model_size": "Model size",
    "pue": "Facility efficiency",
    "accounting": "Carbon accounting",
    "water_embodied": "Water & embodied",
    "training": "Training",
}


COMPANY_LOGOS = {
    "InferenceNet": "inference",
    "Morph": "morph",
    "Pareto Inference": "pareto",
    "Relace": "relace",
    "Particle AI": "particle-ai",
    "Pearl Research": "pearl-research",
    "Wafer": "wafer",
    "Sail Research": "sail-research",
    "AI21 Labs (Jamba)": "ai21",
    "AWS (Bedrock)": "aws",
    "Alibaba (Qwen)": "alibaba",
    "Amazon Nova": "nova",
    "Anthropic": "anthropic",
    "Azure": "azure",
    "Baidu (ERNIE)": "baidu",
    "Baseten": "baseten",
    "ByteDance (Seed)": "bytedance",
    "Cerebras": "cerebras",
    "Chutes": "chutes",
    "Cloudflare (Workers AI)": "cloudflare",
    "Cohere": "cohere",
    "CoreWeave": "coreweave",
    "Crusoe": "crusoe",
    "Databricks (Mosaic AI)": "databricks",
    "DeepInfra": "deepinfra",
    "DeepSeek": "deepseek",
    "DigitalOcean (Gradient AI)": "digitalocean",
    "Fireworks": "fireworks",
    "FriendliAI": "friendli",
    "Google (Gemini)": "google",
    "Google Cloud (Vertex)": "googlecloud",
    "GreenPT": "greenpt",  # initial drawn for Gramly, not the company's logo
    "Groq": "groq",
    "Meta (Llama)": "meta",
    "MiniMax": "minimax",
    "Mistral": "mistral",
    "Modal": "modal",
    "Moonshot AI": "moonshot",
    "NVIDIA (Nemotron / NIM)": "nvidia",
    "Nebius": "nebius",
    "Novita AI": "novita",
    "Neuralwatt": "neuralwatt",  # initial drawn for Gramly, not the company's logo
    "Nscale": "nscale",
    "OpenAI": "openai",
    "Parasail": "parasail",
    "Perplexity": "perplexity",
    "SambaNova": "sambanova",
    "SiliconFlow": "siliconcloud",
    "StepFun": "stepfun",
    "Tencent (Hunyuan)": "tencent",
    "Tenstorrent": "tenstorrent",
    "Together": "together",
    "Venice AI": "venice",
    "Z.AI": "zai",
    "xAI": "xai"
}

# Logos for providers we haven't graded. Anyone in neither table gets their initial instead.
PROVIDER_LOGOS = {
    "Ant Digital": "antgroup",
    "Arcee AI": "arcee",
    "AssemblyAI": "assemblyai",
    "Clarifai": "clarifai",
    "Claude Platform on AWS": "claude",
    "Decart": "decart",
    "Doubleword": "doubleword",
    "Featherless": "featherless",
    "GMICloud": "gmicloud",
    "Inception": "inception",
    "Inceptron": "inceptron",
    "Inferact vLLM": "vllm",
    "Io Net": "ionet",
    "Modular": "modular",
    "NextBit": "nextbit",
    "Phala": "phala",
    "StreamLake": "streamlake",
    "Xiaomi": "xiaomimimo",
}


def _display_date(value: str) -> str:
    """Keep month-only publication dates distinct from dated reviews."""
    year, month, *day = value.split("-")
    mon = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[int(month) - 1]
    return f"{int(day[0])} {mon} {year}" if day else f"{mon} {year}"


def _review(company_id: str, key: str, item: dict[str, Any], rubric: list[str]) -> str:
    """The review is static HTML so citations, caveats and scores survive without JavaScript."""
    grade, weight = item["g"], CRITERIA_WEIGHTS[key]
    anchor = f"{company_id}-{key}"
    title = escape(CRITERION_NAMES[key])
    if key == "pue":
        title += " (PUE)"
    failed = item.get("recheck_failed")
    if failed:
        title += '<span class="warning">Recheck incomplete</span>'
    meaning = escape(rubric[grade]) if grade else "No qualifying evidence"
    if failed:
        meaning = "Earlier grade retained"
    checked = item["checked"]
    date = f'<time datetime="{checked}">{_display_date(checked)}</time>'
    source = ""
    if grade:
        url = item["src"]
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Missing source URL for {anchor}")
        domain = escape(parsed.hostname.removeprefix("www."))
        caption = item.get("source_label")
        source = f'<a href="{escape(url)}">{escape(caption) if caption else domain}</a>'
        if caption:
            source += f" · {domain}"
        if issued := item.get("date"):
            source += f' · <span class="published">Published <time datetime="{issued}">{_display_date(issued)}</time></span>'
        source = f'<p class="citation">{source}</p><blockquote>{escape(item["quote"])}</blockquote>'
    links = ""
    if item.get("reviewed"):
        pages = " · ".join(f'<a href="{escape(url)}">{escape(label)}</a>'
                           for label, url in item["reviewed"].items())
        links = f'<p class="citation">Pages reviewed · {pages}</p>'
    if missing := item.get("unreadable"):
        links += (f'<p class="citation">Unavailable during recheck · <a href="{escape(missing)}">'
                  f'{escape(urlsplit(missing).hostname or missing)}</a></p>')
    note = f'<p>{escape(item["note"])}</p>' if item.get("note") else ""
    if kind := item.get("evidence_kind"):
        note = f"<p><strong>{escape(scorecard.ENERGY_KINDS[kind])}</strong></p>" + note
    if api := item.get("api_evidence"):
        note += (
            f'<p><a href="{escape(api["source"])}">API field</a> '
            f'<code>{escape(api["field"])}</code> · {escape(api["boundary"])}<br>'
            f'{escape(api["method"])}<br>Fallback: {escape(api["fallback"])}<br>'
            f'API documentation checked {_display_date(api["checked"])}</p>'
        )
    status = f'Last checked {date}'
    if failed:
        status += f'<br>Recheck failed <time datetime="{failed}">{_display_date(failed)}</time>'
    opened = " open" if key == "per_request_energy" else ""
    return (
        f'<details class="criterion" id="{anchor}" data-criterion="{key}"{opened}>'
        f'<summary><span>{title}</span><span>{grade}/3</span>'
        f'<span>×{weight}</span><b>{grade * weight}</b></summary>'
        f'<div class="review"><b>{meaning[:1].upper() + meaning[1:]}</b>'
        + ('<p>Power usage effectiveness (PUE) divides total facility energy by IT energy.</p>' if key == "pue" else "")
        + f'{source}{note}{links}'
        f'<div class="citation"><span>{status}</span>'
        f'<a href="#{anchor}" aria-label="Permalink to {escape(CRITERION_NAMES[key])} grade">Grade permalink</a>'
        '</div></div></details>'
    )


def _model_review(company_id: str, key: str, company: dict[str, Any], rubric: list[str],
                  reviewed: dict[tuple[str, str], dict[str, Any]]) -> str:
    """Show each model behind an average: its share of use, its grade and its own source."""
    grade, weight = company["scored"][key], CRITERIA_WEIGHTS[key]
    anchor = f"{company_id}-{key}"
    title = escape(CRITERION_NAMES[key])
    items = []
    for model in company["mix"]:
        item = reviewed[company["name"], model["name"]]["grades"][key]
        source = ""
        if item["g"]:
            host = escape((urlsplit(item["src"]).hostname or "").removeprefix("www."))
            source = f' <a href="{escape(item["src"])}">{host}</a><blockquote>{escape(item["quote"])}</blockquote>'
        note = f' {escape(item["note"])}' if item.get("note") else ""
        items.append(f'<li><b>{escape(model["name"])}</b> {model["weight"]:.0%} of use · {item["g"]}/3 · '
                     f'{escape(rubric[item["g"]]) if item["g"] else "No qualifying evidence"}.{source}{note} '
                     f'<span class="citation">Checked <time datetime="{item["checked"]}">'
                     f'{_display_date(item["checked"])}</time></span></li>')
    left_out = "".join(f'<p>Not graded yet, so left out: {escape(m["name"])}, {m["share"]:.0%} of use.</p>'
                       for m in company["ungraded"])
    return (
        f'<details class="criterion" id="{anchor}" data-criterion="{key}">'
        f'<summary><span>{title}</span><span>{grade}/3</span>'
        f'<span>×{weight}</span><b>{round(grade * weight, 1):g}</b></summary>'
        f'<div class="review"><b>Average of {len(items)} model{"" if len(items) == 1 else "s"}, weighted by use</b>'
        f'<ul class="models">{"".join(items)}</ul>{left_out}'
        f'<div class="citation"><a href="#{anchor}" aria-label="Permalink to {title} grade">Grade permalink</a>'
        '</div></div></details>'
    )


def _usage_note(usage: dict[str, Any] | None) -> str:
    if not usage:
        return ""
    return (f'Usage comes from <a href="{escape(usage["source"])}">OpenRouter\'s rankings</a> '
            f'({_display_date(usage["start"])} to {_display_date(usage["end"])}, CC BY 4.0, totalled by us). '
            'They list the 50 most used models a day and leave out each maker\'s own apps and API.')


def _app_energy_finding(companies: list[dict[str, Any]]) -> str:
    """Who publishes electricity per query for its own apps. These figures leave out API requests."""
    names = sorted({re.sub(r" \(.*\)$", "", c["name"]) for c in companies
                    if c["grades"]["per_request_energy"].get("evidence_kind") == "product_statistic"})
    if len(names) < 2:
        raise ValueError("The rankings headline needs at least two companies with product statistics. Rewrite it.")
    listed = ", ".join(names[:-1]) + " and " + names[-1]
    return (f"{listed} publish electricity per query for their own apps. "
            f"{'Neither figure covers' if len(names) == 2 else 'None of the figures covers'} their API.")


def render_rankings(index: dict[str, Any]) -> str:
    """Rank within roles by unrounded points. Each role has one denominator."""
    rubric = index["_meta"]["rubric"]
    companies = index["companies"]
    results = json.loads((ROOT / "data/headline_results.json").read_text(encoding="utf-8"))
    meters, router = results["frozen_18"], results["router"]
    # Each statement counts companies at or above the specified rubric level.
    findings = {
        "per_request_energy": (3, "allocated energy for each API request"),
        "location": (3, "the location of each request in the API or logs"),
        "hardware": (2, "which chips run each model or endpoint"),
        "model_size": (3, "the size of every model we count, total and active"),
        "pue": (2, "data centre efficiency (PUE) by region or site"),
        "accounting": (2, "emissions both with and without green contracts, or their hourly carbon-free share"),
        "water_embodied": (2, "water or manufacturing emissions per request"),
        "training": (1, "compute, energy or emissions for training a model we count"),
    }
    buttons = []
    for key, name in CRITERION_NAMES.items():
        threshold, description = findings[key]
        grades = [c["scored"][key] for c in companies if c["scored"][key] != "na"]
        count = sum(g >= threshold for g in grades)
        role = "companies" if len(grades) == len(companies) else "makers"
        verb = "reports" if count == 1 else "report"
        finding = f"{count} of {len(grades)} {role} {verb} {description}."
        if key == "per_request_energy":
            finding = initial_finding = _app_energy_finding(companies)
        buttons.append(f'<button type="button" data-key="{key}" data-finding="{escape(finding)}">'
                       '<svg aria-hidden="true">'
                       f'<use href="#{key}"/></svg>{escape(name)}</button>')

    improvements = {
        "per_request_energy": "Return allocated Wh with the meter boundary, idle rule and method version.",
        "location": "Say which region ran the request, in the response or the log.",
        "model_size": "Publish how many parameters the model has, total and active.",
        "hardware": "Say which chip runs each endpoint.",
        "pue": "Publish the PUE of each site, checked by an auditor.",
        "accounting": "Publish the carbon-free share of electricity, hour by hour.",
        "water_embodied": "Publish audited water and manufacturing emissions per request.",
        "training": "Count the experiments, failed runs and post-training too.",
    }

    reviewed = {(m["maker"], m["name"]): m for m in index["models"]}
    facts_doc = host_facts.load()
    facts = host_facts.resolve(facts_doc, companies)

    def anchor_of(company_name: str) -> str:
        return "company-" + re.sub("[^a-z0-9]+", "-", company_name.lower()).strip("-")

    def row(company: dict[str, Any]) -> str:
        grades = company["grades"]
        company_id = anchor_of(company["name"])
        bars, evidence = [], []
        for key, name in CRITERION_NAMES.items():
            item = grades[key]
            grade = company["scored"][key]
            status = "Not applicable" if grade == "na" else f"{grade}/3"
            level = grade if grade == "na" else grade_level(grade)
            fill = f' style="--fill:{grade / 3:.2%}"' if isinstance(grade, float) else ""
            bars.append(f'<i class="g{level}" data-grade="{grade}"{fill} title="{escape(name)} {status}"></i>')
            if grade == "na":
                continue
            if company["mix"] and key in USAGE_CRITERIA:
                evidence.append(_model_review(company_id, key, company, rubric[key], reviewed))
                continue
            evidence.append(_review(company_id, key, item, rubric[key]))
        scored = company["scored"]
        gaps = [k for k in CRITERION_NAMES if scored[k] not in ("na", 3)]
        improvement = ""
        if gaps:
            key = max(gaps, key=lambda k: (3 - scored[k]) * CRITERIA_WEIGHTS[k])
            improvement = f'<p class="improvement"><b>Largest gap in the score</b> {improvements[key]}</p>'
        name = escape(company["name"])
        label, why = name, ""
        kind = runs = ""
        if fact := facts.get(company["name"]):
            kind = f' data-type="{fact["type"]}"'
            label = f'<span>{name}<small>{host_facts.TYPES[fact["type"]]}</small></span>'
            facts_date = fact["checked"]
            runs = host_facts.company_html(fact, facts_date, _display_date(facts_date))
        if main := company["main_model"]:
            mix = company["mix"]
            shown = mix[0]["name"] + (f" + {len(mix) - 1} more" if len(mix) > 1 else "") if mix else main["name"]
            label = f'<span>{name}<small>{escape(shown)}</small></span>'
            why = (f'<p class="basis">Main model: {escape(main["name"])}, released {_display_date(main["released"])}. '
                   f'{escape(main["basis"])}</p>')
            if mix:
                alone = reviewed[company["name"], main["name"]]["points"]
                why += (f'<p class="basis">Size and training are averaged over the models people use most on OpenRouter. '
                        f'On its main model alone, this maker would get {alone} points.</p>')
            else:
                why += '<p class="basis">Too little graded use on OpenRouter to average, so we score the main model.</p>'
        logo = versioned("logos/" + COMPANY_LOGOS[company["name"]] + ".svg")
        score = company["points"] / company["max_points"]
        failed = [k for k in CRITERION_NAMES if grades[k].get("recheck_failed")]
        alert = ""
        overall = f'<b>{score:.0%}</b>'
        if failed:
            links = ", ".join(f'<a href="#{company_id}-{k}">{escape(CRITERION_NAMES[k])}</a>' for k in failed)
            alert = f'<p class="retained">* We kept earlier grades after incomplete rechecks for {links}.</p>'
            overall = (f'<b class="pending" title="Includes earlier grades after incomplete rechecks" '
                       f'aria-label="{score:.0%} overall, recheck incomplete">{score:.0%}</b>')
        low, high = company["rank_low"], company["rank_high"]
        spread = f"{low}" if low == high else f"{low}–{high}"
        return (
            f'<details class="company" data-name="{name}"{kind} id="{company_id}"><summary><span>{company["rank"]}<small title="Rank range when our weights change">{spread}</small></span><strong>'
            f'<img src="./{logo}" width="24" height="24" alt="">{label}</strong>'
            f'<span class="strip" aria-hidden="true">{"".join(bars)}</span>'
            f'<span class="grade" aria-label="Request energy {grades["per_request_energy"]["g"]} of 3">'
            f'{grades["per_request_energy"]["g"]}/3</span>'
            f'{overall}</summary>'
            f'<div class="evidence"><div class="sum"><b>{company["points"]} of {company["max_points"]} points</b>'
            f'<a href="#{company_id}">Company permalink</a></div>{alert}{why}'
            '<div class="grade-head"><span>Criterion</span><span>Grade</span><span>Weight</span><span>Points</span></div>'
            f'<div class="checks">{"".join(evidence)}</div>'
            f'<p>Public evidence on {company["published_criteria"]} of {company["applicable_criteria"]} criteria.</p>{improvement}{runs}'
            f'<a href="{REPO_URL}/issues/new?template=provider-data-correction.yml">Tell us if we got it wrong</a>'
            '</div></details>'
        )

    def ranking(role: str, title: str) -> str:
        group = [c for c in companies if c["role"] == role]
        if len({c["max_points"] for c in group}) != 1:
            raise ValueError(f"Inconsistent disclosure denominators for {role}")
        group.sort(key=lambda c: (-c["points"], c["name"].casefold()))
        counts = index["summary"]["coverage_by_role"][role]
        rows = [row(company) for company in group]
        # Bar widths follow the weights, so the filled share of a strip is the score.
        keys = [k for k in CRITERION_NAMES if group[0]["grades"][k]["g"] != "na"]
        widths = " ".join(f"minmax(0,{CRITERIA_WEIGHTS[k]}fr)" for k in keys)
        heads = "".join(f'<span title="{escape(CRITERION_NAMES[k])}" data-head="{k}">'
                        f'<svg aria-hidden="true"><use href="#{k}"/></svg></span>' for k in keys)
        labels = "".join(f'<span><svg aria-hidden="true"><use href="#{k}"/></svg>'
                         f'{escape(CRITERION_NAMES[k])} ×{CRITERIA_WEIGHTS[k]}</span>' for k in keys)
        arrow = '<span class="direction" role="img" aria-label="Sorted highest first">↓</span>'
        return (f'<section style="--bars:{widths}" id="{role}s"><div class="list-head">'
                f'<div class="group-title"><h3>{title} <span>{len(group)}</span></h3>'
                f'<span class="basis"><a href="#coverage">Evidence on {counts["published_fields"]}/{counts["applicable_fields"]} fields</a>'
                f' · Allocated API energy {counts["api_energy"]}/{counts["companies"]}</span></div>'
                '<span class="rank-label">Rank<small>Range</small></span><span>Company</span>'
                f'<details class="bar-key"><summary class="strip" aria-label="{title} criteria and weights">'
                f'{heads}</summary><div>{labels}</div></details>'
                f'<span class="measure"><span>Energy</span><small>Grade{arrow}</small></span>'
                f'<span class="percent">Overall{arrow}</span></div>\n'
                + "\n".join(rows) + '\n</section>')

    def other_models() -> str:
        rows = []
        for m in (m for m in index["models"] if not m["main"]):
            size = m["grades"]["model_size"]
            size_text = escape(rubric["model_size"][size["g"]])
            if size.get("src"):
                size_text = f'<a href="{escape(size["src"])}">{size_text}</a>'
            rows.append(f'<tr><th scope="row">{escape(m["name"])}</th><td>{escape(m["maker"])}</td>'
                        f'<td>{escape(m["released"])}</td>'
                        f'<td>{size_text}</td>'
                        f'<td>{m["points"] / m["max_points"]:.0%}</td></tr>')
        return "\n".join(rows)

    page = (ROOT / "scripts/rankings.html.in").read_text(encoding="utf-8")
    return (page.replace("@DATE@", escape(index["_meta"]["as_of"]))
            .replace("@DISPLAY_DATE@", _display_date(index["_meta"]["as_of"]))
            .replace("@METER@", f'{meters["in_band"]} of {meters["runs"]}')
            .replace("@ROUTER@", f'{router["abstained"]} of {router["models"]}')
            .replace("@THRESHOLD@", f'{router["threshold"]:.2f}')
            .replace("@MENU@", menu("index"))
            .replace("@THEME@", versioned("theme.css"))
            .replace("@STYLES@", versioned("rankings.css"))
            .replace("@SCRIPT@", versioned("rankings.js"))
            .replace("@USAGE@", _usage_note(index["_meta"]["usage"]))
            .replace("@MISREAD@", escape(validate_rankings.page_note(index["companies"])))
            .replace("@FINDING@", escape(initial_finding)).replace("@BUTTONS@", "\n".join(buttons))
            .replace("@HOSTS@", ranking("host", "Inference hosts"))
            .replace("@MAKERS@", ranking("maker", "Model makers"))
            .replace("@OTHERS@", other_models())
            .replace("@TYPES@", host_facts.filter_html(facts))
            .replace("@FACTS@", host_facts.table_html(facts, {name: anchor_of(name) for name in facts}))
            .replace("@RUBRIC@", json.dumps(rubric).replace("<", r"\u003c"))
            .replace("\u2014", "&#8212;"))


def catalogue_rows(index: dict[str, Any]) -> list[dict]:
    """Keep directory activity, disclosures and supported outputs independent."""
    scores = {c["zones_key"]: c for c in index["companies"]}
    locations = {p["name"]: p["confidence"] for p in index["providers"]}
    rows = []
    for key, service in tc.CATALOGUE["services"].items():
        score = scores.get(key)
        specialist = key in tc.SPECIALIST_PROVIDERS
        outputs = service["outputs"]
        role = service.get("role", "API")
        if score:
            role = "Model maker" if score["role"] == "maker" else "Inference host"
        rows.append({
            "key": key, "label": service["label"], "slug": service.get("slug", ""),
            "group": service.get("operator_group", ""), "status": service["status"],
            "role": role, "outputs": outputs, "company": score["name"] if score else "",
            "confidence": locations.get(key, "Unmapped"),
            "estimate": "Specialist" if specialist else "Text only" if "text" in outputs else "Unconfirmed",
            "url": service.get("source") or "https://openrouter.ai/provider/" + service["slug"],
        })
    return sorted(rows, key=lambda r: r["label"].casefold())


def render_html(index: dict[str, Any], history: dict[str, Any]) -> str:
    """Render docs/disclosure-index.html (zero external requests, zero em-dashes)."""
    snaps = history.get("snapshots", [])
    changelog_items = []
    for idx in range(len(snaps) - 1, -1, -1):
        cur = snaps[idx]
        if idx == 0:
            bullets = [
                f"Baseline index snapshot: {len(cur['companies'])} companies graded across "
                f"{len(cur['criteria'])} criteria and {len(cur['providers'])} mapped inference providers."
            ]
        else:
            diff = diff_snapshots(snaps[idx - 1], cur)
            bullets = [line[2:] if line.startswith("- ") else line for line in format_diff_markdown(diff)]
        changelog_items.append({
            "date": cur["date"],
            "commit": cur["commit"],
            "note": cur.get("note", ""),
            "bullets": bullets,
        })

    payload = {
        "meta": index["_meta"],
        "summary": index["summary"],
        "companies": index["companies"],
        "models": index["models"],
        "providers": index["providers"],
        "zones": index["zones"],
        "changelog": changelog_items,
        "catalogue": catalogue_rows(index),
    }
    embedded_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")

    as_of = index["_meta"]["as_of"]
    ver = index["_meta"]["index_version"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>The data behind the rankings | Gramly</title>
<meta name="description" content="Download what AI companies publish about energy, location and chips, with the grid and PUE numbers we use and where they come from.">
<link rel="canonical" href="https://fiacrerougieux.github.io/gramly/disclosure-index.html">
<link rel="icon" type="image/svg+xml" href="./favicon.svg">
<style>{(ROOT / "docs/theme.css").read_text(encoding="utf-8")}</style>
<style>
h3{{font-size:20px}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}
.downloads{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 6px}}
.controls{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0 16px}}
input[type="search"]{{min-width:220px}}
.tier-grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:14px 0}}
.tier-card{{background:var(--surface);border:1px solid var(--rule);padding:10px 12px;border-top:3px solid var(--accent)}}
.tier-card b{{font:600 26px/1.1 Georgia,serif;display:block}}
.tier-card span:not(.badge){{font-size:12px;color:var(--secondary);display:block;margin-top:4px}}
.badge{{display:inline-block;padding:2px 7px;border-radius:3px;font-size:12px;font-weight:700;letter-spacing:.03em}}
.t-S{{background:#0d5c54;color:#fff}}
.t-A{{background:#1c7c71;color:#fff}}
.t-B{{background:#276960;color:#fff}}
.t-C{{background:#d4e5df;color:#183a3a}}
.t-D{{background:#ead9c5;color:#5a3713}}
.t-F{{background:#e6c9c1;color:#6c2414}}
.conf-official{{background:#d8ede6;color:#0d5c54}}
.conf-declared{{background:#e3ecf5;color:#1d4e78}}
.conf-reported{{background:#f2ead8;color:#6d4c16}}
.conf-inferred{{background:#f0dfd8;color:#73341c}}
.conf-unknown{{background:#e3e5e4;color:#475452}}
.wrap{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px;text-align:left}}
th,td{{border-bottom:1px solid var(--rule);padding:9px 8px;vertical-align:top;font-variant-numeric:tabular-nums}}
th.num,td.num{{text-align:right}}
th{{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink);background:var(--faint)}}
tr:last-child td{{border-bottom:0}}
.company-logo{{vertical-align:middle;margin-right:8px}}
.initial{{display:inline-block;box-sizing:border-box;width:22px;height:22px;border:1px solid var(--secondary);border-radius:5px;color:var(--ink);font:600 12px/20px system-ui,sans-serif;text-align:center}}
@media(prefers-color-scheme:dark){{img.company-logo{{filter:invert(1)}}}}
.dots{{display:inline-flex;gap:3px;vertical-align:middle}}
.dots i{{width:8px;height:8px;border-radius:50%;background:var(--rule);display:inline-block}}
.dots i.on{{background:var(--accent)}}
.timeline{{list-style:none;padding:0;margin:14px 0}}
.timeline>li{{background:var(--surface);border:1px solid var(--rule);border-left:3px solid var(--accent);padding:12px 16px;margin-bottom:12px}}
.timeline ul{{margin:6px 0 0;padding-left:18px;font-size:14px}}
pre.cite{{background:var(--surface);border:1px solid var(--rule);padding:12px 14px;overflow-x:auto;font-size:13px;line-height:1.45;border-radius:4px}}
details.ev summary{{cursor:pointer;color:var(--accent);font-size:13px}}
details.ev ul{{margin:6px 0 0;padding-left:18px;font-size:13px}}
@media(max-width:760px){{.stats{{grid-template-columns:repeat(2,1fr)}}.tier-grid{{grid-template-columns:repeat(3,1fr)}}}}
</style>
</head>
<body class="tool-page">
{menu("disclosure-index", inline=True)}
<main id="main-content" tabindex="-1">
<header>
  <div class="eyebrow">Gramly &nbsp; / &nbsp; Provider data &nbsp; / &nbsp; {as_of}</div>
  <h1>The data behind the rankings</h1>
  <div class="nav-links">
    <a href="https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md">Data licences</a>
    <a href="./evidence.html#downloads">Decision study and measured factors</a>
    <a href="https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md">Methods</a>
    <a href="https://github.com/fiacrerougieux/gramly#citation">Cite Gramly</a>
  </div>
  <p>This is everything we have on what AI companies publish: where they run models, on what chips and how much energy a request takes. You can filter it here or download the lot. We call it the AI Inference Disclosure Index if you need to cite it.</p>
  <div class="nav-links">
    <a href="#sec-catalogue">Browse all services</a>
    <a href="https://github.com/fiacrerougieux/gramly/blob/main/reports/Disclosure%20changelog.md">What changed</a>
    <a href="https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml">Tell us if we got it wrong</a>
  </div>
  <div class="downloads">
    <a class="btn" href="https://raw.githubusercontent.com/fiacrerougieux/gramly/main/data/disclosure_index.json">Download JSON (v{ver})</a>
    <a class="btn" href="https://raw.githubusercontent.com/fiacrerougieux/gramly/main/data/disclosure_index.schema.json">JSON Schema</a>
    <a class="btn" href="https://raw.githubusercontent.com/fiacrerougieux/gramly/main/data/disclosure_index_companies.csv">Companies CSV</a>
    <a class="btn" href="https://raw.githubusercontent.com/fiacrerougieux/gramly/main/data/disclosure_index_providers.csv">Providers CSV</a>
  </div>
</header>

<section aria-labelledby="sec-summary">
  <h2 id="sec-summary">How many companies in each tier</h2>
  <p class="note">For request energy, grade 3 requires API figures based on readings from the serving hardware. An API estimate based on assumed power earns 1. <a href="./index.html#request-energy">Compare the methods</a>.</p>
  <div class="stats" id="stats"></div>
  <div class="tier-grid" id="tier-grid"></div>
  <p class="note">We use eight criteria. Our editorial weights give location, model size and energy per request 4x. Hardware counts 2x. PUE, carbon accounting, water and manufacturing, and training count 1x. If a maker's models score below 2 for size on average and it lacks a grade 3 API allocation, it can’t get above Tier C. Nobody has reached Tier S yet (75% or more). We only count documents the company has published itself and that we can link to.</p>
</section>

<section aria-labelledby="sec-companies">
  <h2 id="sec-companies">Company by company</h2>
  <div class="controls">
    <label for="co-role">Role:</label>
    <select id="co-role">
      <option value="all">All companies</option>
      <option value="maker">Model makers</option>
      <option value="host">API hosts</option>
    </select>
    <label for="co-tier">Tier:</label>
    <select id="co-tier">
      <option value="all">All tiers</option>
      <option value="S">Tier S</option>
      <option value="A">Tier A</option>
      <option value="B">Tier B</option>
      <option value="C">Tier C</option>
      <option value="D">Tier D</option>
      <option value="F">Tier F</option>
    </select>
    <input id="co-search" type="search" placeholder="Filter company name..." aria-label="Filter company name">
  </div>
  <div class="wrap" id="co-table" role="region" aria-label="Model makers" tabindex="0" aria-live="polite"></div>
  <p class="note">The spread columns show how wide our CO2e range is (high divided by low) for the same request (gpt-oss-120b, 500 in / 500 out). First knowing only the company name, then with what it publishes today, then if it published everything about its infrastructure.</p>
</section>

<section aria-labelledby="sec-models">
  <h2 id="sec-models">Model by model</h2>
  <div class="wrap" id="mo-table" role="region" aria-label="Other models" tabindex="0"></div>
  <p class="note">Maker size and training grades use listed token shares where available, with the main model as fallback. The other five grades (location, PUE, hardware, accounting, water) belong to the company, so all its models share them.</p>
</section>

<section aria-labelledby="sec-catalogue">
  <h2 id="sec-catalogue">Service catalogue</h2>
  <p>Search {len(payload["catalogue"])} services by name, alias or output. The {index["summary"]["company_count"]} ranked companies have a separate disclosure review. A listing alone tells us neither who runs a request nor where it runs.</p>
  <p class="note">OpenRouter snapshot, {tc.CATALOGUE["_meta"]["as_of"]}. Registry only means absent from the public directory that day. Direct services have their own product links. Text estimates require a supported model or a supplied size. Specialist outputs need separate energy measurements.</p>
  <div class="controls">
    <input type="search" id="cat-search" aria-label="Search services" placeholder="Service, alias or output">
    <select id="cat-filter" aria-label="Filter service catalogue">
      <option value="all">All services</option><option>Ranked</option><option>Unranked</option>
      <option>Specialist</option><option>Unmapped</option><option value="registry only">Registry only</option>
      <option value="unresolved">Unresolved</option><option value="direct">Direct services</option>
    </select>
    <a href="{REPO_URL}/raw/main/data/provider_catalogue.json">Catalogue JSON</a>
  </div>
  <p class="note" id="cat-count" aria-live="polite"></p>
  <div class="wrap" role="region" aria-label="Service catalogue" tabindex="0">
    <table><thead><tr><th>Service</th><th>Role</th><th>Outputs</th><th>Ranking</th><th>Location confidence</th><th>Estimator</th></tr></thead>
    <tbody id="cat-rows"></tbody></table>
  </div>
  <div class="controls"><button id="cat-prev" type="button">Previous</button><button id="cat-next" type="button">Next</button></div>
</section>

<section aria-labelledby="sec-providers">
  <h2 id="sec-providers">Where each provider runs</h2>
  <div class="controls">
    <label for="pr-conf">Location confidence:</label>
    <select id="pr-conf">
      <option value="all">All confidence levels</option>
      <option value="official">Official docs</option>
      <option value="declared">Declared country</option>
      <option value="reported">Trade press / reported</option>
      <option value="inferred">Inferred</option>
      <option value="unknown">Unknown</option>
    </select>
    <label for="pr-flag">Filter:</label>
    <select id="pr-flag">
      <option value="all">All providers</option>
      <option value="pue">Published PUE</option>
      <option value="btm">On-site fossil gas (BTM)</option>
      <option value="hourly">Hourly CFE disclosed</option>
      <option value="weights">Weighted midpoint</option>
    </select>
    <input id="pr-search" type="search" placeholder="Search provider or zone..." aria-label="Search provider or grid zone">
  </div>
  <div class="wrap" id="pr-table" role="region" aria-label="Inference hosts" tabindex="0" aria-live="polite"></div>
  <p class="note">The range spans the mapped grids in lifecycle gCO2e/kWh, before any on-site gas use. A weighted midpoint uses provider weights if they cover every zone, then capacity shares for a matching group. Otherwise each zone counts equally. Renewable contracts are shown separately.</p>
</section>

<section aria-labelledby="sec-changelog">
  <h2 id="sec-changelog">What has changed</h2>
  <p class="note">{escape(HISTORY_METHOD)}</p>
  <ul class="timeline" id="changelog"></ul>
</section>

<section aria-labelledby="sec-cite">
  <h2 id="sec-cite">Cite this</h2>
  <pre class="cite" id="cite-box" role="region" aria-label="BibTeX citation" tabindex="0"></pre>
  <p class="note">If you need to pin an exact version, the SHA-256 checksums of the inputs are in <code>data/disclosure_index.json</code> under <code>_meta.input_hashes</code>.</p>
</section>

<footer>
  <a href="./calculator.html#tools">Gramly calculator</a> · <a href="./lab/calibration.html">Calibration leaderboard</a> · <a href="https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md">Licences and sources</a><br>
  Self-contained offline snapshot generated by <code>scripts/build_disclosure_index.py</code>. No external scripts or network requests.
</footer>
</main>
<script>
const INDEX = {embedded_json};
const logos = {json.dumps({name: versioned("logos/" + key + ".svg") for name, key in (COMPANY_LOGOS | PROVIDER_LOGOS).items()})};
function companyLogo(name) {{
  return logos[name] ? '<img class="company-logo" src="./' + logos[name] + '" width="22" height="22" alt="">' :
    '<span class="company-logo initial" aria-hidden="true">' + esc(name.charAt(0)) + '</span>';
}}
const el = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const S = INDEX.summary;
const M = INDEX.meta;

el('stats').innerHTML = [
  [S.company_count, 'Graded companies (' + S.maker_count + ' makers, ' + S.host_count + ' hosts)'],
  [S.s_tier_count + ' / ' + S.company_count, 'In Tier S (75% or more)'],
  [S.provider_count, 'Mapped services'],
  [S.zone_count, 'Grid zones'],
].map(([v, l]) => '<div><b>' + esc(v) + '</b><span>' + esc(l) + '</span></div>').join('');

el('tier-grid').innerHTML = M.tiers.map(t =>
  '<div class="tier-card"><span class="badge t-' + esc(t.code) + '">Tier ' + esc(t.code) + '</span>' +
  '<b>' + esc(S.tier_counts[t.code] || 0) + '</b><span>' + esc(t.label) + '</span></div>'
).join('');

function dots(g) {{
  if (g === 'na') return '<span class="note">n/a</span>';
  const n = Number(g) || 0;
  const level = n && Math.max(1, Math.floor(n));
  return '<span class="dots" role="img" title="' + n + ' of 3" aria-label="' + n + ' of 3">' +
    [1,2,3].map(i => '<i class="' + (i <= level ? 'on' : '') + '"></i>').join('') + '</span>';
}}

function renderCompanies() {{
  const role = el('co-role').value;
  const tier = el('co-tier').value;
  const q = el('co-search').value.trim().toLowerCase();
  const rows = INDEX.companies.filter(c =>
    (role === 'all' || c.role === role) &&
    (tier === 'all' || c.tier === tier) &&
    (!q || c.name.toLowerCase().includes(q))
  );
  const critLabels = {{
    location: 'Loc', pue: 'PUE', hardware: 'HW', model_size: 'Size',
    per_request_energy: 'Req E', accounting: 'Acct', water_embodied: 'W/Emb', training: 'Train'
  }};
  const head = ['Company', 'Role', 'Tier', 'Score', 'ISO Boundary', ...M.criteria.map(k => critLabels[k] || k), 'Spread (today -> full)'];
  const body = rows.map(c => {{
    const bt = c.boundary_transparency || {{}};
    const evItems = M.criteria.map(k => {{
      const g = c.grades[k] || {{}};
      if (!g.src && !g.note) return '';
      const link = g.src ? ' <a href="' + esc(g.src) + '" target="_blank" rel="noopener">source</a>' : '';
      const reviewed = Object.entries(g.reviewed || {{}}).map(([label, url]) =>
        '<a href="' + esc(url) + '">' + esc(label) + '</a>').join(' · ');
      const status = g.recheck_failed ? 'Recheck incomplete ' + esc(g.recheck_failed) + '. Earlier grade retained. ' : '';
      return '<li><b>' + esc(k) + ' (' + esc(g.g) + '):</b> ' + status + esc(g.note || g.quote || '') + link +
        (reviewed ? ' Pages reviewed · ' + reviewed : '') + ' · Checked ' + esc(g.checked) + '</li>';
    }}).filter(Boolean).join('');
    const rfpLi = bt.rfp_question ? '<li><b>RFP boundary check:</b> ' + esc(bt.rfp_question) + ' (<a href="./lab/datacenter.html">See ISO 30134-2 meter boundaries</a>)</li>' : '';
    const details = (evItems || rfpLi) ? '<details class="ev"><summary>Evidence &amp; RFP check</summary><ul>' + rfpLi + evItems + '</ul></details>' : '';
    const sp = (c.spread_today ? c.spread_today + 'x' : 'n/a') + ' -> ' + (c.spread_full ? c.spread_full + 'x' : 'n/a');
    const bScore = bt.boundary_score ?? 0;
    const bCls = bScore >= 2 ? 'conf-official' : bScore === 1 ? 'conf-reported' : 'conf-unknown';
    const bTitle = 'PUE cat: ' + (bt.pue_category || 'undisclosed') + ' | Per-req: ' + (bt.per_request_boundary || 'undisclosed');
    return '<tr>' +
      '<td>' + companyLogo(c.name) + '<b>' + esc(c.name) + '</b>' + (c.main_model ? ' <span class="note">' + esc(c.main_model.name) + '</span>' : '') + details + '</td>' +
      '<td>' + esc(c.role) + '</td>' +
      '<td><span class="badge t-' + esc(c.tier) + '">' + esc(c.tier) + '</span></td>' +
      '<td class="num">' + esc(c.points) + '/' + esc(c.max_points) + ' (' + esc(c.share_pct) + '%)</td>' +
      '<td><span class="badge ' + bCls + '" title="' + esc(bTitle) + '">' + esc(bScore) + '/3</span></td>' +
      M.criteria.map(k => '<td>' + dots(c.scored[k]) + '</td>').join('') +
      '<td class="num">' + esc(sp) + '</td></tr>';
  }}).join('');
  el('co-table').innerHTML = '<table><thead><tr>' +
    head.map((h, i) => '<th scope="col"' + (i === 3 || i === head.length - 1 ? ' class="num"' : '') + '>' + esc(h) + '</th>').join('') +
    '</tr></thead><tbody>' + (body || '<tr><td colspan="' + head.length + '">No companies match the active filter.</td></tr>') + '</tbody></table>';
}}

el('mo-table').innerHTML = '<table><thead><tr>' +
  ['Model', 'Maker', 'Released', 'Tier', 'Score', 'Size', 'Req E', 'Train'].map(h => '<th scope="col">' + h + '</th>').join('') +
  '</tr></thead><tbody>' + INDEX.models.map(m =>
    '<tr><td><b>' + esc(m.name) + '</b>' + (m.main ? ' <span class="badge">main</span>' : '') + '</td><td>' + esc(m.maker) + '</td><td>' + esc(m.released) + '</td>' +
    '<td><span class="badge t-' + esc(m.tier) + '">' + esc(m.tier) + '</span></td><td class="num">' + esc(m.points) + '/' + esc(m.max_points) + ' (' + esc(m.share_pct) + '%)</td>' +
    ['model_size', 'per_request_energy', 'training'].map(k => {{
      const g = m.grades[k];
      const critLabel = k === 'model_size' ? 'model size' : k === 'per_request_energy' ? 'request energy' : 'training';
      const aria = esc(m.name + ' ' + critLabel + ': ' + g.g + '/3 (source)');
      return '<td title="' + esc(g.quote || g.note || '') + '">' + (g.src ? '<a href="' + esc(g.src) + '" target="_blank" rel="noopener" aria-label="' + aria + '">' + dots(g.g) + '</a>' : dots(g.g)) + '</td>';
    }}).join('') + '</tr>').join('') + '</tbody></table>';

function showServices(start=0) {{
  const query = el('cat-search').value.trim().toLowerCase();
  const filter = el('cat-filter').value;
  const matches = INDEX.catalogue.filter(s => {{
    const rank = s.company ? 'Ranked' : 'Unranked';
    return ['all', rank, s.status, s.estimate, s.confidence].includes(filter) &&
      [s.key, s.label, s.slug, s.group, s.role, s.company, ...s.outputs].join(' ').toLowerCase().includes(query);
  }});
  const end = Math.min(start + 15, matches.length);
  el('cat-count').textContent = end ? (start + 1) + ' to ' + end + ' of ' + matches.length : 'No matching services.';
  el('cat-rows').innerHTML = matches.slice(start, end).map(s =>
    '<tr><td><a href="' + esc(s.url) + '">' + esc(s.label) + '</a><br><small>' +
    esc([s.key === s.label ? '' : s.key, s.group, s.status].filter(Boolean).join(' · ')) +
    '</small></td><td>' + esc(s.role) + '</td><td>' + esc(s.outputs.join(', ') || 'Unconfirmed') +
    '</td><td>' + esc(s.company || 'Unranked') + '</td><td>' + esc(s.confidence) +
    '</td><td>' + esc(s.estimate) + '</td></tr>').join('');
  el('cat-prev').disabled = start === 0;
  el('cat-next').disabled = end === matches.length;
  el('cat-prev').onclick = () => showServices(start - 15);
  el('cat-next').onclick = () => showServices(end);
}}
['cat-search','cat-filter'].forEach(id => el(id).addEventListener('input', () => showServices()));
showServices();

function renderProviders() {{
  const conf = el('pr-conf').value;
  const flag = el('pr-flag').value;
  const q = el('pr-search').value.trim().toLowerCase();
  const rows = INDEX.providers.filter(p => {{
    if (conf !== 'all' && p.confidence !== conf) return false;
    if (flag === 'pue' && p.pue_published === null) return false;
    if (flag === 'btm' && !p.has_btm_gas) return false;
    if (flag === 'hourly' && p.procurement_matching !== 'hourly') return false;
    if (flag === 'weights' && !p.grid_midpoint_weighted) return false;
    if (q) {{
      const hay = (p.name + ' ' + p.resolved_zones.join(' ') + ' ' + (p.disclosure_company || '')).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  const head = ['Provider', 'Confidence', 'Zones', 'Grid gCO2e/kWh (min / mid / max)', 'PUE (pub or band)', 'Flags', 'Tier'];
  const body = rows.map(p => {{
    const gi = p.grid_intensity_g_per_kwh;
    const gridStr = gi.mid !== null ? gi.min + ' / ' + gi.mid + ' / ' + gi.max : 'n/a';
    const pueStr = p.pue_published !== null ? p.pue_published + ' (pub)' : p.pue_band[0] + ' to ' + p.pue_band[2] + (p.pue_class ? ' (' + p.pue_class + ')' : '');
    const flags = [];
    if (p.has_zone_pue) flags.push('zone-PUE');
    if (p.has_btm_gas) flags.push('BTM-gas');
    if (p.procurement_matching === 'hourly') flags.push('hourly-CFE');
    else if (p.procurement_matching === 'annual') flags.push('annual-REC/PPA');
    if (p.grid_midpoint_weighted) flags.push('weighted');
    const zPreview = p.resolved_zones.slice(0, 4).join(', ') + (p.resolved_zones.length > 4 ? ' (+' + (p.resolved_zones.length - 4) + ')' : '');
    const tierBadge = p.disclosure_tier ? '<span class="badge t-' + esc(p.disclosure_tier) + '">' + esc(p.disclosure_tier) + '</span>' : '<span class="note">ungraded</span>';
    return '<tr>' +
      '<td>' + companyLogo(p.disclosure_company || p.name) + '<b>' + esc(p.name) + '</b></td>' +
      '<td><span class="badge conf-' + esc(p.confidence) + '">' + esc(p.confidence) + '</span></td>' +
      '<td>' + esc(p.zone_count) + ': <span class="note">' + esc(zPreview) + '</span></td>' +
      '<td class="num">' + esc(gridStr) + '</td>' +
      '<td class="num">' + esc(pueStr) + '</td>' +
      '<td>' + esc(flags.join(', ') || 'none') + '</td>' +
      '<td>' + tierBadge + '</td></tr>';
  }}).join('');
  el('pr-table').innerHTML = '<p class="note">Showing ' + rows.length + ' of ' + INDEX.providers.length + ' providers.</p>' +
    '<table><thead><tr>' + head.map((h, i) => '<th scope="col"' + (i === 3 || i === 4 ? ' class="num"' : '') + '>' + esc(h) + '</th>').join('') +
    '</tr></thead><tbody>' + (body || '<tr><td colspan="7">No providers match the active filter.</td></tr>') + '</tbody></table>';
}}

el('changelog').innerHTML = INDEX.changelog.map(item =>
  '<li><b>' + esc(item.date) + '</b> <code>' + esc(item.commit) + '</code>' +
  (item.note ? ' <span class="note">' + esc(item.note) + '</span>' : '') +
  '<ul>' + item.bullets.map(b => '<li>' + esc(b) + '</li>').join('') + '</ul></li>'
).join('');

el('cite-box').textContent =
  '@dataset{{gramly_disclosure_index_' + M.as_of.slice(0, 4) + ',\\n' +
  '  author    = {{Rougieux, Fiacre}},\\n' +
  '  title     = {{Gramly AI Inference Disclosure Index}},\\n' +
  '  version   = {{' + M.index_version + '}},\\n' +
  '  year      = {{' + M.as_of.slice(0, 4) + '}},\\n' +
  '  url       = {{' + M.repository + '}}\\n' +
  '}}';

['co-role', 'co-tier', 'co-search'].forEach(id => el(id).addEventListener('input', renderCompanies));
['pr-conf', 'pr-flag', 'pr-search'].forEach(id => el(id).addEventListener('input', renderProviders));
renderCompanies();
renderProviders();
</script>
</body>
</html>
"""


def _load_history() -> dict[str, Any]:
    if OUT_HISTORY.exists():
        return json.loads(OUT_HISTORY.read_text(encoding="utf-8"))
    return {"_meta": {"description": "Disclosure index snapshot history.", "schema_version": SCHEMA_VERSION}, "snapshots": []}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or verify the Gramly AI Inference Disclosure Index.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if generated files are stale or invalid.")
    ap.add_argument("--diff", nargs=2, metavar=("OLD_JSON", "NEW_JSON"), help="Print Markdown diff between two index JSON files.")
    ap.add_argument("--record-snapshot", action="store_true", help="Append current state to data/disclosure_history.json if changed.")
    ap.add_argument("--note", default="", help="Optional release/change note for --record-snapshot.")
    ap.add_argument("--commit", default="working-tree", help="Optional commit label for --record-snapshot.")
    ap.add_argument("--seed-git-history", action="store_true", help="Rebuild data/disclosure_history.json from git history.")
    args = ap.parse_args(argv)
    if args.check and (args.seed_git_history or args.record_snapshot or args.diff):
        ap.error("--check cannot be combined with --seed-git-history, --record-snapshot or --diff")

    if args.diff:
        old_doc = json.loads(Path(args.diff[0]).read_text(encoding="utf-8"))
        new_doc = json.loads(Path(args.diff[1]).read_text(encoding="utf-8"))
        diff = diff_snapshots(snapshot_from_index(old_doc), snapshot_from_index(new_doc))
        print("\n".join(format_diff_markdown(diff)))
        return 0

    try:
        index = build_index()
    except ValueError as exc:
        print(f"Cannot build disclosure index: {exc}", file=sys.stderr)
        return 1
    schema = json.loads(OUT_SCHEMA.read_text(encoding="utf-8"))
    schema_errors = validate_against_schema(index, schema)
    if schema_errors:
        for err in schema_errors:
            print(f"SCHEMA ERROR: {err}", file=sys.stderr)
        return 1

    history = seed_history_from_git() if args.seed_git_history else _load_history()
    # Older compact files summed grades without weighting them. Preserve the
    # recorded facts and dates, and derive comparable scores from those facts.
    history["_meta"].update(schema_version=SCHEMA_VERSION, weights=CRITERIA_WEIGHTS, scoring=HISTORY_METHOD)
    snaps = history["snapshots"]
    for old in snaps:
        for company in old["companies"].values():
            _score_snapshot(company)
    snap = snapshot_from_index(index, commit=args.commit, note=args.note)
    if not snaps or diff_snapshots(snaps[-1], snap)["has_changes"]:
        if args.record_snapshot:
            snaps.append(snap)
            print(f"Recording snapshot for {snap['date']} ({args.commit}).")
        else:
            # Show changes since the last explicit snapshot without inventing
            # a new historical record on every build.
            snaps = [*snaps, {**snap, "commit": "current index", "note": ""}]
    elif args.record_snapshot:
        print("No disclosure changes since latest snapshot.")
    timeline = {**history, "snapshots": snaps}

    rendered = {
        OUT_JSON: json.dumps(index, indent=2, ensure_ascii=False) + "\n",
        OUT_COMPANIES_CSV: render_companies_csv(index),
        OUT_PROVIDERS_CSV: render_providers_csv(index),
        OUT_HISTORY: json.dumps(history, indent=2, ensure_ascii=False) + "\n",
        OUT_CHANGELOG: render_changelog(index, timeline),
        OUT_HTML: render_html(index, timeline),
        ROOT / "docs/index.html": render_rankings(index),
    }

    if args.check:
        stale = []
        for path, expected in rendered.items():
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                stale.append(str(path.relative_to(ROOT)))
        if stale:
            print(
                "Stale disclosure index artifacts: " + ", ".join(stale)
                + ". Run: python3 scripts/no_network.py -- python3 scripts/build_disclosure_index.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"Disclosure index verified OK ({index['summary']['company_count']} companies, "
            f"{index['summary']['provider_count']} providers, {index['summary']['zone_count']} zones)."
        )
        return 0

    for path, content in rendered.items():
        path.write_text(content, encoding="utf-8")
    print(
        f"Wrote disclosure index v{index['_meta']['index_version']} "
        f"({index['summary']['company_count']} companies, {index['summary']['provider_count']} providers, "
        f"{index['summary']['zone_count']} zones)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
