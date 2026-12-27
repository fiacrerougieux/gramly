"""Build the disclosure decision study and measured electricity catalogue offline.

Run after the disclosure index, router audit and whole-server validations.
    python3 scripts/no_network.py -- python3 scripts/build_reporting.py --check
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from disclosure import grade_level  # noqa: E402
from scripts import build_disclosure_index as index_builder, disclosure_value as value  # noqa: E402
from scripts import measured_factors as meters, routing_study as study  # noqa: E402
from scripts.reporting_page import render_page, render_note  # noqa: E402

PUBLIC = ROOT / "docs" / "reporting"
NOTES = ROOT / "research_notes" / "Disclosure value"
METHOD = "1.1.0"
INPUTS = {
    "data/disclosure_index.json": "Company grades and provider links",
    "data/openrouter_endpoints_snapshot.json": "Endpoint availability and prices",
    "reports/Router baseline audit.manifest.json": "Workload, original sources, input hashes and result digest",
    "data/mlperf_power_runs.json": "MLCommons power logs and credited throughput, Apache-2.0",
    "data/orfeo_llm_server.json": "ORFEO PDU and API data, Area Science Park, CC BY 4.0",
    "scripts/routing_study.py": "Joint placement and facility overhead assumptions",
    "scripts/validate_light_load.py": "Meter filter and measured idle baseline",
    "scripts/validate_mlperf_power.py": "Eligible chat workloads",
    "scripts/serving_candidate.py": "Workload set and hardware definitions",
    "scripts/disclosure_value.py": "Exact placement and recommendation replay",
    "scripts/measured_factors.py": "Window conversions and allocation choices",
    "scripts/build_reporting.py": "Frozen role references and export method",
}
# The best grade observed per field in the 26 December index. Keep this historical
# comparator fixed across refreshes. It never controls live weights or rank.
REFERENCE_DATE = "2026-12-26"
# (weight, host cap, maker cap). None means inapplicable and 0 means no positive baseline.
REFERENCE = {
    "location": (4, 3, 2), "pue": (1, 2, 2), "hardware": (2, 1, 1),
    "model_size": (4, None, 3), "per_request_energy": (4, 2, 2), "accounting": (1, 3, 3),
    "water_embodied": (1, 1, 2), "training": (1, None, 0),
}


def coverage(index):
    """One row per criterion and role. Exclude N/A and zero ceilings from peer points."""
    fields = []
    for role, position in (("host", 1), ("maker", 2)):
        companies = [c for c in index["companies"] if c["role"] == role]
        for key in index["_meta"]["criteria"]:
            cells = [c["grades"][key] for c in companies if c["grades"][key]["g"] != "na"]
            weight, cap = REFERENCE[key][0], REFERENCE[key][position]
            # Makers can hold an averaged grade; count it at the whole grade it has reached.
            grades = [grade_level(c["scored"][key]) for c in companies if c["scored"][key] != "na"]
            fields.append(dict(
                role=role, field=key, label=index_builder.CRITERION_NAMES[key], applicable=len(cells),
                published=sum(g > 0 for g in grades), full=grades.count(3),
                **{f"grade_{g}": grades.count(g) for g in range(4)},
                earliest_check=min((c["checked"] for c in cells), default=None),
                latest_check=max((c["checked"] for c in cells), default=None),
                incomplete_rechecks=sum(bool(c.get("recheck_failed")) for c in cells),
                reference_date=REFERENCE_DATE, reference_weight=weight, reference_cap=cap,
                points_at_cap=weight * sum(min(cap, g) for g in grades) if cap else None,
                available_at_cap=weight * len(grades) * cap if cap else None,
                routing_test={"location": "advance zone", "pue": "range sensitivity"}.get(key, "untested"),
            ))
    return fields


def decision_table(fields, routing):
    """Keep observed public coverage, modelled dispatch and reporting uses distinct."""
    lookup = {(row["role"], row["field"]): row for row in fields}
    r = routing
    rows = []

    def add(field, signal, reporting, *, after=None, helped=None, given=False, timing="before dispatch"):
        before = r["known_mg"] if given else r["base_mg"]
        gain = before - after if after is not None else None
        if gain is not None and abs(gain) < value.EPS:
            gain = 0.0
        row = dict(field=field, signal=signal, timing=timing)
        for role in ("host", "maker"):
            counts = lookup.get((role, field))
            for column in ("applicable", "published", "full"):
                row[role + "_" + column] = counts[column] if counts else None
        rows.append(dict(**row, models=r["models"] if after is not None else None, helped=helped,
                         before_mg=before if after is not None else None, after_mg=after,
                         reduction_mg=gain, reduction_pct=100 * gain / before if gain is not None and before else None,
                         reporting_use=reporting))

    add("location", "Exact serving zone", "Check actual zones and failover before matching grid factors.",
        after=r["known_mg"], helped=r["helped"])
    add("location", "Zone message, half drawn independently", "Test a fallible message before using it as placement evidence.",
        after=r["noisy_known_mg"], helped=r["noisy_helped"])
    add("pue", "PUE alone", "Convert matched IT to facility electricity once.",
        after=r["pue_only_mg"], helped=r["pue_only_helped"])
    add("location+pue", "Serving zone and PUE together", "Match facility overhead to the actual sites and hours.",
        after=r["zone_and_pue_mg"], helped=r["zone_and_pue_helped"])
    add("pue", "PUE after learning the zone", "Use the same facility boundary across statements.",
        after=r["zone_and_pue_mg"], helped=r["pue_after_zone_helped"], given=True)
    add("location", "Serving zone in a receipt", "Reconcile the completed call with the actual grid zone.",
        after=r["base_mg"], helped=0, timing="after dispatch")
    for field, signal, reporting in (
        ("hardware", "Endpoint hardware and precision", "Check which measured workloads are comparable."),
        ("model_size", "Served revision and active parameters", "Identify the checkpoint and uncertainty in any compute estimate."),
        ("per_request_energy", "Allocated Wh and boundary", "Reconcile meter windows, idle pools and account totals."),
        ("accounting", "Electricity supply and matching interval", "Separate market-based claims from location-based figures."),
        ("water_embodied", "Water and manufacturing evidence", "Use separate components and their own allocation rules."),
        ("training", "Development energy and allocation horizon", "Avoid adding training twice to an existing service footprint."),
    ):
        add(field, signal, reporting, timing="untested")
    return rows


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def inventory():
    return [dict(path=name, sha256=digest((ROOT / name).read_text(encoding="utf-8")), scope=scope)
            for name, scope in INPUTS.items()]


def study_data():
    index = json.loads(index_builder.OUT_JSON.read_text(encoding="utf-8"))
    scores, baseline = study.inputs()
    audit = json.loads(study.audit.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    if (audit["headline"]["threshold"] != study.THRESHOLD or
            audit["workload"] != {"prompt_tokens": 1500, "output_tokens": 500}):
        raise ValueError("Review study assumptions after a router workload or threshold change")
    tables = value.evaluate(scores, index)
    routing = value.summary(tables)
    factors, allocation = meters.catalogue()
    tables.update(fields=coverage(index), factors=factors)
    tables["decisions"] = decision_table(tables["fields"], routing)
    return dict(
        method_version=METHOD, index_version=index["_meta"]["index_version"],
        index_date=index["_meta"]["as_of"], snapshot=audit["snapshot"]["checked"], audit_digest=baseline,
        workload=audit["workload"], grid=audit["grid"], threshold=study.THRESHOLD,
        price_multiple=value.CAP_MULTIPLE, reference_date=REFERENCE_DATE, sources=inventory(),
        roles=index["summary"]["coverage_by_role"], routing=routing, allocation=allocation, tables=tables,
        limitations=[
            "One synthetic request per model. No paired meter winners. No claim of emissions avoided.",
            "Unobserved placements use the joint routing study assumptions. Actual traffic shares are unknown.",
            "Supplier gains overlap. Do not add them. A receipt cannot change a completed request.",
            "The noisy message is an illustrative 50% independent redraw. No empirical reliability is inferred.",
            "Public grades do not establish the availability or accuracy of a signal. Blank effects are untested.",
            "Factors include prompt work per output token. The ORFEO rows overlap on one research server.",
            "Server electricity only. No facility overhead, grid conversion, prediction interval or universal ceiling.",
        ])


def rounded(obj):
    """Stable presentation precision. Never round inputs to the policy or the sums."""
    if isinstance(obj, float):
        return round(obj, 9)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return obj


def as_json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("Inconsistent CSV fields")
        writer.writerow(row)
    return out.getvalue()


def outputs():
    data = rounded(study_data())
    files = {PUBLIC / (name + ".csv"): as_csv(rows) for name, rows in data["tables"].items()}
    files[PUBLIC / "evidence.json"] = as_json(data)
    manifest = {k: data[k] for k in ("method_version", "index_version", "snapshot", "audit_digest", "sources")}
    manifest["factor_edition"] = meters.EDITION
    manifest["files"] = {path.name: digest(text) for path, text in files.items()}
    files[PUBLIC / "manifest.json"] = as_json(manifest)
    files[ROOT / "docs" / "evidence.html"] = render_page(data)
    files[NOTES / "README.md"] = render_note(data)
    files[NOTES / "inputs.csv"] = as_csv(data["sources"])
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    stale = []
    for path, text in outputs().items():
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        if args.check:
            stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        print("Stale reporting evidence: " + ", ".join(stale), file=sys.stderr)
        return 1
    print("Reporting evidence and measured factors are current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
