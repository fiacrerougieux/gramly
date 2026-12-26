"""Validate local attempt logs and optional receipts. Print aggregate JSON only.

    python3 scripts/no_network.py -- python3 scripts/review_receipts.py \
      --activity fixtures/usage/reporting/activity.jsonl --receipts fixtures/usage/reporting/receipts.jsonl

One JSON object per line. Replace supplier request IDs with matching private aliases
before loading. No names of users, prompts, responses, API keys or raw IDs belong here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from math import isclose, isfinite, fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_disclosure_index import validate_against_schema  # noqa: E402

SCHEMAS = {name: json.loads((ROOT / f"docs/reporting/{name}.schema.json").read_text(encoding="utf-8"))
           for name in ("activity", "receipt")}
MAX_SAFE = 2**53 - 1
IDENTITY = ("supplier", "account", "service")
COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate JSON property")
    return dict(pairs)


def safe_values(value):
    if isinstance(value, dict):
        return all(safe_values(v) for v in value.values())
    if isinstance(value, list):
        return all(safe_values(v) for v in value)
    if isinstance(value, (int, float)):
        return abs(value) <= MAX_SAFE and isfinite(value)
    if isinstance(value, str):
        return value == value.strip() and value.isprintable()
    return True


def validate(row, kind):
    """Structural validation plus constraints spanning multiple fields."""
    require(safe_values(row), "Non-finite or unsafe number, whitespace or control character")
    errors = validate_against_schema(row, SCHEMAS[kind])
    if errors:
        # Surface the field, never echo untrusted values or whole lines into a log.
        path = errors[0].split(":", 1)[0]
        raise ValueError(f"{path} violates the {kind} schema (check fields, types and units)")
    if row["input_tokens"] is not None:
        require(sum(row[k] or 0 for k in COUNTS[2:]) <= row["input_tokens"], "Cache exceeds input")
    start = datetime.fromisoformat(row["started_utc"])
    if kind == "activity":
        return
    require(start <= datetime.fromisoformat(row["ended_utc"]), "Reversed serving interval")
    require(row["correction_of"] == (row["revision"] - 1 or None), "Invalid correction chain")
    basis, scope, energy = row["basis"], row["scope"], row["energy_wh"]
    require((basis == "unknown") == (energy is None), "Missing or unclassified request energy")
    if energy is None:
        require(row["uncertainty_wh"] is None, "Uncertainty without energy")
    else:
        require(scope != "unknown" and row["evidence_ref"], "Missing boundary or evidence reference")
    require(row["pue"] is None or scope == "it", "Separate PUE only applies to IT energy")
    if basis == "measured":
        require(row["idle_rule"] == "full", "An exclusive measurement must retain the full reading")
    require(("window" in row) == (basis == "allocated"), "Use a window only for allocated energy")
    if basis == "allocated":
        window = row["window"]
        idle = window["idle_wh"]
        require(row["idle_rule"] == ("full" if idle is None else "above_idle"), "Inconsistent idle rule")
        available = window["total_wh"] - (idle or 0)
        require(available >= 0 and isclose(energy, available * window["share"], abs_tol=1e-9),
                "Allocation does not reconcile to the meter")
    segments = row["locations"]
    amounts = [s["energy_wh"] for s in segments if s["energy_wh"] is not None]
    require(len({(s["region"], s["grid_zone"]) for s in segments}) == len(segments), "Duplicate location segment")
    known = fsum(amounts)
    if energy is None:
        require(not amounts, "Regional energy without a request total")
    else:
        require(known <= energy or isclose(known, energy, abs_tol=1e-9), "Regional energy exceeds request energy")
    if row["locations_complete"]:
        require(segments and all(s["grid_zone"] for s in segments), "Missing actual grid zone")
        if energy is not None:
            require(len(amounts) == len(segments) and isclose(known, energy, abs_tol=1e-9),
                    "Regional split does not sum to request energy")


def load(path, kind):
    digest, rows = sha256(), []
    with path.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
                validate(row, kind)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{kind} line {i}: {exc}") from None
            rows.append(row)
    return rows, digest.hexdigest()


def match(attempts, receipts):
    """Use the latest contiguous correction. Never collapse retries sharing a task."""
    current = {}
    for receipt in sorted(receipts, key=lambda r: r["revision"]):
        key = receipt["attempt_id"]
        require(key in attempts, "Receipt has no matching attempt")
        prev = current.get(key)
        require(receipt["revision"] == (prev["revision"] + 1 if prev else 1), "Missing or duplicate revision")
        call = attempts[key]
        for field in IDENTITY:
            require(call[field] == receipt[field], f"Conflicting {field}")
        current[key] = receipt
    for key, row in current.items():
        require(datetime.fromisoformat(attempts[key]["started_utc"]) <= datetime.fromisoformat(row["ended_utc"]),
                "Receipt ended before the buyer attempt")
        for name in ("endpoint", "served_model", "model_version", "mode", "outcome", *COUNTS):
            left, right = attempts[key][name], row[name]
            if name in ("mode", "outcome") and "unknown" in (left, right):
                continue
            require(left is None or right is None or left == right, f"Conflicting {name}")
    return current


def pools(receipts):
    """A partial account can have other customers in the same window. Never rescale shares."""
    windows = defaultdict(list)
    exclusive = set()
    for r in receipts:
        if r["basis"] == "measured":
            key = r["supplier"], r["evidence_ref"]
            require(key not in exclusive, "Repeated exclusive meter reading")
            exclusive.add(key)
        elif r["basis"] == "allocated":
            windows[r["supplier"], r["window"]["id"]].append(r)
    result = []
    for key, group in windows.items():
        first = group[0]
        w = first["window"]
        require(key not in exclusive, "Meter reading already counted as exclusive")
        for row in group:
            require(all(row[k] == first[k] for k in ("scope", "idle_rule", "method_version", "evidence_ref"))
                    and all(row["window"][k] == w[k] for k in ("total_wh", "idle_wh", "driver")),
                    "Conflicting shared meter window")
        shares = fsum(r["window"]["share"] for r in group)
        require(shares <= 1 + 1e-12, "Window shares exceed one")
        assigned = fsum(r["energy_wh"] for r in group)
        idle = w["idle_wh"] or 0
        residual = w["total_wh"] - idle - assigned
        require(residual >= -1e-9, "Window allocations exceed available Wh")
        result.append(dict(supplier=key[0], window_id=key[1], scope=first["scope"], attempts=len(group), total_wh=w["total_wh"],
                           assigned_wh=assigned, idle_wh=idle, unassigned_wh=max(0, residual),
                           share=shares, method_version=first["method_version"]))
    return result


def review(activity, receipts):
    require(activity, "No activity records")
    attempts = {row["attempt_id"]: row for row in activity}
    require(len(attempts) == len(activity), "Duplicate attempt ID")
    current = match(attempts, receipts)
    services, electricity = defaultdict(list), defaultdict(list)
    for entry in activity:
        services[(entry["started_utc"][:7], *(entry[k] for k in IDENTITY))].append(entry)
    for r in current.values():
        if r["energy_wh"] is not None:
            electricity[(r["scope"], r["basis"], r["idle_rule"])].append(r["energy_wh"])
    rows = []
    for (month, supplier, account, service), group in sorted(services.items()):
        def count(name):
            values = [entry[name] for entry in group]
            return None if None in values else sum(values)
        rows.append(dict(period=month, supplier=supplier, account=account, service=service,
                         attempts=len(group), receipts=sum(r["attempt_id"] in current for r in group),
                         missing_cache=sum(any(r[k] is None for k in COUNTS[2:]) for r in group),
                         **{k: count(k) for k in COUNTS}))
    return dict(schema="gramly.receipt-summary.v1", attempts=len(attempts),
                tasks=len({a["task_id"] for a in activity}), non_success=sum(a["outcome"] != "success" for a in activity),
                receipts=len(current), corrections=len(receipts) - len(current),
                missing_energy=len(activity) - sum(r["energy_wh"] is not None for r in current.values()),
                incomplete_placement=len(activity) - sum(r["locations_complete"] for r in current.values()),
                services=rows, windows=pools(current.values()), invoice_coverage="unknown",
                electricity=[dict(scope=scope, basis=basis, idle_rule=idle, attempts=len(values), energy_wh=fsum(values))
                             for (scope, basis, idle), values in sorted(electricity.items())])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity", type=Path, required=True)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args(argv)
    try:
        activity, ahash = load(args.activity, "activity")
        receipts, rhash = load(args.receipts, "receipt") if args.receipts else ([], None)
        result = review(activity, receipts)
        result["sha256"] = dict(activity=ahash, receipts=rhash)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        print(f"Could not reconcile: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
