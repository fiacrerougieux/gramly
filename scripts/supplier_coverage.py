"""Validate the public statement catalogue before embedding it in the worksheet."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

CATALOGUE = Path(__file__).resolve().parents[1] / "data/supplier_coverage.json"
FIELDS = {
    "inference_included": "Inference coverage",
    "resolution": "Level of detail",
    "third_party_models": "Third-party models",
    "allocation_driver": "Allocation method",
    "idle": "Idle capacity",
    "reserved": "Reserved capacity",
    "failover": "Failover",
    "location_basis": "Location-based accounting",
    "market_basis": "Market-based accounting",
    "scopes": "Emissions scopes",
    "publication_lag": "Publication lag",
    "assurance": "Assurance",
    "reseller_overlap": "Reseller overlap",
}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _keys(item, expected, where):
    if not isinstance(item, dict) or set(item) != set(expected):
        raise ValueError(f"{where} needs exactly {', '.join(expected)}")


def _text(value, where):
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or "\u2014" in value:
        raise ValueError(f"{where} needs plain text on one line")


def _date(value, where):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError(f"{where} needs an ISO calendar date")
    return date.fromisoformat(value)


def _names(item, seen):
    if not isinstance(item["aliases"], list):
        raise ValueError("Aliases must be a list")
    for name in [item["name"], *item["aliases"]]:
        _text(name, "Name or alias")
        # Match the worksheet's NFKC, lowercase and whitespace normalisation.
        key = " ".join(unicodedata.normalize("NFKC", name).lower().split())
        if not key or key in seen:
            raise ValueError(f"Ambiguous name or alias {name!r}")
        seen.add(key)
    questions = item["questions"]
    if not isinstance(questions, list):
        raise ValueError("Questions must be a list")
    for question in questions:
        _text(question, "Supplier question")


def _sources(sources):
    if not isinstance(sources, dict):
        raise ValueError("Sources must be keyed by evidence ID")
    dates = {}
    for key, source in sources.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", key):
            raise ValueError(f"Invalid evidence ID {key!r}")
        _keys(source, ("url", "locator", "accessed"), key)
        _text(source["locator"], key)
        url = source["url"]
        _text(url, key)
        parts = urlsplit(url)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or "\\" in url or re.search(r"\s", url)):
            raise ValueError(f"Invalid public HTTPS source for {key}")
        dates[key] = _date(source["accessed"], key)
    return dates


def _field(field, name, dates, checked):
    status = field.get("status") if isinstance(field, dict) else None
    if status in ("not_found", "could_not_open"):
        # Never allow an unsupported answer to be displayed for a missing source.
        _keys(field, ("status",), name)
        return []
    if status not in ("documented", "contradictory"):
        raise ValueError(f"Unknown evidence status for {name}")
    _keys(field, ("status", "text", "evidence"), name)
    _text(field["text"], name)
    refs = field["evidence"]
    if (not isinstance(refs, list) or not refs or not all(isinstance(ref, str) for ref in refs)
            or len(set(refs)) != len(refs) or (status == "contradictory" and len(refs) < 2)):
        raise ValueError(f"Give distinct evidence IDs for {name} and cite both sides of a conflict")
    for ref in refs:
        if ref not in dates or dates[ref] > checked:
            raise ValueError(f"Missing or later evidence {ref!r} for {name}")
    return refs


def load(path: Path = CATALOGUE) -> dict:
    """Read curated records only. Public notes never come from a buyer's files."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    _keys(data, ("schema", "sources", "suppliers"), "Catalogue")
    if data["schema"] != "gramly.supplier-coverage.v1" or not isinstance(data["suppliers"], list):
        raise ValueError("Unknown supplier coverage format")
    dates = _sources(data["sources"])
    names, used = set(), set()
    for supplier in data["suppliers"]:
        _keys(supplier, ("name", "aliases", "checked", "questions", "services"), "Supplier")
        _names(supplier, names)
        checked = _date(supplier["checked"], supplier["name"])
        services = supplier["services"]
        if not supplier["questions"] or not isinstance(services, list) or not services:
            raise ValueError("Each supplier needs a question and at least one named service")
        service_names = set()
        for service in services:
            _keys(service, ("name", "aliases", "questions", "fields"), "Service")
            _names(service, service_names)
            _keys(service["fields"], FIELDS, service["name"])
            for name, field in service["fields"].items():
                used.update(_field(field, name, dates, checked))
    if unused := dates.keys() - used:
        raise ValueError(f"Unused evidence IDs {sorted(unused)}")
    return data
