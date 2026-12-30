#!/usr/bin/env python3
"""How each inference host runs: business type, building, cooling, metering and contracts.

The labels live in data/host_facts.json and are edited by hand. This module checks them against
the disclosure grades and renders them for the rankings page. They never change a score.

    python3 scripts/host_facts.py          # write data/host_facts.csv
    python3 scripts/host_facts.py --check  # exit non-zero if the labels are invalid or the CSV is stale
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
FACTS = ROOT / "data" / "host_facts.json"
OUT_CSV = ROOT / "data" / "host_facts.csv"

TYPES = {
    "hyperscaler": "Hyperscaler",
    "neocloud": "Neocloud",
    "chip_maker": "Chip maker",
    "platform": "Cloud or data platform",
    "api_platform": "API platform",
    "marketplace": "Marketplace",
}
MISSING = "not_found"
# Fact -> column heading, full name with any abbreviation spelled out, and the allowed labels.
LABELS: dict[str, tuple[str, str, dict[str, str]]] = {
    "building": ("Building", "Who runs the building", {
        "owns_some": "Owns some, rents some", "leases": "Rents space for its servers",
        "rents": "Rents servers from others", "independent": "Independent operators"}),
    "cooling": ("Cooling", "Cooling", {"liquid": "Liquid, at least in part", "air": "Air"}),
    "chips": ("Chips", "Chips", {"own": "Its own, at least in part", "bought": "Bought in"}),
    "meter": ("Energy read at", "Where request energy is read", {
        "gpu": "GPU only", "facility": "Whole data centre", "modelled": "Modelled, not read"}),
    "pue": ("PUE", "Power usage effectiveness (PUE)", {
        "site": "By site or region", "area": "By continent", "design": "Design figure only"}),
    "water": ("WUE", "Water usage effectiveness (WUE), litres per kWh", {
        "site": "By site or region", "area": "By continent", "design": "Design figure only"}),
    "power": ("Clean power", "Clean power matching", {
        "hourly": "Share by the hour", "annual": "Matched over a year", "claim": "Claim, no full match shown"}),
}


def load() -> dict[str, Any]:
    return json.loads(FACTS.read_text(encoding="utf-8"))


def _web(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def resolve(doc: dict[str, Any], companies: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Check every label and fill in sources shared with a disclosure grade. Raises ValueError."""
    hosts = {c["name"]: c for c in companies if c["role"] == "host"}
    if set(doc["hosts"]) != set(hosts):
        raise ValueError(f"host_facts.json and the ranked hosts differ: {sorted(set(doc['hosts']) ^ set(hosts))}")
    out: dict[str, dict[str, Any]] = {}
    for name, entry in doc["hosts"].items():
        if entry["type"] not in TYPES:
            raise ValueError(f"{name}: unknown type {entry['type']!r}")
        if set(entry["facts"]) != set(LABELS):
            raise ValueError(f"{name}: facts must be exactly {sorted(LABELS)}")
        facts = {}
        for key, raw in entry["facts"].items():
            fact, where = dict(raw), f"{name}, {key}"
            if fact["value"] == MISSING:
                if {"src", "quote", "grade"} & set(fact):
                    raise ValueError(f"{where}: {MISSING} cannot cite a source")
            elif fact["value"] not in LABELS[key][2]:
                raise ValueError(f"{where}: unknown label {fact['value']!r}")
            elif criterion := fact.get("grade"):
                grade = hosts[name]["grades"][criterion]
                if not grade["g"] or not grade.get("src"):
                    raise ValueError(f"{where}: the {criterion} grade has no source to share")
                fact.update(src=grade["src"], quote=grade["quote"])
            elif not _web(fact.get("src", "")) or not fact.get("quote"):
                raise ValueError(f"{where}: needs a web source and a quote")
            facts[key] = fact
        # A host with a request energy grade has a figure, so its boundary has to be stated.
        graded = bool(hosts[name]["grades"]["per_request_energy"]["g"])
        if graded != (facts["meter"]["value"] != MISSING):
            raise ValueError(f"{name}, meter: disagrees with the request energy grade")
        out[name] = {"checked": entry.get("checked", doc["_meta"]["checked"]),
                     "type": entry["type"], "type_note": entry["type_note"], "facts": facts}
    return out


def label(key: str, fact: dict[str, Any]) -> str:
    return "Not found" if fact["value"] == MISSING else LABELS[key][2][fact["value"]]


def company_html(entry: dict[str, Any], checked: str, checked_text: str) -> str:
    """The panel inside one host's row."""
    items = [f'<dt>Type</dt><dd><b>{TYPES[entry["type"]]}</b><p>{escape(entry["type_note"])} Our judgement.</p></dd>']
    for key, (_, name, _) in LABELS.items():
        fact = entry["facts"][key]
        text = f'<b{" class=missing" if fact["value"] == MISSING else ""}>{label(key, fact)}</b>'
        if note := fact.get("note"):
            text += f"<p>{escape(note)}</p>"
        if url := fact.get("src"):
            domain = escape((urlsplit(url).hostname or "").removeprefix("www."))
            text += f'<p class="citation"><a href="{escape(url)}">{domain}</a> “{escape(fact["quote"])}”'
            # Certificates and contracts are counted over a year unless a host shows hourly data.
            text += " This is an annual match at best, not hour by hour.</p>" if key == "power" and fact["value"] != "hourly" else "</p>"
        items.append(f"<dt>{escape(name)}</dt><dd>{text}</dd>")
    return ('<details class="facts"><summary>How it runs</summary>'
            f'<p>These labels don’t change the score. Checked <time datetime="{checked}">{checked_text}</time>.</p>'
            f'<dl>{"".join(items)}</dl></details>')


def filter_html(entries: dict[str, dict[str, Any]]) -> str:
    counts = Counter(e["type"] for e in entries.values())
    options = "".join(f'<option value="{key}">{name} ({counts[key]})</option>'
                      for key, name in TYPES.items() if counts[key])
    return ('<label hidden id="kind">Host type <select id="type"><option value="">All</option>'
            f"{options}</select></label>")


def table_html(entries: dict[str, dict[str, Any]], ids: dict[str, str]) -> str:
    """Every host side by side, grouped by type so that readers compare like with like."""
    heads = "".join(f'<th scope="col">{escape(short)}</th>' for short, _, _ in LABELS.values())
    body = []
    for kind, title in TYPES.items():
        names = [n for n, e in entries.items() if e["type"] == kind]
        if not names:
            continue
        body.append(f'<tbody><tr class="kind"><th scope="rowgroup" colspan="{len(LABELS) + 1}">{title}</th></tr>')
        for name in names:
            cells = "".join(
                f'<td{" class=missing" if f["value"] == MISSING else ""}>{label(key, f)}</td>'
                for key, f in ((k, entries[name]["facts"][k]) for k in LABELS))
            body.append(f'<tr><th scope="row"><a href="#{ids[name]}">{escape(name)}</a></th>{cells}</tr>')
        body.append("</tbody>")
    return f'<table><thead><tr><th scope="col">Host</th>{heads}</tr></thead>\n' + "\n".join(body) + "</table>"


def render_csv(entries: dict[str, dict[str, Any]], checked: str) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["host", "type", "fact", "value", "source", "note", "checked"])
    for name, entry in entries.items():
        for key, fact in entry["facts"].items():
            w.writerow([name, entry["type"], key, fact["value"], fact.get("src", ""), fact.get("note", ""),
                        entry.get("checked", checked)])
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the host labels and write them as a CSV.")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    companies = json.loads((ROOT / "data" / "disclosure_index.json").read_text(encoding="utf-8"))["companies"]
    doc = load()
    try:
        text = render_csv(resolve(doc, companies), doc["_meta"]["checked"])
    except ValueError as exc:
        print(f"Host facts are invalid: {exc}", file=sys.stderr)
        return 1
    if args.check:
        if not OUT_CSV.exists() or OUT_CSV.read_text(encoding="utf-8") != text:
            print("data/host_facts.csv is stale. Run: python3 scripts/host_facts.py", file=sys.stderr)
            return 1
        print(f"Host facts verified OK ({len(doc['hosts'])} hosts).")
        return 0
    OUT_CSV.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT_CSV.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
