#!/usr/bin/env python3
"""Build the illustrated notes, docs/losses.html, docs/waiting.html, docs/inside.html, docs/bits.html,
docs/speed.html and docs/questions.html, and the bibliography.

The words live in scripts/losses.html.in, scripts/waiting.html.in, scripts/inside.html.in, scripts/bits.html.in, scripts/speed.html.in,
scripts/questions.html.in, scripts/bibliography.html.in and data/bibliography.json. Every number comes from the disclosure index, the host labels,
the data centre power model, the estimator, a metered server or a cited paper. No figure relies on colour
alone: losses are striped and every bar has its value next to it.

    python3 scripts/build_notes.py          # write the pages
    python3 scripts/build_notes.py --check  # exit non-zero if a page is stale
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import bibliography, bits, host_facts, inside_model, site_assets, site_nav, speed, waiting  # noqa: E402
from scripts.build_disclosure_index import _display_date  # noqa: E402

CRITERIA = {
    "per_request_energy": ("Energy per request", "Energy", "Return the energy with each reply", "Measured, not modelled"),
    "location": ("Where the request ran", "Place", "Say where each request ran", "In the reply or the log"),
    "hardware": ("Which chip ran it", "Chip", "Name the chip behind each endpoint", "Not only the fleet"),
    "pue": ("Data centre efficiency (PUE)", "PUE", "Publish audited PUE by site", "Measured, not a design target"),
    "accounting": ("Carbon accounting", "Carbon", "Publish hourly carbon-free share", "Not only an annual claim"),
    "water_embodied": ("Water and equipment", "Water", "Publish audited water per request", "With the emissions from making the equipment"),
}
# Google's split of a median Gemini Apps text prompt, arXiv:2508.15734.
PROMPT = ((58, "use", "TPU doing the work", "Count only this and you miss about two fifths of the energy."),
          (25, "s2", "Processors and memory", "They feed the TPU, so no request runs without them."),
          (10, "help", "Idle machines kept ready", "Spare capacity for busy periods and failures."),
          (8, "lost", "Cooling and power", "What the building uses to run the machines."))
HAND_OFFS = {"owns_some": ("Its own building", "Host"), "leases": ("Landlord", "Host"),
             "rents": ("Landlord", "Cloud", "Host"), "independent": ("Unknown", "Operator", "Host"),
             host_facts.MISSING: ("Unknown", "Host")}


def _pct(value: float) -> str:
    return f"{value * 100:.4g}%"


def flatten(node: dict[str, Any]) -> dict[str, int]:
    """Wh of every 1,000 Wh at the meter, for each part of one data centre."""
    out = {node["id"]: round(node["share_of_facility_active"] * 1000)}
    for child in node.get("children", []):
        out |= flatten(child)
    return out


def loss_diagram(name: str, steps: list[tuple], total: float, show: Any) -> str:
    """A PVsyst-style loss diagram: the left edge is straight and each loss curls off to the right.

    Steps are ("total", name, note) or ("lost" | "help", name, amount). It is drawn twice, because
    labels need taller rows on a phone. CSS shows one drawing and moves the labels to match it.
    The name keeps pattern ids unique on a page.
    """
    tops: list[list[float]] = []
    drawings, heights = [], []
    for size, width, row, gap in (("wide", 330, 58, 16), ("narrow", 104, 88, 42)):
        scale, y, left, shapes = width / total, 2.0, total, []
        edge, places = [(float(width), y)], []
        for kind, _, amount in steps:
            right = left * scale
            if kind == "total":
                fits = right > 80
                shapes.append(f'<rect class="total" x="0" y="{y:.1f}" width="{right:.1f}" height="44"/>'
                              f'<text class="value{"" if fits else " out"}" x="{12 if fits else right + 8:.1f}" y="{y + 28:.1f}">{show(left)}</text>')
                places.append(y)
                edge += [(right, y), (right, y + 44)]
                y += 44 + gap
                continue
            r, thick = 9, amount * scale
            inner, tip, low = right - thick, right + r + 8, y + r + thick
            fill = f'fill="url(#{name}-{size})"' if kind == "lost" else 'class="help"'
            shapes.append(
                f'<path {fill} d="M{inner:.1f} {y:.1f} A{r + thick:.1f} {r + thick:.1f} 0 0 0 {right + r:.1f} {low:.1f} '
                f'H{tip:.1f} V{low + 5:.1f} L{tip + 9 + thick * .25:.1f} {y + r + thick / 2:.1f} L{tip:.1f} {y + r - 5:.1f} '
                f'V{y + r:.1f} H{right + r:.1f} A{r} {r} 0 0 1 {right:.1f} {y:.1f} Z"/>')
            places.append(max(y, y + r + thick / 2 - 12))
            edge += [(right, y), (inner, y)]
            left -= amount
            y += max(row, r + thick + 26)
        bottom = y - gap
        tops.append(places)
        heights.append(bottom + (6 if size == "wide" else 34))
        outline = " L".join(f"{a:.1f} {b:.1f}" for a, b in edge)
        drawings.append(
            f'<svg class="{size}" aria-hidden="true" width="{width + 40}" height="{bottom + 4:.0f}">'
            f'<defs><pattern id="{name}-{size}" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect class="pale" width="9" height="9"/><rect class="dark" width="5" height="9"/></pattern></defs>'
            f'<path class="body" d="M0 2 L{outline} L0 {bottom:.1f} Z"/>{"".join(shapes)}</svg>')
    left, labels = total, []
    for (kind, title, amount), wide, narrow in zip(steps, *tops, strict=True):
        if kind == "total":
            text = f'<b>{escape(title)}</b><span class="sub">{escape(amount)}</span>'
        else:
            text = f'<b>−{amount / left * 100:.1f}%</b> {escape(title)}<span class="sub">{show(amount)}</span>'
            left -= amount
        labels.append(f'<li style="--y:{wide:.0f}px;--yn:{narrow:.0f}px">{text}</li>')
    return (f'<div class="loss" style="--h:{heights[0]:.0f}px;--hn:{heights[1]:.0f}px">{"".join(drawings)}'
            f'<ol>{"".join(labels)}</ol></div>')


def chip_figure(air: dict[str, int], pue: float) -> str:
    steps = [("total", "At the utility meter", "Everything the site uses"),
             ("lost", "Chillers and air handlers", air["cooling_plant"]),
             ("lost", "Transformers, UPS and power units", air["electrical_losses"]),
             ("lost", "Lighting and controls", air["building_misc"]),
             ("total", "Into the IT equipment", f"What a PUE of {pue} leaves"),
             ("help", "Network and storage", air["cluster_fabric"]),
             ("help", "Processors, memory and network cards", air["host_subsystems"]),
             ("help", "Switches between the GPUs", air["nvswitch_fabric"]),
             ("lost", "Server power supplies", air["rack_psu_conversion"]),
             ("lost", "Server fans", air["chassis_fans"]),
             ("total", "Into the GPUs", "What the GPU’s own counter reads"),
             ("lost", "Voltage regulators on the board", air["gpu_vrm_pdn"]),
             ("total", "At the chip", "Compute, memory and leakage")]
    if 1000 - sum(s[2] for s in steps if s[0] != "total") != air["active_silicon"]:
        raise ValueError("the air-cooled losses do not add up to the energy at the chip")
    return loss_diagram("energy", steps, 1000, lambda v: f"{v:,.0f} Wh")


def halls_figure(air: dict[str, int], liquid: dict[str, int]) -> str:
    rows = (("use", "The chip", "active_silicon"), ("help", "Processors, memory, network cards", "host_subsystems"),
            ("help", "Network and storage", "cluster_fabric"), ("help", "Switches between the GPUs", "nvswitch_fabric"),
            ("lost", "Cooling plant", "cooling_plant"), ("lost", "Voltage regulators", "gpu_vrm_pdn"),
            ("lost", "Server power supplies", "rack_psu_conversion"), ("lost", "Transformers and UPS", "electrical_losses"),
            ("lost", "Server fans", "chassis_fans"), ("lost", "Lighting and controls", "building_misc"))
    top = max(air["active_silicon"], liquid["active_silicon"])
    out = ['<div class="hall head"><span>Air-cooled H100</span><span>Liquid-cooled GB200</span></div>']
    for kind, name, key in rows:
        a, b = air[key], liquid[key]
        out.append(f'<div class="hall"><b class="name">{name}</b>'
                   f'<p class="bar left"><i class="{kind}" style="--v:{a / top:.4f}"></i><span><span class="sr">Air-cooled: </span>{a}</span></p>'
                   f'<p class="bar"><i class="{kind}" style="--v:{b / top:.4f}"></i><span><span class="sr">Liquid-cooled: </span>{b}</span></p></div>')
    return "".join(out)


def _names(names: list[str]) -> str:
    return ", ".join(escape(n.split(" (")[0]) for n in names) or "No host"


def meter_figure(air: dict[str, int], facts: dict[str, dict[str, Any]]) -> str:
    by = {k: [n for n, e in facts.items() if e["facts"]["meter"]["value"] == k]
          for k in ("facility", "gpu", "modelled", host_facts.MISSING)}
    rows = (("Utility meter", "Everything, cooling included", 1000, by["facility"]),
            ("Into the IT equipment", "Cooling and power losses drop out", air["it_equipment"], []),
            ("Rack", "Shared network and storage drop out", air["compute_rack"], []),
            ("GPU counter", "Processors, fans and power supplies drop out", air["accelerator_modules"], by["gpu"]))
    items = []
    for name, note, value, hosts in rows:
        # The label's own note says when a figure is a single benchmark.
        notes = " ".join((f'{escape(h.split(" (")[0])}: ' if len(hosts) > 1 else "") + f'{escape(facts[h]["facts"]["meter"]["note"])}'
                         for h in hosts if facts[h]["facts"]["meter"].get("note"))
        items.append(f'<li class="meter"><div class="track"><i style="--w:{value / 10:g}%"></i><b>{value:,} Wh</b></div>'
                     f'<div><b>{name}</b><span class="sub">{note}</span></div>'
                     f'<div class="hosts">{"<b>" + _names(hosts) + "</b>" if hosts else "No host publishes a figure from here"}'
                     f'{f"<span class=sub>{notes}</span>" if notes else ""}</div></li>')
    return (f'<ul class="rows">{"".join(items)}</ul><div class="pair">'
            f'<p><b>{len(by["modelled"])} hosts model it</b>{_names(by["modelled"])}. No meter reading stands behind the figure.</p>'
            f'<p><b>{len(by[host_facts.MISSING])} hosts publish no figure</b>Not per request, per token or per million tokens.</p></div>')


def prompt_figure() -> str:
    total, seen, squares, rows = sum(p[0] for p in PROMPT), 0, [], []
    for share, kind, name, note in PROMPT:
        seen += share
        squares.append(f'<i class="{kind}" style="--s:{_pct(math.sqrt(seen / total))}"></i>')
        rows.append(f'<li><i class="{kind}"></i><div><b>{share}%</b> {name}<span class="sub">{note}</span></div></li>')
    return f'<div class="nest"><div class="square" aria-hidden="true">{"".join(reversed(squares))}</div><ul>{"".join(rows)}</ul></div>'


def evidence_figure(hosts: list[dict[str, Any]], weights: dict[str, int]) -> str:
    gaps = {k: sum(3 - h["grades"][k]["g"] for h in hosts) * weights[k] / len(hosts) for k in CRITERIA}
    top = 3 * sum(weights[k] for k in CRITERIA)
    average = sum(h["points"] for h in hosts) / len(hosts)
    if abs(top - sum(gaps.values()) - average) > 1e-6:
        raise ValueError("the disclosure gaps do not add up to the average score")
    steps: list[tuple] = [("total", "Everything we look for", "Full marks on all six")]
    steps += [("lost", CRITERIA[k][0], gaps[k]) for k in sorted(gaps, key=lambda k: -gaps[k])]
    steps.append(("total", "What the average host publishes", f"{average / top:.0%} of the points"))
    return loss_diagram("evidence", steps, top, lambda v: f"{v:.1f} points".replace(".0 ", " "))


def ask_rows(hosts: list[dict[str, Any]], facts: dict[str, dict[str, Any]]) -> list[tuple[str, str, str, int]]:
    def graded(key: str, least: int) -> int:
        return sum(h["grades"][key]["g"] >= least for h in hosts)
    water = sum(e["facts"]["water"]["value"] in ("site", "area") for e in facts.values())
    return [("A buyer", "What would one request use?", "Any figure per request or per token", graded("per_request_energy", 1)),
            ("Someone who reports emissions", "Can I put this in our inventory?", "Emissions with and without green contracts", graded("accounting", 2)),
            ("A developer", "Can I choose where it runs?", "A region to pick, or the place in each reply", graded("location", 2)),
            ("A regulator", "How efficient is this site?", "PUE for each site or region", graded("pue", 2)),
            ("A neighbour", "How much water does the cooling use?", "Measured litres per kWh, for at least some sites", water)]


def ask_figure(rows: list[tuple[str, str, str, int]], total: int) -> str:
    return '<ul class="rows">' + "".join(
        f'<li class="ask"><div><span class="who">{who}</span><q>{question}</q><span class="sub">{need}</span></div>'
        f'<div class="dots" aria-hidden="true">{"<i class=on></i>" * n}{"<i></i>" * (total - n)}</div>'
        f'<div class="count"><b>{n}</b>of {total} hosts</div></li>' for who, question, need, n in rows) + "</ul>"


def kind_figure(hosts: list[dict[str, Any]], facts: dict[str, dict[str, Any]], top: int) -> str:
    out = []
    for kind, title in host_facts.TYPES.items():
        group = sorted((h for h in hosts if facts[h["name"]]["type"] == kind), key=lambda h: (-h["points"], h["name"]))
        if group:
            bars = "".join(f'<div><span>{escape(h["name"].split(" (")[0])}</span><span class="track"><i style="--w:{_pct(h["points"] / top)}"></i></span>'
                           f'<b>{h["points"]}</b></div>' for h in group)
            out.append(f'<li class="kind"><div><b>{title}</b><span class="sub">{len(group)} host{"s" * (len(group) > 1)}</span></div><div>{bars}</div></li>')
    return f'<ul class="rows">{"".join(out)}</ul>'


def hand_figure(facts: dict[str, dict[str, Any]]) -> str:
    out = []
    for value, chain in HAND_OFFS.items():
        names = [n for n, e in facts.items() if e["facts"]["building"]["value"] == value]
        if names:
            title = "We could not tell" if value == host_facts.MISSING else host_facts.LABELS["building"][2][value]
            steps = "".join(f'<span class="{"unknown" if s == "Unknown" else ""}">{s}</span>' for s in chain)
            out.append(f'<li class="hand"><div class="big">{len(names)}</div><div><b>{title}</b><span class="sub">{_names(names)}</span></div>'
                       f'<div class="chain">{steps}<span class="you">You</span></div></li>'.replace(' class=""', ""))
    return f'<ul class="rows">{"".join(out)}</ul>'


def common_start(hosts: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    """The grades that most hosts share, and how many hosts have exactly those."""
    grades, count = Counter(tuple(h["grades"][k]["g"] for k in CRITERIA) for h in hosts
                            if h["points"]).most_common(1)[0]
    return dict(zip(CRITERIA, grades, strict=True)), count


def next_figure(start: dict[str, int], weights: dict[str, int], top: int) -> str:
    seen = sum(g * weights[k] for k, g in start.items())
    out = [f'<li class="next"><div><b>Today</b><span class="sub">Names its chips and lists where it operates</span></div>'
           f'<div class="track"><i style="--w:{_pct(seen / top)};background:var(--g1)"></i><b style="color:var(--ink)">{seen}</b></div></li>']
    for key in sorted(start, key=lambda k: -(3 - start[k]) * weights[k]):
        if gain := (3 - start[key]) * weights[key]:
            _, _, action, note = CRITERIA[key]
            out.append(f'<li class="next"><div><b>{action}</b><span class="sub">{note}</span></div><div class="track" style="--at:{_pct(seen / top)}">'
                       f'<i class="before"></i><i style="--w:{_pct(gain / top)}"></i><b style="left:calc(var(--at) + 4px)">+{gain}</b></div></li>')
            seen += gain
    return f'<ul class="rows">{"".join(out)}</ul>'


def wall_figure(hosts: list[dict[str, Any]]) -> str:
    words = ("Nothing found", "Something broad", "More specific", "Full marks")
    counts = {k: sum(h["grades"][k]["g"] > 0 for h in hosts) for k in CRITERIA}
    keys = sorted(CRITERIA, key=lambda k: -counts[k])
    head = "".join(f'<th scope="col" title="{escape(CRITERIA[k][0])}">{CRITERIA[k][1]}</th>' for k in keys)
    body = []
    for h in hosts:
        anchor = "company-" + re.sub("[^a-z0-9]+", "-", h["name"].lower()).strip("-")
        cells = "".join(f'<td class="s{(g := h["grades"][k]["g"])}" title="{escape(h["name"])}, {escape(CRITERIA[k][0])}: {words[g].lower()}">'
                        f'<span class="sr">{words[g]}</span></td>' for k in keys)
        body.append(f'<tr><th scope="row"><a href="./index.html#{anchor}">{escape(h["name"].split(" (")[0])}</a></th>{cells}</tr>')
    foot = "".join(f"<td>{counts[k]}</td>" for k in keys)
    return (f'<table class="wall"><thead><tr><th scope="col">Host</th>{head}</tr></thead><tbody>{"".join(body)}</tbody>'
            f'<tfoot><tr><th scope="row">Hosts with something</th>{foot}</tr></tfoot></table>')


def fill(template: str, values: dict[str, Any]) -> str:
    """Replace every @TOKEN@ and refuse to leave one behind."""
    page = re.sub(r"@([A-Z][A-Z0-9_]*)@", lambda m: str(values[m[1]]), template)
    if left := re.search(r"@[A-Z][A-Z0-9_]*@", page):
        raise ValueError(f"unfilled token {left[0]}")
    return page


def render() -> dict[Path, str]:
    seen = [g for runs in inside_model.other_gaps().values() for g in runs]
    index = json.loads((ROOT / "data/disclosure_index.json").read_text(encoding="utf-8"))
    power = json.loads((ROOT / "data/dc_power_hierarchy.json").read_text(encoding="utf-8"))
    doc = host_facts.load()
    facts = host_facts.resolve(doc, index["companies"])
    weights = index["_meta"]["weights"]
    hosts = sorted((c for c in index["companies"] if c["role"] == "host"), key=lambda h: (-h["points"], h["name"]))
    top = 3 * sum(weights[k] for k in CRITERIA)
    halls = {a["id"]: a for a in power["archetypes"]}
    air, liquid = (flatten(halls[k]["tree"]) for k in ("dgx_h100_air", "gb200_nvl72_liquid"))
    average = sum(h["points"] for h in hosts) / len(hosts)
    asks = ask_rows(hosts, facts)
    start, start_count = common_start(hosts)
    best_kind = host_facts.TYPES[facts[hosts[0]["name"]]["type"]]
    as_of = index["_meta"]["as_of"]
    checked = max(entry.get("checked", doc["_meta"]["checked"]) for entry in doc["hosts"].values())
    values = {
        "AS_OF": as_of, "AS_OF_TEXT": _display_date(as_of), "CHECKED": checked, "CHECKED_TEXT": _display_date(checked),
        "HOSTS": len(hosts), "MAX": top, "AVERAGE": f"{average:.1f}", "AVERAGE_SHARE": f"{average / top:.0%}",
        "SILICON": air["active_silicon"], "AIR_PUE": halls["dgx_h100_air"]["pue"],
        "AIR_COOL": air["cooling_plant"], "LIQ_COOL": liquid["cooling_plant"],
        "AIR_FANS": air["chassis_fans"], "LIQ_FANS": liquid["chassis_fans"],
        "RATIO": f"{1000 / air['accelerator_modules']:.1f}", "BEST": max(a[3] for a in asks),
        "TOP_POINTS": hosts[0]["points"], "TOP_NAME": escape(hosts[0]["name"]),
        "TOP_KIND": ("an " if best_kind[0] in "AEIO" else "a ") + (best_kind if best_kind.startswith("API") else best_kind.lower()),
        "RENTS": sum(e["facts"]["building"]["value"] == "rents" for e in facts.values()),
        "START": sum(g * weights[k] for k, g in start.items()), "START_COUNT": start_count,
        "FIG_CHIP": chip_figure(air, halls["dgx_h100_air"]["pue"]), "FIG_HALLS": halls_figure(air, liquid),
        "FIG_METER": meter_figure(air, facts), "FIG_PROMPT": prompt_figure(),
        "FIG_EVIDENCE": evidence_figure(hosts, weights), "FIG_ASK": ask_figure(asks, len(hosts)),
        "FIG_KIND": kind_figure(hosts, facts, top), "FIG_HAND": hand_figure(facts),
        "FIG_NEXT": next_figure(start, weights, top), "FIG_WALL": wall_figure(hosts),
        "THEME": site_assets.versioned("theme.css"), "STYLE": site_assets.versioned("notes.css"),
        "INSIDE_OPTIONS": inside_model.options(), "INSIDE_TABLE": inside_model.table(), "INSIDE_COVERAGE": inside_model.coverage_figure(),
        "INSIDE_DATA": json.dumps(inside_model.data(), separators=(",", ":")), "INSIDE_SCRIPT": site_assets.versioned("inside.js"),
        "INSIDE_LAST_CONTEXT": len(inside_model.CONTEXTS) - 1, "INSIDE_LAST_USERS": len(inside_model.USERS) - 1,
        "INSIDE_CONTEXT": f'{inside_model.START["context"]:,}', "INSIDE_USERS": inside_model.START["users"],
        "INSIDE_KAPPA": inside_model.tc.KAPPA_MOE_GPU,
        "INSIDE_SEEN": "between {:.1f} and {:.1f} times, with {} of {} runs below {}".format(
            min(seen), max(seen), sum(g < inside_model.tc.KAPPA_MOE_GPU for g in seen), len(seen), inside_model.tc.KAPPA_MOE_GPU),
        **{f"INSIDE_GAP_{key}": f"{inside_model.gap(model)[0]:.1f} times what weights and maths explain ({min(runs):.1f} to {max(runs):.1f} across {len(runs)} runs)"
           for key, model in (("QWEN", "qwen/qwen3-30b-a3b"), ("OSS", "openai/gpt-oss-120b")) for runs in [inside_model.gaps(model)]},
    }
    pages = (("losses", "Where does the electricity go before it reaches the chip?",
              "A loss diagram for an AI data centre: what cooling, fans and power supplies take, and what each meter misses."),
             ("waiting", "What does an AI server use while it waits?",
              "A server with eight H100s drew about 2,500 W with no requests. Why GPUs stay awake, what it adds up to, and what fixes it."),
             ("inside", "What inside a model uses the electricity?",
              "Pick a model and see where the electricity for one token goes: weights, maths, the notes it reads back, and what we can’t explain."),
             ("bits", "Do fewer bits use less electricity?",
              "Hosts store models in 8 or 4 bits to save memory. GPU readings show when that saves electricity, and when it uses more."),
             ("speed", "What does a faster answer cost?",
              "A speed promise limits how many people share a server. GPU readings show what 50, 30, 20 or 10 tokens a second takes."),
             ("questions", "Who can get an answer about AI energy?",
              "Five people ask AI hosts about energy, place, carbon and water. How many hosts publish an answer?"),
             ("bibliography", "The papers behind Gramly",
              "The papers Gramly uses on AI energy and carbon, by question: what each one found, and what we do with it."))
    values |= waiting.values() | bits.values() | speed.values()
    values |= bibliography.values() | {"BIB_SCRIPT": site_assets.versioned("bibliography.js")}
    shell = (ROOT / "scripts/note.html.in").read_text(encoding="utf-8")
    out = {ROOT / "docs/bibliography.bib": bibliography.bibtex(bibliography.load()["papers"])}
    for name, title, description in pages:
        body = fill((ROOT / f"scripts/{name}.html.in").read_text(encoding="utf-8"), values)
        out[ROOT / f"docs/{name}.html"] = fill(shell, values | {
            "MENU": site_nav.menu(name), "TITLE": title, "DESCRIPTION": description, "FILE": f"{name}.html", "BODY": body.strip()})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the illustrated notes.")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    pages = render()
    stale = [p for p, text in pages.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if args.check:
        if stale:
            print("Stale: " + ", ".join(p.name for p in stale) + ". Run: python3 scripts/build_notes.py", file=sys.stderr)
            return 1
        print(f"Notes verified OK ({len(pages)} pages).")
        return 0
    for path in stale:
        path.write_text(pages[path], encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
