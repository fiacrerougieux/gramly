#!/usr/bin/env python3
"""How much do the disclosure rankings depend on our weights, our formula and each grade?

The rankings page already shows how far each rank moves when the weights change. This script asks
what happens if a grade is one step out, which criteria really separate companies, and whether
another formula gives another order.

    python3 scripts/validate_rankings.py --check
    python3 scripts/validate_rankings.py --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics as stats
import sys
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from disclosure import CRITERIA_WEIGHTS  # noqa: E402

REPORT = ROOT / "reports/Ranking check.md"
INDEX = ROOT / "data/disclosure_index.json"
ROLES = (("host", "Inference hosts"), ("maker", "Model makers"))
NAMES = {"location": "Location", "pue": "PUE", "hardware": "Hardware", "model_size": "Model size",
         "per_request_energy": "Energy per request", "accounting": "Carbon accounting",
         "water_embodied": "Water and equipment", "training": "Training"}


class Group(NamedTuple):
    names: list[str]
    keys: list[str]
    grades: list[list[int | float]]

    @property
    def weights(self) -> list[int]:
        return [CRITERIA_WEIGHTS[k] for k in self.keys]


class Slip(NamedTuple):
    """One grade read one step too high or too low."""

    name: str
    key: str
    before: int
    after: int
    leaders: tuple[str, ...]


def group(companies: list[dict[str, Any]], role: str) -> Group:
    rows = [c for c in companies if c["role"] == role]
    keys = [k for k in CRITERIA_WEIGHTS if rows[0]["grades"][k]["g"] != "na"]
    return Group([c["name"] for c in rows], keys, [[c["scored"][k] for k in keys] for c in rows])


def place(scores: list[int] | list[float]) -> list[int]:
    """Rank from the highest score. Ties share a rank."""
    ordered = sorted(scores, reverse=True)
    return [ordered.index(s) + 1 for s in scores]


def points(grades: list[list[int | float]], weights: list[int]) -> list[int]:
    # Averaged grades have two decimals. Whole hundredths keep equal scores equal.
    return [sum(round(g * 100) * w for g, w in zip(row, weights)) for row in grades]


def leaders(names: list[str], ranks: list[int]) -> tuple[str, ...]:
    return tuple(n for n, r in zip(names, ranks) if r == 1)


def slips(g: Group) -> list[Slip]:
    """Every way one grade in the group could be one step out, staying between 0 and 3."""
    base = place(points(g.grades, g.weights))
    out = []
    for i, name in enumerate(g.names):
        for j, key in enumerate(g.keys):
            for step in (-1, 1):
                grade = min(3, max(0, g.grades[i][j] + step))
                if grade == g.grades[i][j]:
                    continue
                trial = [list(row) for row in g.grades]
                trial[i][j] = grade
                ranks = place(points(trial, g.weights))
                out.append(Slip(name, key, base[i], ranks[i], leaders(g.names, ranks)))
    return out


def spread_shares(g: Group) -> dict[str, float]:
    """Split the variance of the scores between criteria. The shares add to 1."""
    total = [float(p) for p in points(g.grades, g.weights)]
    mean = stats.fmean(total)
    var = sum((t - mean) ** 2 for t in total)
    out = {}
    for j, key in enumerate(g.keys):
        part = [round(row[j] * 100) * g.weights[j] for row in g.grades]
        centre = stats.fmean(part)
        out[key] = sum((p - centre) * (t - mean) for p, t in zip(part, total)) / var
    return out


def without(g: Group, key: str) -> list[int]:
    return place(points(g.grades, [0 if k == key else w for k, w in zip(g.keys, g.weights)]))


def geometric(g: Group) -> list[int]:
    """Rank on a weighted geometric mean of grade + 1, which rewards even disclosure."""
    scores = []
    for row in g.grades:
        product = 1
        for grade, weight in zip(row, g.weights):
            product *= round((1 + grade) * 100) ** weight
        scores.append(product)
    return place(scores)


def biggest_move(a: list[int], b: list[int]) -> int:
    return max(abs(x - y) for x, y in zip(a, b))


def join(names: tuple[str, ...] | list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def page_note(companies: list[dict[str, Any]]) -> str:
    """The plain-text summary on the rankings page, rebuilt with the scores."""
    out = ["What if we misread a source? We moved every grade one step, one at a time."]
    for role, word in (("host", "hosts"), ("maker", "makers")):
        g = group(companies, role)
        first = leaders(g.names, place(points(g.grades, g.weights)))
        found = slips(g)
        changed = sum(s.leaders != first for s in found)
        out.append(f"Among {word}, {join(first)} always came first." if not changed else
                   f"Among {word}, {changed} of {len(found)} such changes alter who comes first.")
    g = group(companies, "host")
    worst = max(abs(s.after - s.before) for s in slips(g))
    out.append(f"Many hosts have almost the same score, so one grade can move a host by up to {worst} places.")
    return " ".join(out)


def report(companies: list[dict[str, Any]]) -> str:
    groups = {role: group(companies, role) for role, _ in ROLES}
    base = {role: place(points(g.grades, g.weights)) for role, g in groups.items()}
    found = {role: slips(g) for role, g in groups.items()}
    first = {role: leaders(groups[role].names, base[role]) for role in groups}
    lines = [
        "# How far can we trust the disclosure rankings?",
        "",
        "**Trust the broad groups more than the exact places.** " + page_note(companies),
        "",
        "The [rankings](../docs/index.html) score what companies publish, not what they emit. The page shows how far each rank moves when our weights change. Here we test the other choices behind it. No grades, weights or ranks change.",
        "",
        "## What if one grade is wrong?",
        "",
        "We moved each grade up or down one step and ranked the group again. This shows what a mistake would do. It does not say how often we make one: **nobody has graded the companies a second time without seeing our grades**, so we do not know.",
        "",
        "| Group | Possible one-step errors | Change who is first, or tie for it | Typical move, heavy criterion | Largest move |",
        "|---|---:|---:|---:|---:|",
    ]
    for role, label in ROLES:
        s = found[role]
        heavy = [abs(x.after - x.before) for x in s if CRITERIA_WEIGHTS[x.key] == max(CRITERIA_WEIGHTS.values())]
        lines.append(f"| {label} | {len(s)} | {sum(x.leaders != first[role] for x in s)} | {stats.median(heavy):g} places | "
                     f"{max(abs(x.after - x.before) for x in s)} places |")
    lines += [
        "",
        "Heavy criteria count four times: location, energy per request and, for makers, model size. The move is for the company whose grade changed. A maker's size and training grades are averages over several models, so one misread model would move them by less than a full step.",
        "",
    ]
    for role, label in ROLES:
        g = groups[role]
        lines += [f"### {label}", "", "| Company | Rank | Range if one of its grades is a step out |", "|---|---:|---:|"]
        for i in sorted(range(len(g.names)), key=lambda i: base[role][i]):
            own = [s.after for s in found[role] if s.name == g.names[i]] + [base[role][i]]
            lines.append(f"| {g.names[i]} | {base[role][i]} | {min(own)} to {max(own)} |")
        lines.append("")
    lines += [
        "## Which criteria separate the companies?",
        "",
        "A weight says how much we want a criterion to count. If every company gets the same grade, it separates nobody, whatever its weight. The last columns split the differences between total scores.",
        "",
        "| Criterion | Weight | Hosts: share of weight | Hosts: share of differences | Makers: share of weight | Makers: share of differences |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    shares = {role: spread_shares(g) for role, g in groups.items()}
    for key, weight in CRITERIA_WEIGHTS.items():
        cells = []
        for role, _ in ROLES:
            g = groups[role]
            cells += [f"{weight / sum(g.weights):.0%}", f"{shares[role][key]:.0%}"] if key in g.keys else ["n/a", "n/a"]
        lines.append(f"| {NAMES[key]} | {weight} | " + " | ".join(cells).replace("-0%", "0%") + " |")
    top = {role: max(shares[role], key=lambda k: shares[role][k]) for role in groups}
    flat = [NAMES[k].lower() for k in groups["maker"].keys if len({row[groups["maker"].keys.index(k)] for row in groups["maker"].grades}) == 1]
    lines += [
        "",
        f"{NAMES[top['maker']]} makes {shares['maker'][top['maker']]:.0%} of the differences between makers, and {NAMES[top['host']].lower()} makes {shares['host'][top['host']]:.0%} between hosts. "
        + (f"Every maker has the same grade for {join(flat)}, so it separates none of them today. " if flat else "")
        + "A negative share means companies that do well on that criterion tend to score lower overall.",
        "",
        "## What if we drop a criterion or use another formula?",
        "",
        "| Change | Hosts: first | Hosts: largest move | Makers: first | Makers: largest move |",
        "|---|---|---:|---|---:|",
    ]
    trials = [(f"Drop {NAMES[k].lower() if k != 'pue' else 'PUE'}", {r: without(g, k) for r, g in groups.items() if k in g.keys})
              for k in CRITERIA_WEIGHTS]
    trials.append(("Reward even disclosure (geometric mean of grade + 1)", {r: geometric(g) for r, g in groups.items()}))
    for name, ranks in trials:
        cells = [f"{join(leaders(groups[r].names, ranks[r]))} | {biggest_move(ranks[r], base[r])}" if r in ranks else "n/a | n/a"
                 for r, _ in ROLES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Our formula lets a high grade on one criterion make up for a zero on another. A plain geometric mean does not, but almost every company has a zero somewhere, so nearly all would score nothing. Adding 1 to each grade avoids that.",
        "",
        "## What this cannot tell you",
        "",
        "- How often our grades are wrong. That needs a second person to grade a sample from the same sources without seeing ours.",
        "- What happens when several grades are wrong at once, or a grade and a weight together.",
        "- Whether we chose the right criteria.",
        "- Which company emits less.",
        "",
        "Studies of company sustainability ratings suggest why grades deserve this check. Six agencies disagreed mostly on how to measure the same thing (56%) and what to include (38%), and little on weights (6%) ([Berg, Kölbel and Rigobon, 2022](https://doi.org/10.1093/rof/rfac033)). Weights also rarely match what drives a ranking ([Paruolo, Saisana and Saltelli, 2013](https://arxiv.org/abs/1104.3009)). We split the differences in a simpler way than they do.",
        "",
        "Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_rankings.py --write`. The grades are in [`data/disclosure_index.json`](../data/disclosure_index.json).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report(json.loads(INDEX.read_text(encoding="utf-8"))["companies"])
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:
        print("Ranking check report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
