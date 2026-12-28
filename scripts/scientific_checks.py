"""Reproduce sensitivity checks from the current offline inputs, without changing any grades."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts import disclosure_value as value, routing_study, scorecard  # noqa: E402

REPORT = ROOT / "reports/Scientific checks.md"


def idle_stress(prompt, reply, share=0.65):
    """Compare stresses to the original upper estimate, holding midpoint PUE fixed separately."""
    same_host = fixed_pue = gpu_only = single = 0
    for model in tc.MODELS:
        gen = dict(model=model, tokens_prompt=prompt, tokens_completion=reply)
        base = tc.footprint(gen, zones=["FR"], offline=True)
        fixed = tc.footprint(gen, zones=["FR"], offline=True, pue=base.pue)
        active = base.energy_wh / base.idle_overhead
        same_host += active / (1 - share) > base.energy_wh_high
        fixed_pue += active / (1 - share) > fixed.energy_wh_high
        gpu_only += active * (1 + 0.625 * share / (1 - share)) > base.energy_wh_high
        single += tc.footprint(gen, zones=["FR"], offline=True, batch=1).energy_wh > base.energy_wh_high
    return same_host, fixed_pue, gpu_only, single


def ranks(rows, equal=False, electricity_only=False):
    """Competition ranks with ties. Keep the published weights unless explicitly varied."""
    scores = {}
    for row in rows:
        points = 0
        for key, weight in scorecard.CRITERIA_WEIGHTS.items():
            grade = row["scored"][key]
            if grade == "na":
                continue
            if electricity_only and row["grades"][key].get("evidence_kind") == "emissions_only":
                continue
            points += grade * (1 if equal else weight)
        scores[row["name"]] = round(points, 6)
    return {name: 1 + sum(other > points for other in scores.values()) for name, points in scores.items()}


def report():
    companies = json.loads((ROOT / "data/disclosure_index.json").read_text(encoding="utf-8"))["companies"]
    groups, _ = routing_study.inputs()
    choices = [[routing_study.candidate(s) for s in scores] for scores in groups.values()]
    lines = [
        "# How sensitive are the conclusions?", "",
        "Generated offline by `scripts/scientific_checks.py`. These are changes to assumptions on the same inputs. "
        "Only a new meter comparison can test accuracy.", "",
        "## Waiting energy and batch", "",
        f"Count of {len(tc.MODELS)} model entries in France exceeding the upper estimate. "
        "The first two tests apply a 65% waiting share to the whole server. The second removes PUE uncertainty. "
        "The third assumes 62.5% of active IT energy goes to GPUs and adds waiting energy only for GPUs. "
        "All three replace the original idle allowance. The last changes only the batch setting to one, outside the default band.", "",
        "| Input / output | Whole server | Fixed PUE | GPU only | Batch one |", "|---|---:|---:|---:|---:|",
    ]
    for x, y in ((100, 300), (500, 500), (10000, 1500)):
        lines.append(f"| {x} / {y} | " + " | ".join(map(str, idle_stress(x, y))) + " |")
    lines.extend(["", "Slugs can share a model family. These counts depend on the chosen lengths and say nothing about traffic frequencies.",
                  "", "## Disclosure ranks", "",
                  "Equal weights give every applicable grade the same weight. The electricity test keeps the normal weights "
                  "and removes credit for response emissions alone. Only companies moving under either scenario appear below. "
                  "Both comparisons leave the human grades intact.", "",
                  "| Group | Company | Published | Equal weights | Electricity required |", "|---|---|---:|---:|---:|"])
    for role in ("host", "maker"):
        rows = [r for r in companies if r["role"] == role]
        equal, strict = ranks(rows, equal=True), ranks(rows, electricity_only=True)
        for row in rows:
            name, rank = row["name"], row["rank"]
            if equal[name] != rank or strict[name] != rank:
                lines.append(f"| {role} | {name} | {rank} | {equal[name]} | {strict[name]} |")
    lines.extend(["", "## Knowing the zone before dispatch", "",
                  f"One request per model across {len(choices)} models. The policy always picks the lowest conditional mean. "
                  "The signal parameter is the chance of reporting true placement instead of drawing from the same prior. "
                  "A redraw can be correct. The figures are expected reductions in attributed emissions, without measured savings.",
                  "", "| Signal | Portfolio reduction (mg) |", "|---|---:|"])
    for signal in (0, 0.1, 0.2, 0.5, 1):
        lines.append(f"| {signal:.0%} | {sum(value.benefit(c, signal=signal) for c in choices):.2f} |")
    pue = sum(value.minimum(c) - value.joint_mean(c, zones=False) for c in choices)
    trimmed = sum(c.score.pue + c.pue_span < c.score.pue_high - 1e-9 for cs in choices for c in cs)
    lines.extend(["", f"Perfect knowledge of PUE alone gives {pue:.2f} mg under the study's symmetric prior. "
                  f"Symmetrizing drops part of the upper range on {trimmed} of {sum(map(len, choices))} endpoints. "
                  "The comparison depends on both signal reliability and the assumed distributions.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = report()
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:
        print("Scientific checks are stale. Run python3 scripts/scientific_checks.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
