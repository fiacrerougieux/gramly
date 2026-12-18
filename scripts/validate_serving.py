"""Compare measured GPU energy at fixed and latency-constrained concurrency.

Run python3 scripts/validate_serving.py [--write | --check]. Offline, no fits
persisted. The only fitted parameters are internal to each cross-validation fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import token_carbon as tc
from scripts.validate_model import BPP, _fit_dense_two_term_rls

SOURCE = ROOT / "data/mlenergy_v3.json"
REPORT = ROOT / "reports/Serving validation.md"
GPUS = ("H100", "B200")
J = "energy_per_token_joules"
MS = "median_itl_ms"


def group_runs(rows):
    """Keep separate checkpoints, workloads, precisions and parallel layouts."""
    groups = defaultdict(dict)
    ambiguous = set()
    for row in rows:
        if row["known_artefact"] or row["gpu_model"] not in GPUS:
            continue
        if row["basis"] != "gpu_measured" or any(
            not math.isfinite(row[k]) or row[k] <= 0
            for k in (J, MS, "avg_batch_size", "max_num_seqs", "avg_output_len")
        ):
            raise ValueError("Expected positive GPU measurements")
        key = tuple(row[k] for k in ("model_id", "task", "precision", "num_gpus", "tp"))
        cell = row["gpu_model"], row["max_num_seqs"]
        if cell in groups[key]:
            ambiguous.add((key, cell))
        groups[key][cell] = row
    for key, cell in ambiguous:
        del groups[key][cell]
    return groups


def contrasts(groups, low, high):
    """Return one contrast per complete 2x2 panel, averaging on log scale."""
    results = {}
    for key, runs in sorted(groups.items()):
        if not all((g, b) in runs for g in GPUS for b in (low, high)):
            continue
        a, b, c, d = [runs[g, cap] for g in GPUS for cap in (low, high)]
        results[key] = {
            "batch": math.sqrt(b[J] / a[J] * d[J] / c[J]),
            "latency": math.sqrt(b[MS] / a[MS] * d[MS] / c[MS]),
            "gpu": math.sqrt(c[J] / a[J] * d[J] / b[J]),
            "gpu_low": c[J] / a[J],
            "gpu_high": d[J] / b[J],
            "fill": min(x["avg_batch_size"] / x["max_num_seqs"] for x in (a, b, c, d)),
            "length": max(x["avg_output_len"] for x in (a, b, c, d))
            / min(x["avg_output_len"] for x in (a, b, c, d)),
        }
    return results


def frontier(groups, limit, common=True):
    """Lowest observed energy on each GPU under the same median latency ceiling."""
    pairs = []
    for key, runs in sorted(groups.items()):
        if key[1] != "lm-arena-chat":
            continue
        choices = []
        for gpu in GPUS:
            feasible = [
                r
                for (g, _), r in runs.items()
                if g == gpu
                and r[MS] <= limit
                and (not common or all((h, r["max_num_seqs"]) in runs for h in GPUS))
            ]
            if feasible:
                choices.append(min(feasible, key=lambda r: r[J]))
        if len(choices) == 2:
            h, b = choices
            pairs.append((b[J] / h[J], h["max_num_seqs"], b["max_num_seqs"]))
    return pairs


def cross_validate(groups):
    """Withhold all models by a publisher, on both GPUs, before refitting."""
    rows = [
        r
        for runs in groups.values()
        for r in runs.values()
        if r["task"] == "lm-arena-chat"
        and r["is_dense"]
        and 16 <= r["max_num_seqs"] <= 256
    ]

    def family(r):
        return r["model_id"].split("/")[0]

    scores = []
    for held in sorted({family(r) for r in rows}):
        for gpu in GPUS:
            train = [r for r in rows if family(r) != held and r["gpu_model"] == gpu]
            if len({r["max_num_seqs"] for r in train}) < 2:
                raise ValueError("Insufficient training sweep")
            a, c = _fit_dense_two_term_rls(
                [
                    (r["total_params_b"], BPP[r["precision"]], r["max_num_seqs"], r[J])
                    for r in train
                ]
            )
            for r in rows:
                if family(r) != held or r["gpu_model"] != gpu:
                    continue
                p, prec = r["total_params_b"], BPP[r["precision"]]

                def predict(batch):
                    return p * (a * prec / batch + c)

                scores.append(
                    (
                        gpu,
                        held,
                        r["model_id"],
                        predict(tc.DENSE_DEFAULT_BATCH) / r[J],
                        predict(r["max_num_seqs"]) / r[J],
                    )
                )
    return scores


def error_factor(scores, index):
    # Same weight per checkpoint, with equal weight per row within checkpoint.
    errors = defaultdict(list)
    for row in scores:
        errors[row[2]].append(abs(math.log(row[index])))
    return math.exp(stats.mean(stats.mean(v) for v in errors.values()))


def report():
    raw = SOURCE.read_text(encoding="utf-8").encode("utf-8")
    data = json.loads(raw)
    rows = data["rows"]
    groups = group_runs(rows)
    main = contrasts(groups, 16, 64)
    n = len(main)
    scores = cross_validate(groups)
    lines = [
        "# Which serving data improve inference energy estimates?",
        "",
        "## Measured energy and latency",
        "",
    ]
    add = lines.append

    def typical(panel, field):
        return stats.median(r[field] for r in panel.values())

    add(
        f"Across {n} matched configurations, increasing the sequence cap from 16 to 64 "
        f"reduced GPU joules per output token by a median **{1 - typical(main, 'batch'):.1%}** "
        f"and increased median inter-token time by **{typical(main, 'latency') - 1:.1%}**. "
        "These are steady-state measurements under load. A larger batch can save energy while making the user wait longer between tokens."
    )
    add("")
    add(
        "Each row holds checkpoint, task, precision, GPU count and tensor parallelism fixed. "
        "Ratios below one mean less energy or less time. The first two columns of ratios average over chips geometrically. "
        "The last two show the hardware comparison at each cap."
    )
    add("")
    add(
        "| Checkpoint | Task | Precision | GPUs / TP | J/token 64÷16 | ms/token 64÷16 | B200÷H100 J at 16 | B200÷H100 J at 64 |"
    )
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for (model, task, prec, count, tp), r in main.items():
        add(
            f"| {model.split('/')[-1]} | {task} | {prec} | {count}/{tp} | "
            + " | ".join(
                f"{r[k]:.3f}" for k in ("batch", "latency", "gpu_low", "gpu_high")
            )
            + " |"
        )
    add("")
    add(
        f"The smallest observed average batch was {min(r['fill'] for r in main.values()):.1%} of its cap. "
        f"Average output lengths differed by up to {max(r['length'] for r in main.values()) - 1:.1%} within a panel. "
        "The workload category is matched, but individual prompts and answers may differ."
    )
    add("")
    add("### Sensitivity to the chosen caps")
    add("")
    add(
        "| Caps | Complete panels | Median J ratio | Median time ratio | Median B200/H100 J ratio | Larger absolute batch effect |"
    )
    add("|---|---:|---:|---:|---:|---:|")
    for low in (8, 16, 32, 64):
        panel = contrasts(groups, low, low * 4)
        wins = sum(
            abs(math.log(x["batch"])) > abs(math.log(x["gpu"])) for x in panel.values()
        )
        add(
            f"| {low} to {low * 4} | {len(panel)} | {typical(panel, 'batch'):.3f} | "
            f"{typical(panel, 'latency'):.3f} | {typical(panel, 'gpu'):.3f} | {wins}/{len(panel)} |"
        )
    add("")
    add(
        "Each comparison needs all four measurements. Hardware effects average the B200/H100 ratios "
        "geometrically over both caps. The last column compares absolute log ratios. "
        "The available panels differ between rows. These contrasts depend on the chosen ranges and do not estimate production variance."
    )
    add("")
    add("### If each GPU can choose its own batch")
    add("")
    add(
        "| Median inter-token limit | Same caps available, B200/H100 J | B200 lower | Different selected caps | All available caps, B200/H100 J |"
    )
    add("|---|---:|---:|---:|---:|")
    for limit in (20, 40, 80):
        pairs = frontier(groups, limit)
        full = frontier(groups, limit, common=False)
        add(
            f"| {limit} ms | {stats.median(x[0] for x in pairs):.3f} | "
            f"{sum(x[0] < 1 for x in pairs)}/{len(pairs)} | {sum(x[1] != x[2] for x in pairs)}/{len(pairs)} | "
            f"{stats.median(x[0] for x in full):.3f} ({len(full)} pairs) |"
        )
    add("")
    add(
        "For each chat configuration, restrict the menu to caps tested on both chips before filtering by latency. "
        "Choose the lowest measured J/token below or at the specified ceiling for each GPU, then take the median ratio across eligible pairs. "
        "The last column allows unequal menus. A wider sweep can exaggerate apparent hardware savings. "
        "These best observed settings exclude queue time, time to first token and tail latency."
    )
    add("")
    add("## Check of the current H100 formula")
    add("")
    add(
        "| Sequence cap | Rows | Median predicted/measured J with default | Median predicted/measured J with cap |"
    )
    add("|---|---:|---:|---:|")
    for cap in (16, 32, 64, 128, 256):
        selected = [
            r
            for runs in groups.values()
            for r in runs.values()
            if r["gpu_model"] == "H100"
            and r["task"] == "lm-arena-chat"
            and r["is_dense"]
            and r["max_num_seqs"] == cap
        ]

        def bias(batch):
            return stats.median(
                tc.dense_decode_j(
                    r["total_params_b"], {"fp8": 8, "bf16": 16}[r["precision"]], batch
                )
                / r[J]
                for r in selected
            )

        add(
            f"| {cap} | {len(selected)} | {bias(tc.DENSE_DEFAULT_BATCH):.3f} | {bias(cap):.3f} |"
        )
    add("")
    add(
        "This in-sample diagnostic runs the shipped dense_decode_j function without refitting. "
        "Ratios below one indicate underestimated energy. This H100 kernel includes a reference prompt allowance. "
        "The full dashboard also applies context, hardware and site adjustments."
    )
    add("")
    add("## Does learning the sequence cap improve predictions?")
    add("")
    add(
        "Hold out all checkpoints from one publisher at a time. Refit the two coefficients of Gramly’s dense GPU formula "
        "on the other publishers separately for each chip. The same fit predicts each held-out row twice, "
        f"first assuming the default cap of {tc.DENSE_DEFAULT_BATCH}, then using the recorded cap. "
        "Use dense chat sweeps at caps 16–256, including configurations that have no match on the other chip."
    )
    add("")
    add("| GPU | Held out | Checkpoints | Rows | Error with default | Error with cap |")
    add("|---|---|---:|---:|---:|---:|")
    for gpu in GPUS:
        for vendor in sorted({r[1] for r in scores}) + ["All folds"]:
            subset = [
                r
                for r in scores
                if r[0] == gpu and (vendor == "All folds" or r[1] == vendor)
            ]
            add(
                f"| {gpu} | {vendor} | {len({r[2] for r in subset})} | {len(subset)} | "
                f"{error_factor(subset, 3):.3f}× | {error_factor(subset, 4):.3f}× |"
            )
    add("")
    add(
        "Error is exp(mean absolute log prediction/measured ratio), weighted equally by checkpoint, "
        "then equally by row within each checkpoint. A perfect estimate scores 1×. Fit GPU joules per output token "
        "as P × (a × bytes per weight / cap + c) by relative least squares, where P is billions of parameters. "
        "This tests the value of batch information in the model form. The same benchmark informed the original formula, "
        "so this is internal cross-validation. It does not independently validate the shipped whole-server multipliers."
    )
    add("")
    add("## Limits and next measurement")
    add("")
    add(
        "Capture actual active sequences over time alongside tokens, precision, power and latency. "
        "Measure GPU energy and AC input simultaneously, including idle intervals. "
        "No paired wall readings are available here. No inference about B300s, cooling, emissions or successful tasks follows from these GPU ratios. "
        "Multiple panels reuse checkpoints and no independent run repeats are available, so the counts are descriptive."
    )
    add("")
    add(
        f"[ML.ENERGY v3]({data['_meta']['source']}), [local snapshot](../data/mlenergy_v3.json), "
        f"{len(rows)} rows, {sum(r['known_artefact'] for r in rows)} flagged artefact excluded. "
        f"{sum(not r['known_artefact'] for r in rows) - sum(map(len, groups.values()))} rows in ambiguous duplicate cells excluded. "
        "The GPU energy window includes prompt processing. The snapshot hash uses LF line endings. "
        f"SHA-256 `{hashlib.sha256(raw).hexdigest()}`."
    )
    add("")
    add(
        "See the [independent measurement protocol](Serving%20experiment.md) for the planned external test."
    )
    add("")
    add(
        "Reproduce with `python3 scripts/validate_serving.py --check`. Regenerate with `--write`."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    md = report()
    if args.write:
        REPORT.write_text(md, encoding="utf-8")
    elif args.check:
        if REPORT.read_text(encoding="utf-8") != md:
            sys.exit("Serving validation report is stale")
    else:
        print(md, end="")
