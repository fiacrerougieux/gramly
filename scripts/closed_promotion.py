"""Phase G offline production decision for the Phase F routing candidates."""

import argparse
import csv
import io
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import closed_sizing as f

a = f.phase_a
METHODS = ("legacy", "E256", "E512")
TITLE = "Closed model production decision.md"


def select(values, method):
    return values[method] if method in values else values["legacy"]


def predictions(row, output):
    bits = f.tc.QUANT_TO_BITS[row["precision"]]
    _, values = f.estimates(
        row["total_params_b"],
        row["active_params_b"],
        bits,
        row["max_num_seqs"],
        300,
        output,
        0,
    )
    scale = 3600 / output * f.tc._hw_mult(row["gpu_model"].lower(), True, bits)[1]
    return {
        m: select(values, m)[0] * scale / row["energy_per_token_joules"]
        for m in METHODS
    }


def scores(rows, task, predict=predictions, methods=METHODS):
    # Keep Phase F's chat proxy. For long answers use the recorded mean length.
    sample = [
        (
            a.publisher(r),
            r["model_id"],
            predict(
                r, 400 if task == "lm-arena-chat" else round(r["avg_output_len"])
            ),
        )
        for r in rows
        if r["task"] == task
    ]
    groups = [("all", "all", sample)]
    for p in sorted({x[0] for x in sample}):
        groups.append(("publisher", p, [x for x in sample if x[0] == p]))
        groups.append(("omit", p, [x for x in sample if x[0] != p]))
    for model in sorted({x[1] for x in sample}):
        groups.append(("model", model, [x for x in sample if x[1] == model]))
    for kind, name, group in groups:
        for m in methods:
            ratios = [x[2][m] for x in group]
            median = statistics.median(max(v, 1 / v) for v in ratios)
            if m == "legacy":
                base = median
            yield dict(
                task=task,
                group=kind,
                name=name,
                method=m,
                runs=len(group),
                median=median,
                bias=statistics.geometric_mean(ratios),
                gain=1 - median / base,
            )


def boundaries(method):
    probes = []
    for bits in (8, 16):
        for batch in (8, 64, 256):
            for row in f.thresholds():
                if row["bits"] == bits:
                    probes.append(("gpu", bits, batch, row["total_b"]))
            probes.append(("switch", bits, batch, 80 * int(method[1:]) / 8))
    for kind, bits, batch, total in probes:
        left, right = [
            select(f.estimates(total * (1 + d), 80, bits, batch)[1], method)[1]
            for d in (-1e-7, 1e-7)
        ]
        yield dict(kind=kind, bits=bits, batch=batch, total_b=total, ratio=right / left)


def evaluate(method, records, scenarios, probes=None):
    rows = [r for r in records if r["method"] == method]
    pooled = [r for r in rows if r["group"] == "all"]
    families = [r for r in rows if r["group"] in ("publisher", "model")]
    omissions = [r for r in rows if r["group"] == "omit"]
    jumps = list(boundaries(method) if probes is None else probes)
    fallback = 0
    covered = 0
    for r in scenarios:
        key = method + "_server_wh"
        fallback += r[key] is None
        value = r["legacy_server_wh"] if r[key] is None else r[key]
        covered += math.isfinite(value) and value > 0
    gates = dict(
        accuracy=all(r["gain"] >= 0.10 for r in pooled),
        bias=all(0.90 <= r["bias"] <= 1.10 for r in pooled),
        families=all(r["gain"] >= 0 for r in families),
        robustness=all(
            r["gain"] >= 0.10 and 0.90 <= r["bias"] <= 1.10 for r in omissions
        ),
        coverage=covered == len(scenarios),
        continuity=all(abs(j["ratio"] - 1) <= 1e-5 for j in jumps),
        independent=None,  # No untouched source in this replay.
    )
    return dict(
        gates=gates,
        decision="advance" if all(gates.values()) else "hold",
        fallback=fallback,
        covered=covered,
        probes=jumps,
    )


def measured_rows():
    source = a.INPUTS[0]
    digest = a.digest(source)
    if digest != a.load(a.BASE)["inputs"][source]:
        raise ValueError("ML.ENERGY differs from Phase A")
    rows = [
        r
        for r in a.load(source)["rows"]
        if not r["is_dense"]
        and r["basis"] == "gpu_measured"
        and not r.get("known_artefact")
        and r["gpu_model"] in ("H100", "B200")
    ]
    return rows


def study():
    source = a.INPUTS[0]
    digest = a.digest(source)
    rows = measured_rows()
    records = [s for task in ("lm-arena-chat", "gpqa") for s in scores(rows, task)]
    scenarios = list(f.scenarios())
    return dict(
        inputs={
            source: digest,
            "data/closed_model_sizes.json": a.digest("data/closed_model_sizes.json"),
        },
        scores=records,
        scenarios=len(scenarios),
        candidates={m: evaluate(m, records, scenarios) for m in METHODS[1:]},
    )


def report(data):
    candidates = data["candidates"]
    lines = [
        """# Phase G closed-model production decision

**Keep the production fallback.** Both top-8 routing assumptions reduce pooled
median error on both workloads. E256 loses accuracy on Llama 4 Maverick.
E512 underpredicts on both workloads. Neither is stable when the publisher mix changes.
The evidence does not support a default change or a family-specific rollout.

## GPU energy per output token

Each row compares predictions with measured GPU joules per output token.
Error is the median of max(predicted/measured, measured/predicted).
Bias is the geometric mean of predicted/measured. Gain is the relative
reduction in median error against legacy on the same runs.

| Workload | Method | Runs | Error | Bias | Gain |
|---|---|---:|---:|---:|---:|"""
    ]
    for r in data["scores"]:
        if r["group"] == "all":
            lines.append(
                "| {task} | {method} | {runs} | {median:.3f}× | {bias:.3f}× | {gain:.1%} |".format(
                    **r
                )
            )
    lines.append("""
## Production gates

All gates must pass. Accuracy requires at least 10% gain and bias must be
0.90 to 1.10 inclusive on each workload. Robustness applies both tests after
omitting each publisher in turn without refitting. Repeated configurations
share checkpoints, so the family screen conservatively flags any publisher
or checkpoint median regression. It does not establish statistical significance.

| Gate | E256 | E512 |
|---|---|---|""")
    labels = {True: "Pass", False: "Fail", None: "Unverified"}
    for gate in candidates["E256"]["gates"]:
        lines.append(
            f"| {gate.capitalize()} | "
            + " | ".join(labels[v["gates"][gate]] for v in candidates.values())
            + " |"
        )
    lines.append("""
## Sensitivity to publisher mix

Each candidate cell shows gain and bias. See the CSV for every checkpoint.

| Workload | Omitted | Remaining runs | E256 | E512 |
|---|---|---:|---:|---:|""")
    for r in data["scores"]:
        if r["group"] == "omit" and r["method"] == "legacy":
            pair = [
                x
                for x in data["scores"]
                if x["group"] == "omit"
                and x["task"] == r["task"]
                and x["name"] == r["name"]
                and x["method"] != "legacy"
            ]
            lines.append(
                "| {task} | {name} | {runs} | ".format(**r)
                + " | ".join("{gain:.1%} / {bias:.3f}×".format(**x) for x in pair)
                + " |"
            )
    for m in candidates:
        worst = min(
            (r for r in data["scores"] if r["group"] == "model" and r["method"] == m),
            key=lambda r: r["gain"],
        )
        lines.append(
            "\n{method} increases median error by ".format(**worst)
            + f"{-worst['gain']:.1%} on `{worst['name']}` ({worst['runs']} runs)."
        )
    lines.append("""
## Simulated server energy

Use legacy whenever active/total falls below 8 divided by the expert count.
Coverage requires positive finite server Wh on every Phase F scenario.
Probe both sides (±0.00001%) of the Phase F GPU boundaries and the routing
cutoff at 80B active, 8 and 16 bits, batches 8, 64 and 256. Hold input and
output at 500 tokens each and duration at seven seconds. Continuity requires
each after/before ratio to be within 0.00001 of one. The switch probes
stress the fallback even outside the listed tier assumptions.

| Method | Covered | Legacy uses | Largest GPU boundary ratio | Largest switch ratio |
|---|---:|---:|---:|---:|""")
    for m, v in candidates.items():
        ratios = [
            max(j["ratio"] for j in v["probes"] if j["kind"] == k)
            for k in ("gpu", "switch")
        ]
        lines.append(
            f"| {m} | {v['covered']}/{data['scenarios']} | {v['fallback']} | {ratios[0]:.6f}× | {ratios[1]:.3f}× |"
        )
    lines.append("""
E512 stays continuous at the tested GPU boundaries. Its switch at 5120B
total is a stress case. No listed scenario needs that fallback.

## Evidence limits and next decision

Use the frozen ML.ENERGY v3 sparse H100/B200 measured rows without flagged
artefacts. Retain sizes, precision and sequence cap as batch. Hide routing
and GPU count. Use 300 prompt tokens, 400 output tokens for the Phase F
chat replay and rounded measured mean output length for GPQA. The latter
is conditional on observed length. Each run has equal weight.

GPQA adds a workload outside Phase F. [Model validation](../../reports/Model%20validation.md)
already examined GPQA and the routed coefficient uses ML.ENERGY and InferenceX.
Neither workload qualifies as independent. Server scenarios are simulations.
Before reconsidering, freeze a continuous fallback and test on unseen deployments
with paired GPU and wall readings, token lengths, occupancy and routing metadata.
Independent proprietary measurements remain necessary for closed-model accuracy.

[Group scores](phase_g.csv) and [input hashes, gates and probes](phase_g.json)
can be checked with `python3 scripts/no_network.py -- python3 scripts/closed_promotion.py --check`.
""")
    return "\n".join(lines)


def artifacts():
    data = study()
    md = report(data)
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(data["scores"][0]), lineterminator="\n"
    )
    writer.writeheader()
    for row in data["scores"]:
        writer.writerow(
            {k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()}
        )
    return {
        f.NOTES / TITLE: md,
        f.NOTES / "phase_g.csv": buf.getvalue(),
        f.NOTES / "phase_g.json": a.serial(data),
        f.ROOT / "reports" / TITLE: md.replace("../../reports/", "./").replace(
            "](phase_g.", "](../research_notes/Closed%20model%20sizing/phase_g."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, content in artifacts().items():
        if args.write:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {path}")
