"""Phase H. Continuous sparse routing and Phase G production gates, offline."""

import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import closed_promotion as g, trace_windows as traces

f, a, tc = g.f, g.a, g.f.tc
TITLE = "Continuous sparse routing.md"
SHARES = {"quarter": 0.25, "half": 0.5, "three_quarters": 0.75}


def route(total, active, shared=0.5):
    """Encode a share exactly as a ratio for the existing coverage kernel."""
    if not 0 < active < 0.99 * total or not 0 <= shared < 1:
        raise ValueError("Expected sparse sizes and shared fraction in [0,1)")
    fraction = active * (1 - shared) / (total - active * shared)
    numerator, denominator = fraction.as_integer_ratio()
    return denominator, numerator, 1.0, 1.0


def estimate(total, active, bits, batch, prompt=500, output=500, shared=0.5):
    return tc.energy(
        total,
        active,
        output,
        0,
        quant_bits=bits,
        batch=batch,
        uncached_in_tokens=prompt,
        routing=route(total, active, shared),
    )


def predict(row, output):
    bits = tc.QUANT_TO_BITS[row["precision"]]
    args = (
        row["total_params_b"],
        row["active_params_b"],
        bits,
        row["max_num_seqs"],
        300,
        output,
    )
    scale = (
        3600
        / output
        * tc._hw_mult(row["gpu_model"].lower(), True, bits)[1]
        / row["energy_per_token_joules"]
    )
    return {
        **g.predictions(row, output),
        **{m: estimate(*args, shared=s).gpu_wh * scale for m, s in SHARES.items()},
    }


def probes(shared):
    for bits in (8, 16):
        limits = [("gpu", r["total_b"]) for r in f.thresholds() if r["bits"] == bits]
        for batch in (8, 64, 256):
            for kind, total in limits + [("E256", 2560), ("E512", 5120)]:
                pair = [
                    estimate(total * (1 + d), 80, bits, batch, shared=shared)
                    for d in (-1e-7, 1e-7)
                ]
                yield dict(
                    kind=kind,
                    bits=bits,
                    batch=batch,
                    total_b=total,
                    ratio=pair[1].server_wh / pair[0].server_wh,
                )


def study():
    rows = g.measured_rows()
    records = [
        r
        for task in ("lm-arena-chat", "gpqa")
        for r in g.scores(rows, task, predict, (*g.METHODS, *SHARES))
    ]
    sweep = []
    for r in f.scenarios():
        row = {
            k: r[k]
            for k in (
                "tier",
                "level",
                "total_b",
                "active_b",
                "bits",
                "batch",
                "legacy_server_wh",
            )
        }
        for name, share in SHARES.items():
            value = estimate(
                r["total_b"], r["active_b"], r["bits"], r["batch"], shared=share
            )
            row[name + "_server_wh"] = value.server_wh
            row[name + "_gpu_wh"] = value.gpu_wh
        sweep.append(row)
    reviews = {
        name: g.evaluate(name, records, sweep, probes(share))
        for name, share in SHARES.items()
    }
    return dict(
        external=external(),
        scores=records,
        scenarios=sweep,
        reviews=reviews,
        inputs={
            p: a.digest(p)
            for p in (
                a.INPUTS[0],
                "data/closed_model_sizes.json",
                "data/provider_hardware.json",
                str(traces.DEST.relative_to(a.ROOT)),
            )
        },
    )


def external():
    evidence = a.load(traces.DEST)
    rows = []
    for r in evidence["rows"]:
        args = (*tc.MODELS["qwen/qwen3-30b-a3b"], 16, 32, r["prompt"], 512)
        predictions = {"legacy": f.estimates(*args)[1]["legacy"][0] * 3600 / 512}
        for name, share in SHARES.items():
            predictions[name] = estimate(*args, shared=share).gpu_wh * 3600 / 512
        rows.append(dict(**r, predictions=predictions))
    return rows


def report(data):
    lines = [
        """# Phase H continuous sparse routing

**Keep the production fallback.** The continuous model removes the tested
jumps. Assuming 75% shared active weights also meets both pooled accuracy and
bias targets, but the result depends on publisher mix and does poorly on
the external A100 comparison.

## Estimator

For total weights T and active weights A, assume S = s × A weights are shared.
The remaining T − S weights are experts. A token selects fraction
(A − S) / (T − S) of them. The ratio stays feasible for 0 < A < 0.99T.
Its rational representation feeds the existing skewed coverage calculation.
The numerator and denominator encode a fraction and have no architectural
meaning as expert counts. No publisher identity enters the prediction.
The midpoint s = 0.50 and sensitivities 0.25 and 0.75 are assumptions.
The 75% case was identified retrospectively.

Only GPU and server energy are in scope. The routed server conversion uses
the existing fixed multiplier. Device provisioning and embodied emissions
still use rounded hardware counts. There is no claim of continuity across
the dense cutoff or across hardware changes.

## Measured GPU replay

Use the [Phase G protocol](../../reports/Closed%20model%20production%20decision.md)
unchanged, including the 300-token prompt assumption, sequence cap as batch,
400 output tokens for chat and rounded mean output for GPQA. Each workload
has 125 runs. Median error uses the larger of prediction/measurement and
its reciprocal. Bias is geometric prediction/measurement. Gain measures
relative reduction in median error from legacy.

| Workload | Method | Median error | Bias | Gain |
|---|---|---:|---:|---:|"""
    ]
    for r in data["scores"]:
        if r["group"] == "all":
            lines.append(
                "| {task} | {method} | {median:.3f}× | {bias:.3f}× | {gain:.1%} |".format(
                    **r
                )
            )
    lines.append("""
## Publisher sensitivity

The table shows the 75% case. Dropping a publisher changes the scoring mix
without refitting. The CSV contains all methods, publisher groups and checkpoints.

| Workload | Group | Publisher | Runs | Bias | Gain |
|---|---|---|---:|---:|---:|""")
    for r in data["scores"]:
        if r["method"] == "three_quarters" and r["group"] in ("omit", "publisher"):
            lines.append(
                "| {task} | {group} | {name} | {runs} | {bias:.3f}× | {gain:.1%} |".format(
                    **r
                )
            )
    lines.append("""
## Production decision

Apply the Phase G gates. Check server Wh across 360 scenarios and probe
both previous routing cutoffs plus four GPU boundaries at 80B active,
8 and 16 bits and batches 8, 64 and 256. Compare ±0.00001% around each
threshold. All 36 ratios per method must be within 0.00001 of one.

| Shared | Covered | Largest absolute ratio deviation | Failed gates | Decision |
|---|---:|---:|---|---|""")
    for name, result in data["reviews"].items():
        worst = max(abs(p["ratio"] - 1) for p in result["probes"])
        failed = ", ".join(k for k, v in result["gates"].items() if v is False)
        lines.append(
            f"| {SHARES[name]:.0%} | {result['covered']} | {worst:.3g} | {failed} | {result['decision']} |"
        )
    lines.append("""
## External comparison, GPU joules per output token

[LLM Power Trace Explorer](https://systems-power-review.github.io/AI-power-trace-explorer/),
systems-power-review, accessed 22 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Derived from the three PASS_MAIN Qwen3-30B-A3B BF16 runs on one A100 with
default KV precision and closed-loop concurrency 32. These are repeated
configurations of one model. See [Table 9 and Appendix B](https://arxiv.org/pdf/2610.38315#page=20).

| Run | Alignment range | Legacy | 25% | 50% | 75% |
|---|---:|---:|---:|---:|---:|""")
    for r in data["external"]:
        lines.append(
            "| `{run}` | {low_j_per_output:.3f} to {high_j_per_output:.3f} | ".format(
                **r
            )
            + " | ".join(f"{v:.3f}" for v in r["predictions"].values())
            + " |"
        )
    lines.append("""
The public display traces include startup and have a different time origin
from the request bins. Hold each power sample until the next and integrate
every possible placement of the request duration within the capture.
Divide extrema by arrivals × 512, assuming all arrivals complete. These
ranges only describe alignment uncertainty under that reconstruction.
Downsampling, in-flight work, caching and actual occupancy remain uncertain.

Use rounded arrival-weighted prompt lengths, no assumed cache hits,
30.5B total and 3.3B active. Gramly has no calibrated A100 multiplier.
The table uses H100 predictions unchanged. Legacy falls below each range
and all three variants exceed each range. The comparison cannot isolate
hardware from routing error. Independent validation remains unverified.
The next useful measurement is time-aligned H100 or B200 GPU and server
energy with completed output counts across several unseen publishers.

Rebuild [trace summaries](trace_windows.json) with
`python3 scripts/trace_windows.py BUNDLE1.json BUNDLE2.json` using the
explorer display JSON objects keyed by run ID for the KV and TP runs.
Record hashes use sorted-key Python JSON. Verify [scores](phase_h.csv)
and [scenarios, gates and probes](phase_h.json) with
`python3 scripts/no_network.py -- python3 scripts/continuous_routing.py --check`.
Use `--write` to regenerate.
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
    published = md.replace("../../reports/", "./")
    for filename in ("trace_windows.json", "phase_h.csv", "phase_h.json"):
        published = published.replace(
            "](" + filename, "](../research_notes/Closed%20model%20sizing/" + filename
        )
    return {
        f.NOTES / TITLE: md,
        f.ROOT / "reports" / TITLE: published,
        f.NOTES / "phase_h.json": a.serial(data),
        f.NOTES / "phase_h.csv": buf.getvalue(),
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
