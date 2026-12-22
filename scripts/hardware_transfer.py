"""Phase I. Test residual calibration on withheld publishers and A100 controls."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import geometric_mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import continuous_routing as h

NOTES = h.f.NOTES
CONTROLS = NOTES / "a100_controls.json"
TITLE = "Hardware transfer.md"
METHODS = ("legacy", "three_quarters")


def extract(paths):
    rows = {}
    for path in paths:
        for key, record in json.loads(path.read_bytes()).items():
            model = record["run"]["model"]
            if model not in {"Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"}:
                continue
            row = h.traces.derive(record, model, require_match=False)
            if row:
                if key != row["run"] or key in rows:
                    raise ValueError("Invalid or duplicate run ID")
                rows[key] = dict(
                    **row,
                    declared=record["run"]["requests_arrived_derived"],
                    model=model.lower(),
                    record_sha256=hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()
                    ).hexdigest(),
                )
    if len(rows) != 5:
        raise ValueError("Expected five dense controls")
    return dict(
        source=h.traces.SOURCE,
        accessed="2026-12-22",
        license="CC BY 4.0",
        credit="LLM Power Trace Explorer, systems-power-review",
        changes="Derived dense prompt means and sliding GPU energy bounds",
        rows=[rows[k] for k in sorted(rows)],
    )


def envelope(rows, field):
    # Equal weight per checkpoint, then per replicate within a checkpoint.
    return geometric_mean(
        geometric_mean(r[field] for r in rows if r["model"] == model)
        for model in sorted({r["model"] for r in rows})
    )


def external():
    controls = h.a.load(CONTROLS)["rows"]
    for r in controls:
        energy = h.tc.energy(
            *h.tc.MODELS[r["model"]],
            512,
            0,
            quant_bits=16,
            batch=32,
            uncached_in_tokens=r["prompt"],
        )
        r["prediction"] = energy.gpu_wh * 3600 / 512
        for side in ("low", "high"):
            r[side] = r[side + "_j_per_output"] / r["prediction"]
        ratio = r["arrivals"] / r["declared"]
        r["wide_low"] = r["low"] * min(1, ratio)
        r["wide_high"] = r["high"] * max(1, ratio)
    strict = [r for r in controls if r["declared"] == r["arrivals"]]
    low, high = (envelope(strict, side) for side in ("low", "high"))
    wide = [envelope(controls, side) for side in ("wide_low", "wide_high")]
    tests = []
    for r in h.external():
        for method in METHODS:
            pred = r["predictions"][method]
            tests.append(
                dict(
                    run=r["run"],
                    method=method,
                    measured_low=r["low_j_per_output"],
                    measured_high=r["high_j_per_output"],
                    predicted_low=low * pred,
                    predicted_high=high * pred,
                    required_low=r["low_j_per_output"] / pred,
                    required_high=r["high_j_per_output"] / pred,
                )
            )
    return dict(controls=controls, sensitivity=wide, low=low, high=high, tests=tests)


def folds(rows):
    for task in sorted({r["task"] for r in rows}):
        sample = [r for r in rows if r["task"] == task]
        for publisher in sorted({r["publisher"] for r in sample}):
            train = [r for r in sample if r["publisher"] != publisher]
            test = [r for r in sample if r["publisher"] == publisher]
            yield task, publisher, train, test


def score(values):
    return median(max(v, 1 / v) for v in values), geometric_mean(values)


def replay():
    rows = []
    for r in h.g.measured_rows():
        output = 400 if r["task"] == "lm-arena-chat" else round(r["avg_output_len"])
        rows.append(
            dict(
                task=r["task"],
                publisher=h.a.publisher(r),
                gpu=r["gpu_model"],
                model=r["model_id"],
                **h.predict(r, output),
            )
        )
    scores, factors = [], []
    for task, pub, train, test in folds(rows):
        for calibration in ("unchanged", "pooled", "gpu"):
            corrected = {m: [] for m in METHODS}
            for gpu in sorted({r["gpu"] for r in test}):
                fit = [r for r in train if calibration != "gpu" or r["gpu"] == gpu]
                for m in METHODS:
                    factor = (
                        1
                        if calibration == "unchanged"
                        else 1 / geometric_mean(r[m] for r in fit)
                    )
                    if calibration != "unchanged":
                        factors.append(
                            dict(
                                task=task,
                                held_out=pub,
                                gpu=gpu,
                                method=m,
                                calibration=calibration,
                                factor=factor,
                                runs=len(fit),
                                publishers=sorted({r["publisher"] for r in fit}),
                            )
                        )
                    corrected[m].extend(
                        (r, r[m] * factor) for r in test if r["gpu"] == gpu
                    )
            for model in ["all", *sorted({r["model"] for r in test})]:
                for m in METHODS:
                    values = [
                        v
                        for r, v in corrected[m]
                        if model == "all" or r["model"] == model
                    ]
                    error, bias = score(values)
                    if m == "legacy":
                        baseline = error
                    scores.append(
                        dict(
                            task=task,
                            held_out=pub,
                            model=model,
                            calibration=calibration,
                            method=m,
                            runs=len(values),
                            error=error,
                            bias=bias,
                            gain=1 - error / baseline,
                        )
                    )
    return scores, factors


def report(scores, ext):
    lines = [
        """# Phase I hardware calibration and publisher transfer

**Keep production unchanged.** A single correction inferred from dense A100
runs cannot reconcile either sparse prediction with the display traces.
Fitting separate GPU corrections on other publishers still leaves large
biases on both workloads.

## Leave one publisher out

Use the Phase H ML.ENERGY GPU replay (300 prompt tokens, sequence cap as
batch, 400 chat output tokens or rounded mean GPQA length). Within each
workload, withhold every checkpoint of one publisher. For each estimator,
multiply predictions by the geometric mean of measured/predicted on other
publishers, either pooled or separately for H100 and B200. Each training
run gets equal weight. The existing hardware multipliers remain in place.
The unchanged column uses no additional fit.

Errors below are median symmetric factors for 75% shared weights. Bias is
geometric predicted/measured after GPU calibration. Gain compares median
error against legacy fitted on the same GPU folds. Negative gain means
legacy was more accurate.

| Task | Held out | Runs | Unchanged | Pooled | GPU | GPU bias | GPU gain |
|---|---|---:|---:|---:|---:|---:|---:|"""
    ]
    selected = [
        s for s in scores if s["model"] == "all" and s["method"] == "three_quarters"
    ]
    for s in selected:
        if s["calibration"] != "gpu":
            continue
        errors = {
            r["calibration"]: r["error"]
            for r in selected
            if (r["task"], r["held_out"]) == (s["task"], s["held_out"])
        }
        lines.append(
            f"| {s['task']} | {s['held_out']} | {s['runs']} | {errors['unchanged']:.3f} | {errors['pooled']:.3f} | {s['error']:.3f} | {s['bias']:.3f} | {s['gain']:.1%} |"
        )
    lines.append("""
Only Qwen chat meets both the 10% gain and 0.90 to 1.10 bias targets
when applied per fold. On GPQA, the DeepSeek fold has just five runs.
OpenAI GPQA gets worse relative to unchanged continuous predictions even
though it beats recalibrated legacy. Precision, workload, parallelism and
publisher mix can all affect the fitted factors. Some GPU fits draw on just
one publisher. The 75% choice and existing estimator were already exposed
to this benchmark. Only the new calibration excludes the test publisher.

## External A100 controls

[LLM Power Trace Explorer](https://systems-power-review.github.io/AI-power-trace-explorer/),
systems-power-review, accessed 22 December 2026, [CC BY 4.0](https://github.com/systems-power-review/AI-power-trace-explorer#license).
Use all five dense Qwen3 controls matching the Phase H single A100,
BF16, default KV, closed-loop concurrency 32 protocol. Integrate left-held
display power over every placement of the request window. Divide by
arrivals × 512 and use rounded arrival-weighted prompt means. The factor
is reconstructed GPU J/output token divided by Gramly's dense H100 estimate.

| Control | Binned arrivals | Metadata arrivals | Factor using bins |
|---|---:|---:|---:|""")
    for r in ext["controls"]:
        lines.append(
            f"| `{r['run']}` | {r['arrivals']} | {r['declared']} | {r['low']:.3f} to {r['high']:.3f} |"
        )
    lo, hi = ext["sensitivity"]
    lines.append(f"""
The two consistent 14B controls give **{ext["low"]:.3f} to {ext["high"]:.3f}×**.
Including all five and allowing either count for each denominator gives
**{lo:.3f} to {hi:.3f}×**. Take geometric means of each endpoint within
checkpoint, then across checkpoints. The sensitivity holds prompts and
durations fixed. Neither interval accounts for unknown completion counts,
cache hits, downsampling or actual occupancy.

Apply the two-control range to the three Phase H sparse Qwen3-30B-A3B runs.
The last column gives the multiplier each uncorrected prediction would
need to intersect its reconstructed range. Energy is GPU J/output token.

| Sweep | Method | Reconstructed | Corrected | Required factor |
|---|---|---:|---:|---:|""")
    for r in ext["tests"]:
        ranges = " | ".join(
            f"{r[k + '_low']:.3f} to {r[k + '_high']:.3f}"
            for k in ("measured", "predicted", "required")
        )
        lines.append(f"| {r['run'].split('_')[0]} | {r['method']} | {ranges} |")
    lines.append("""
Even the five-control sensitivity leaves legacy below and continuous
above each sparse range. Dense residuals combine hardware and model error.
These data cannot identify an A100 multiplier specific to sparse inference.
All three sparse runs repeat one publisher and checkpoint already examined
in Phase H. Independent validation remains open.

For the next test, freeze both predictors before collecting synchronized
GPU energy and completed output counts for unseen sparse publishers on
matched devices. Record actual batch, precision, cache hits and parallelism.
Compare the same checkpoint across GPUs before transferring corrections.

## Reproduction

Run `python3 scripts/no_network.py -- python3 scripts/hardware_transfer.py --check`.
Use `--write` to regenerate the report, phase_i.csv (publisher and checkpoint
scores) and phase_i.json (fit provenance, scores and external comparisons).
To rebuild a100_controls.json append `--bundles` followed by the three
public display JSON paths containing the KV, TP and weight sweeps for
Qwen3-8B, 14B and 32B. Record hashes use sorted-key Python JSON. The sparse
input is Phase H trace_windows.json.
""")
    return "\n".join(lines)


def artifacts():
    scores, factors = replay()
    ext = external()
    data = dict(
        scores=scores,
        factors=factors,
        external=ext,
        decision="hold",
        independent=None,
        inputs={
            str(p): h.a.digest(p)
            for p in (
                h.a.INPUTS[0],
                h.a.INPUTS[2],
                CONTROLS.relative_to(h.f.ROOT),
                h.traces.DEST.relative_to(h.f.ROOT),
            )
        },
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(scores[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(json.loads(h.a.serial(scores)))
    md = report(scores, ext)
    return {
        NOTES / TITLE: md,
        h.f.ROOT / "reports" / TITLE: md,
        NOTES / "phase_i.json": h.a.serial(data),
        NOTES / "phase_i.csv": buf.getvalue(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--bundles", type=Path, nargs="+")
    args = parser.parse_args()

    def verify(path, content):
        if args.write:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {path}")

    if args.bundles:
        verify(CONTROLS, h.a.serial(extract(args.bundles)))
    for path, content in artifacts().items():
        verify(path, content)
