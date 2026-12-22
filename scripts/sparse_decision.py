"""Phases J and K. Sparse GPU input ablation and held-out interval study."""

import argparse
import csv
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import hardware_transfer as i

h = i.h
tc = h.tc
POINTS = ("legacy", "continuous", "blend")
STAGES = (
    "legacy",
    "continuous",
    "routing",
    "context",
    "length",
    "occupancy",
    "continuous_observed",
)
TITLES = {"j": "Sparse input ablation.md", "k": "Sparse interval decision.md"}


def ratios(r, output):
    """Phase H reference, then change routing, context, output and batch in sequence."""
    t, a = r["total_params_b"], r["active_params_b"]
    bits = tc.QUANT_TO_BITS[r["precision"]]
    key = r["openrouter_id"]
    route = tc.MOE_ROUTING[key]
    local, window = tc.model_kv_local(key)
    context = dict(
        l_star=tc.model_context_profile(key, t, a)[0],
        kv_bytes_per_tok=tc.model_kv_bytes_per_tok(key, t, a),
        kv_local_bytes_per_tok=local,
        kv_window=window,
    )
    scale = (
        3600
        * tc._hw_mult(r["gpu_model"].lower(), True, bits)[1]
        / r["energy_per_token_joules"]
    )
    cap, batch = r["max_num_seqs"], r["avg_batch_size"]
    observed = round(r["avg_output_len"])

    def run(n, b, routing, **kwargs):
        return (
            tc.energy(
                t,
                a,
                n,
                0,
                quant_bits=bits,
                batch=b,
                uncached_in_tokens=300,
                routing=routing,
                **kwargs,
            ).gpu_wh
            * scale
            / n
        )

    shared = h.route(t, a, 0.75)
    legacy = run(output, cap, None)
    continuous = run(output, cap, shared)
    return dict(
        legacy=legacy,
        continuous=continuous,
        blend=math.sqrt(legacy * continuous),
        routing=run(output, cap, route),
        context=run(output, cap, route, **context),
        length=run(observed, cap, route, **context),
        occupancy=run(observed, batch, route, **context),
        continuous_observed=run(observed, batch, shared),
    )


def spreads(rows):
    groups = defaultdict(list)
    for r in rows:
        key = tuple(
            r[k] for k in ("task", "model_id", "precision", "gpu_model", "max_num_seqs")
        )
        groups[key].append(r)
    for key, group in sorted(groups.items()):
        tp = sorted({r["tp"] for r in group})
        if len(tp) > 1:
            values = [r["energy_per_token_joules"] for r in group]
            yield dict(
                task=key[0],
                model=key[1],
                precision=key[2],
                gpu=key[3],
                cap=key[4],
                tp=tp,
                spread=max(values) / min(values),
            )


def radius(train, method):
    """Smallest symmetric factor covering at least 90% of equal-publisher mass."""
    counts = defaultdict(int)
    for r in train:
        counts[r["publisher"]] += 1
    mass = Fraction()
    for error, p in sorted(
        (max(r[method], 1 / r[method]), r["publisher"]) for r in train
    ):
        mass += Fraction(1, len(counts) * counts[p])
        if mass >= Fraction(9, 10):
            return error
    raise ValueError("Empty calibration set")


def intervals(rows):
    for task, pub, train, test in i.folds(rows):
        for method in POINTS:
            factor = radius(train, method)
            errors = [max(r[method], 1 / r[method]) for r in test]
            hits = sum(e <= factor for e in errors)
            # Central 90% interval score on log energy, penalty 2 / alpha.
            width = 2 * math.log(factor)
            penalty = statistics.mean(max(0, math.log(e / factor)) for e in errors)
            yield dict(
                task=task,
                held_out=pub,
                method=method,
                calibration_publishers=sorted({r["publisher"] for r in train}),
                calibration_runs=len(train),
                runs=len(test),
                hits=hits,
                coverage=hits / len(test),
                factor=factor,
                width=factor**2,
                log_score=width + 20 * penalty,
            )


def study():
    raw = h.g.measured_rows()
    tasks = sorted({r["task"] for r in raw})
    scores = [
        s for task in tasks for s in h.g.scores(raw, task, ratios, (*STAGES, "blend"))
    ]
    rows = [
        dict(
            task=r["task"],
            publisher=h.a.publisher(r),
            **ratios(
                r, 400 if r["task"] == "lm-arena-chat" else round(r["avg_output_len"])
            ),
        )
        for r in raw
    ]
    bands = list(intervals(rows))
    gates = {}
    for method in POINTS[1:]:
        selected = [s for s in scores if s["method"] == method]
        pooled = [s for s in selected if s["group"] == "all"]
        gates[method] = dict(
            accuracy=all(s["gain"] >= 0.1 for s in pooled),
            bias=all(0.9 <= s["bias"] <= 1.1 for s in pooled),
            families=all(
                s["gain"] >= 0 for s in selected if s["group"] in ("publisher", "model")
            ),
            robustness=all(
                s["gain"] >= 0.1 and 0.9 <= s["bias"] <= 1.1
                for s in selected
                if s["group"] == "omit"
            ),
            independent=None,
        )
    inputs = {
        p: h.a.digest(p) for p in (h.a.INPUTS[0], h.a.INPUTS[2], "token_carbon.py")
    }
    return (
        dict(
            inputs=inputs,
            scores=[s for s in scores if s["method"] in STAGES],
            parallelism=list(spreads(raw)),
        ),
        dict(
            inputs=inputs,
            scores=[s for s in scores if s["method"] in POINTS],
            intervals=bands,
            gates=gates,
            decision="retain legacy",
            publish_intervals=False,
        ),
    )


def point_table(data):
    lines = [
        "| Workload | Method | Runs | Median error | Bias | Gain vs legacy |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in data["scores"]:
        if s["group"] == "all":
            lines.append(
                f"| {s['task']} | {s['method']} | {s['runs']} | {s['median']:.3f}× | {s['bias']:.3f}× | {s['gain']:.1%} |"
            )
    return "\n".join(lines)


def ablation(data):
    lines = [
        """# Phase J. What do recorded serving inputs buy us?

**Knowing mean occupancy changes median error by less than 0.004× on each
workload once routing, context and answer length are supplied.** The richer
inputs still leave large publisher biases. This experiment measures the
limits of this kernel on these runs. It cannot bound the accuracy of other
estimators.

## Matched input changes

Use the Phase H sparse ML.ENERGY v3 runs (leaderboard 2bdd007). Score GPU
joules per output token. Error is median max(predicted/measured,
measured/predicted), bias is geometric predicted/measured and gain is the
relative reduction in median error. Keep reported total and active sizes,
precision and H100/B200 multipliers throughout. Assume 300 uncached input
tokens. No fit uses observed power, latency or throughput.

- Legacy and continuous (75% shared) use the sequence limit as batch,
  400 output tokens for chat and rounded mean output for GPQA.
- Routing replaces continuous routing with the checkpoint's expert count
  and top-k from Gramly. Expert selection frequencies remain modeled.
- Context adds Gramly's model-specific prefill and KV profiles where
  available, retaining profile defaults elsewhere.
- Length also supplies rounded mean output on chat. GPQA already uses it.
- Occupancy then substitutes recorded fractional mean batch for the cap.
- Continuous_observed supplies both recorded means to continuous alone.

These are run averages. They do not reconstruct the distribution of
requests or per-step expert use. The final two settings use information
that may be unavailable before inference.
""",
        point_table(data),
        """
## Residual errors with all recorded inputs

| Workload | Publisher | Runs | Median error | Bias |
|---|---|---:|---:|---:|""",
    ]
    for r in data["scores"]:
        if r["group"] == "publisher" and r["method"] == "occupancy":
            lines.append(
                f"| {r['task']} | {r['name']} | {r['runs']} | {r['median']:.3f}× | {r['bias']:.3f}× |"
            )
    lines.append("""
## What remains hidden

Group runs with identical workload, checkpoint, precision, GPU family and
sequence limit but multiple tensor parallel degrees. Compare maximum to
minimum measured GPU energy per output token within each group.
""")
    for task in sorted({r["task"] for r in data["parallelism"]}):
        values = [r["spread"] for r in data["parallelism"] if r["task"] == task]
        lines.append(
            f"- {task} has {len(values)} such groups. Median spread is {statistics.median(values):.3f}× and maximum spread is {max(values):.3f}×."
        )
    lines.append("""
The routed GPU equation does not take tensor parallel degree as input.
Device count, answer length and occupancy can also vary within these
groups, so this spread does not isolate a causal effect. More tuning on
these runs cannot show whether a correction would transfer.

See phase_j.csv for scores and phase_j.json for scores and matched groups
in research_notes/Closed model sizing. Regenerate both phases offline with
`python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --write`.
Use `--check` to verify.
""")
    return "\n".join(lines)


def decision(data):
    lines = [
        """# Phase K. Sparse fallback and uncertainty decision

**Retain the existing fallback for unknown routing. Do not publish these
intervals as calibrated bounds.** Continuous has the lowest average log
interval score and improves pooled point estimates. Its intervals miss
four of five DeepSeek GPQA observations. The small sample makes the failure
rate uncertain. There is no independent evidence of reliable transfer.

## Point estimates

Repeat the Phase H GPU replay on 250 sparse ML.ENERGY runs with its original
inputs (sequence cap, 300 uncached prompt tokens, 400 chat output tokens or
rounded GPQA mean, recorded sizes, precision and GPU family). The blend is
the equal-weight geometric mean of legacy and 75% continuous predictions.
It needs no publisher label. Phase J's recorded occupancy and known routing
are excluded. Error is median symmetric factor, bias geometric
predicted/measured and gain relative reduction in median error.
""",
        point_table(data),
        """
Apply the Phase G accuracy (at least 10% gain), bias (0.90 to 1.10),
family (no publisher or checkpoint regression) and robustness (accuracy
and bias after each omission) screens. Each must hold on both tasks.

| Method | Accuracy | Bias | Families | Robustness | Independent |
|---|---|---|---|---|---|""",
    ]
    for name, gates in data["gates"].items():
        verdicts = [
            "Unverified" if v is None else "Pass" if v else "Fail"
            for v in gates.values()
        ]
        lines.append(f"| {name} | " + " | ".join(verdicts) + " |")
    lines.append("""
Phase H verified scenario coverage and continuity for continuous. The blend
fails the point screens and inherits legacy jumps, so it did not advance
to scenario testing. Retention is a decision under uncertainty. Legacy
also has substantial bias.

## Exploratory 90% prediction intervals

Within each workload, hold out all runs from one publisher. On the two
remaining publishers, give each publisher half the weight and divide it
equally among its runs. Take the smallest factor F covering at least 90%
of that weight by symmetric error. Test [prediction/F, prediction × F]
on the withheld publisher. Width is upper divided by lower, or F².
This procedure excludes the publisher from radius fitting only. The
estimator and 75% assumption have already seen the benchmark.

| Method | Covered | Run coverage | Mean fold coverage | Median width | Mean log interval score |
|---|---:|---:|---:|---:|---:|""")
    for method in POINTS:
        folds = [r for r in data["intervals"] if r["method"] == method]
        hits = sum(r["hits"] for r in folds)
        n = sum(r["runs"] for r in folds)
        lines.append(
            f"| {method} | {hits}/{n} | {hits / n:.1%} | {statistics.mean(r['coverage'] for r in folds):.1%} | {statistics.median(r['width'] for r in folds):.2f}× | {statistics.mean(r['log_score'] for r in folds):.3f} |"
        )
    lines.append("""
Each fold receives equal weight for mean coverage, median width and mean
score. Lower scores reward narrower intervals and penalise misses. Each
run scores 2 ln F + 20 max(0, ln(error/F)), using its symmetric factor
error. Runs repeat checkpoints. These descriptive rates carry no guarantee
for a new publisher or closed API.

### Continuous intervals by held-out publisher

| Task | Held out | Covered | Coverage | Factor F | Width |
|---|---|---:|---:|---:|---:|""")
    for r in data["intervals"]:
        if r["method"] == "continuous":
            lines.append(
                f"| {r['task']} | {r['held_out']} | {r['hits']}/{r['runs']} | {r['coverage']:.1%} | {r['factor']:.2f}× | {r['width']:.2f}× |"
            )
    lines.append("""
## Stopping decision

Close this benchmark iteration. Keep the current production estimates
and uncertainty descriptions. Reopen with new, independently collected
sparse measurements spanning unseen publishers, matched hardware and
parallelism, synchronized energy windows and completed token counts.
Freeze predictors and interval rules before scoring. The Phase I A100
alignment ranges are unsuitable as exact test labels. These conclusions
concern GPU energy alone, with no validation of server or carbon bounds.

See phase_k.csv for all interval folds and phase_k.json for folds, point
scores and decisions in research_notes/Closed model sizing. Verify with
`python3 scripts/no_network.py -- python3 scripts/sparse_decision.py --check`.
Use `--write` to regenerate.
""")
    return "\n".join(lines)


def artifacts():
    j, k = study()
    for phase, data, md, rows in (
        ("j", j, ablation(j), j["scores"]),
        ("k", k, decision(k), k["intervals"]),
    ):
        yield i.NOTES / TITLES[phase], md
        yield h.f.ROOT / "reports" / TITLES[phase], md
        yield i.NOTES / f"phase_{phase}.json", h.a.serial(data)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in json.loads(h.a.serial(rows)):
            if "calibration_publishers" in row:
                row["calibration_publishers"] = " ".join(row["calibration_publishers"])
            writer.writerow(row)
        yield i.NOTES / f"phase_{phase}.csv", buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, content in artifacts():
        if args.write:
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale {path}")
