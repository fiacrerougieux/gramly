"""Retrospective Phase B experiments on the frozen v1 publisher splits."""

import argparse
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import architecture_study as arch
from scripts import validate_model as vm
import token_carbon as tc

REPORT = arch.ROOT / "reports/Batch scaling.md"
MODES = ("fixed", "hardware", "precision", "both")


def dense_row(r):
    return dict(
        p=r["total_params_b"],
        bpp=vm.BPP[r["precision"]],
        gpu=r["gpu_model"].lower(),
        batch=r["max_num_seqs"],
    )


def design(r, mode, dense):
    # Dense residuals use the original fold fit as an offset.
    x = [1.0] if dense else arch.features(r, "B")
    batch = math.log(r["max_num_seqs"] / 64)
    if mode in ("hardware", "both"):
        x.append(batch * (r["gpu_model"] == "B200"))
    if mode in ("precision", "both"):
        x.append(batch * (r["precision"] == "fp8"))
    return x


def fit(train, mode, dense=False, timing=False):
    if timing and mode == "bound":
        return lambda r: tc._pred_duration_s(
            r["active_params_b"], 1, 0, 0, 16, tc.DEFAULT_L_STAR
        )
    if dense:
        data = [
            dict(dense_row(r), measured=r["energy_per_token_joules"]) for r in train
        ]
        params = vm._fit_grouped(data, data, False)

        def offset(r):
            row = dense_row(r)
            return vm._base_j(row, params) * params["hardware"][row["gpu"]]

        if mode == "fixed":
            return offset
    else:

        def offset(r):
            return 1.0

    def target(r):
        return r["median_itl_ms"] / 1000 if timing else r["energy_per_token_joules"]

    beta = arch.ridge(
        [design(r, mode, dense) for r in train],
        [math.log(target(r) / offset(r)) for r in train],
    )
    return lambda r: (
        offset(r)
        * math.exp(
            sum(a * b for a, b in zip(beta, design(r, mode, dense), strict=True))
        )
    )


def decisions(rows, pred, axis):
    pairs = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        key = tuple(
            r[k]
            for k in (
                "openrouter_id",
                "num_gpus",
                "max_num_seqs",
                "precision",
                "gpu_model",
            )
            if k != axis
        )
        pairs[key][r[axis]].append(i)
    costs = []
    for sides in pairs.values():
        if len(sides) != 2:
            continue
        (a, x), (b, y) = [
            (
                st.mean(pred[i] for i in ids),
                st.mean(rows[i]["energy_per_token_joules"] for i in ids),
            )
            for ids in sides.values()
        ]
        chosen = x if a < b else y if b < a else (x + y) / 2
        costs.append(chosen - min(x, y))
    return dict(n=len(costs), regret=st.mean(costs) if costs else None)


def embodied_g(seconds, occupancy, inventory_kg, lifetime_s=tc.LIFETIME_S):
    """Allocate shared deployment inventory over concurrent requests at unit idle uplift."""
    if (
        not all(
            math.isfinite(x) for x in (seconds, occupancy, inventory_kg, lifetime_s)
        )
        or min(seconds, inventory_kg) < 0
        or min(occupancy, lifetime_s) <= 0
    ):
        raise ValueError("Invalid allocation inputs")
    return seconds / occupancy * inventory_kg * 1000 / lifetime_s


def evaluate(rows, mode, dense=False, timing=False):
    groups = sorted(set(map(arch.publisher, rows)))
    folds, pred, ratios, widths = {}, {}, [], []
    for held in groups:
        train = [r for r in rows if arch.publisher(r) != held]
        model = fit(train, mode, dense, timing)
        errors = []
        if not timing:
            for inner in groups:
                if inner == held:
                    continue
                sub = fit([r for r in train if arch.publisher(r) != inner], mode, dense)
                errors.extend(
                    abs(math.log(sub(r) / r["energy_per_token_joules"]))
                    for r in train
                    if arch.publisher(r) == inner
                )
            radius = sorted(errors)[math.ceil(0.9 * len(errors)) - 1]
        values = []
        for i, r in enumerate(rows):
            if arch.publisher(r) != held:
                continue
            pred[i] = model(r)
            if timing:
                # Both sides share the same device inventory, lifetime and output length.
                value = embodied_g(pred[i], r["max_num_seqs"], 1) / embodied_g(
                    r["median_itl_ms"] * 0.001, r["avg_batch_size"], 1
                )
            else:
                value = pred[i] / r["energy_per_token_joules"]
                widths.append(radius)
            values.append(value)
        folds[held] = vm._group_metrics(values)
        ratios.extend(values)
    result = dict(
        **vm._group_metrics(ratios),
        folds=folds,
        worst=max(f["median_factor"] for f in folds.values()),
    )
    if not timing:
        result["by_architecture"] = {
            name: vm._group_metrics(
                [
                    pred[i] / r["energy_per_token_joules"]
                    for i, r in enumerate(rows)
                    if r["is_dense"] == flag
                ]
            )
            for name, flag in (("dense", True), ("moe", False))
        }
        result.update(
            width=math.exp(2 * st.mean(widths)),
            hits=sum(
                abs(math.log(v)) <= w for v, w in zip(ratios, widths, strict=True)
            ),
            hardware=decisions(rows, pred, "gpu_model"),
            precision=decisions(rows, pred, "precision"),
        )
    return result


def transfer(rows, mode, device):
    """Withhold the target publisher and the entire target device simultaneously."""
    ratios = []
    for held in sorted(set(map(arch.publisher, rows))):
        train = [
            r for r in rows if arch.publisher(r) != held and r["gpu_model"] != device
        ]
        # With only one GPU in training, omit all device columns. No device contrast is identifiable.
        train = [dict(r, gpu_model="H100") for r in train]
        model = fit(train, mode)
        ratios.extend(
            model(dict(r, gpu_model="H100")) / r["energy_per_token_joules"]
            for r in rows
            if arch.publisher(r) == held and r["gpu_model"] == device
        )
    return vm._group_metrics(ratios)


def attribute(total, bits, batch, prompt, output, cached=0):
    """Relabel the folded linear part of dense GPU Wh without changing the request total."""
    if total < tc.DENSE_MIN_PARAMS_B or min(prompt, output, cached) < 0 or batch <= 0:
        raise ValueError(
            "Expected a dense fit, positive batch and nonnegative token counts"
        )
    e = tc.energy(
        total,
        total,
        output,
        0,
        quant_bits=bits,
        batch=batch,
        uncached_in_tokens=prompt,
        cached_in_tokens=cached,
    )
    folded = min(prompt, tc.MLENERGY_FOLDED_IN_PER_OUT * output)
    shift = min(
        e.decode_wh,
        folded * tc.PREFILL_WH_PER_B_ACTIVE_BF16 * total * (1 if bits >= 16 else 0.5),
    )
    return dict(
        total=e.gpu_wh,
        original=e.prefill_wh,
        prefill=e.prefill_wh + shift,
        decode=e.decode_wh - shift,
        cache=e.cache_read_wh,
    )


def study():
    frozen = arch.load(arch.BASE)
    arch.compare(arch.snapshot(), frozen)
    rows = arch.eligible(arch.load(arch.INPUTS[0])["rows"])
    dense = [r for r in rows if r["is_dense"]]
    results = {
        name: {
            m: evaluate(sample, m, name == "dense")
            for m in (("fixed", "offset", *MODES[1:]) if name == "dense" else MODES)
        }
        for name, sample in (("dense", dense), ("pooled", rows))
    }
    base = frozen["grouped"]["dense"]
    for m, r in results["dense"].items():
        r["delta"] = round(r["median_factor"], 10) - base["median_factor"]
    if any(
        not math.isclose(results["dense"]["fixed"][k], base[k], abs_tol=1e-9)
        for k in ("median_factor", "bias", "width", "hits", "n")
    ):
        raise ValueError("Dense control no longer reproduces v1")
    results["timing"] = {
        m: evaluate(rows, m, timing=True) for m in ("bound", "fixed", "both")
    }
    results["transfer"] = {
        d: {m: transfer(rows, m, d) for m in ("fixed", "precision")}
        for d in ("H100", "B200")
    }
    results["allocation"] = {
        str(p): attribute(70, 16, 64, p, 400) for p in (0, 150, 300, 3000)
    }
    return results


def markdown(s):
    lines = [
        """# Does batch change hardware and precision scaling?

**Retain current production coefficients.** The small dense gain comes partly from fitting an intercept. Adding both interactions worsens dense bias, worst publisher and coverage versus v1. The pooled model lowers hardware regret, but precision regret is unchanged and precision transfer worsens on both unseen devices.

Reproduce with `python3 scripts/no_network.py -- python3 scripts/batch_study.py --check`. Use `--json` for fold results or `--write` to rebuild this page.

## Dense GPU energy

The [v1 benchmark](../research/benchmarks/architecture-v1.json) pins inputs and publisher splits. These are retrospective ML.ENERGY chat runs. Each outer fold holds out one publisher across all batches and devices. Inner publisher holdouts set the nearest-rank 90th percentile absolute log error. Factor is median max(predicted/measured, measured/predicted), bias the geometric predicted/measured ratio, worst the largest publisher median and width the geometric upper/lower ratio. Rows within a publisher are correlated.

Fixed replays the 174-run dense control across three publishers. Offset fits the mean log residual on training data. Hardware and precision add a slope on ln(configured batch / 64) for B200 or FP8 respectively, both includes the two slopes. All residual fits have a free intercept and unit ridge penalty on slopes. Delta compares median factor to frozen v1.

| Fit | Factor | Delta | Bias | Worst | Coverage | Width | GPU regret J/out |
|---|---:|---:|---:|---:|---:|---:|---:|"""
    ]
    for name, r in s["dense"].items():
        lines.append(
            f"| {name} | {r['median_factor']:.4f} | {r['delta']:+.4f} | {r['bias']:.3f} | {r['worst']:.3f} | {r['hits']}/{r['n']} | {r['width']:.2f} | {r['hardware']['regret']:.5f} |"
        )
    lines.append("""
All 15 dense FP8 rows are Llama 3.1 405B. When Meta is held out the FP8 slope has no training support. No dense pair isolates precision. The 30 matched GPU choices give no regret improvement.

## Dense and sparse GPU energy

Fixed here is [masking model B](Architecture%20masking.md) with both parameter counts and deployment inputs. Add the same interaction terms directly to its log-energy regression. All 299 runs use four publisher folds. With both interactions, the pooled median improves even though both subgroup medians worsen. A pooled median depends on the full error distribution in each subgroup. The 125 sparse runs are ML.ENERGY, separate from the frozen InferenceX study whose assumed batch is constant.

| Fit | Factor | Dense | Sparse | Bias | Worst | Coverage | Width | GPU regret | Precision regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for name, r in s["pooled"].items():
        a = r["by_architecture"]
        lines.append(
            f"| {name} | {r['median_factor']:.4f} | {a['dense']['median_factor']:.4f} | {a['moe']['median_factor']:.4f} | {r['bias']:.3f} | {r['worst']:.3f} | {r['hits']}/{r['n']} | {r['width']:.2f} | {r['hardware']['regret']:.5f} | {r['precision']['regret']:.5f} |"
        )
    lines.append("""
Regret averages excess measured GPU J/output token after choosing the lower prediction, splitting ties equally. Average repeats within model ID, GPU count, configured batch, precision and GPU type, then vary one axis. The 41 GPU pairs and eight precision pairs test local choices only. All precision pairs use Qwen3 235B A22B. Checkpoint variants may differ in quality. Engine, latency constraints and complete routing outcomes remain untested.

### Simultaneous device and publisher holdout

Fit on the other GPU and other publishers only. Suppress device indicators for both training and inference, so hardware slopes cannot contribute. This stress test measures transfer of the precision slope without any learned device contrast.

| Unseen GPU | Runs | Fixed factor | Precision factor |
|---|---:|---:|---:|""")
    for device, r in s["transfer"].items():
        lines.append(
            f"| {device} | {r['fixed']['n']} | {r['fixed']['median_factor']:.4f} | {r['precision']['median_factor']:.4f} |"
        )
    lines.append("""
## Dense prefill allocation

For a 70B BF16 scenario at batch 64 with 400 outputs, move linear compute for min(uncached input, 0.75 × outputs) from decode to prefill, capped at available decode Wh. Retain the existing quadratic term and cache charge. This conserves GPU Wh for every request. The split depends on the assumed folded prompt share and lacks phase-resolved measurements.

| Input | Original prefill Wh | Revised prefill Wh | Revised decode Wh | Total Wh |
|---|---:|---:|---:|---:|""")
    for prompt, r in s["allocation"].items():
        lines.append(
            f"| {prompt} | {r['original']:.6f} | {r['prefill']:.6f} | {r['decode']:.6f} | {r['total']:.6f} |"
        )
    lines.append("""
## Batch-aware embodied allocation

Allocate inventory grams × decode seconds / (concurrency × lifetime seconds). Compare predicted inter-token seconds divided by configured batch with median inter-token seconds divided by observed mean batch. Inventory and lifetime cancel. The bound uses the existing conservative duration function for one output and no prompt. Fixed and both fit log inter-token seconds using the pooled feature sets and publisher splits above. Observed occupancy and timing enter evaluation, with timing also serving as a training target.

| Duration model | Runs | Factor | Bias | Worst |
|---|---:|---:|---:|---:|""")
    for name, r in s["timing"].items():
        lines.append(
            f"| {name} | {r['n']} | {r['median_factor']:.3f} | {r['bias']:.3f} | {r['worst']:.3f} |"
        )
    lines.append("""
The simple batch-aware fit merits a controlled trial. The bound serves a conservative purpose. These proxy ratios cannot validate full request duration or embodied emissions. Median latency divided by mean occupancy can differ from inverse aggregate throughput. Next measure completed tokens, occupied device time and separate phase energy on new publishers with matched BF16 and FP8 deployments before considering promotion.
""")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    for flag in ("check", "write", "json"):
        args.add_argument("--" + flag, action="store_true")
    options = parser.parse_args()
    results = study()
    report = markdown(results)
    if options.check:
        if REPORT.read_text(encoding="utf-8") != report:
            raise SystemExit(
                "Batch scaling report differs. Review before using --write."
            )
    elif options.write:
        REPORT.write_text(report, encoding="utf-8")
    else:
        print(arch.serial(results) if options.json else report, end="")


if __name__ == "__main__":
    main()
