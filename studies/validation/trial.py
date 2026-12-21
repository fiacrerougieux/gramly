"""Evaluate loaded-server transfer and compare directly with a metered run."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from scripts.serving_candidate import Case, DEVICES, WORK, baseline, estimate
from scripts.validate_candidate import (
    SNAP,
    references,
    wall_rows,
    score as error_metrics,
)
from studies.server_meter.reconcile import reconcile, require


def factor(scores, coverage):
    """Finite-sample rank on maximum multiplicative errors per configuration."""
    require(0 < coverage < 1, "Invalid target coverage")
    rank = math.ceil((len(scores) + 1) * coverage)
    return sorted(scores)[rank - 1] if rank <= len(scores) else None


def calibration(refs):
    groups = {}
    for case, watts, rate in wall_rows():
        key = case.gpu, case.workload, case.cap_w
        ratio = estimate(case, refs) * rate / watts
        groups[key] = max(groups.get(key, 1), ratio, 1 / ratio)
    return groups


def audit(groups, coverage):
    folds = []
    for key, error in groups.items():
        band = factor([v for k, v in groups.items() if k != key], coverage)
        folds.append(
            dict(
                configuration=key,
                error=error,
                held_out_factor=band,
                covered=None if band is None else error <= band,
            )
        )
    scored = [f["covered"] for f in folds if f["covered"] is not None]
    return dict(
        target=coverage,
        groups=len(groups),
        future_factor=factor(groups.values(), coverage),
        scored=len(scored),
        covered=sum(scored),
        folds=folds,
    )


def family(case):
    # Both Llama generations and sizes stay together, including interactive runs.
    return {"meta-llama": "Llama", "mistralai": "Mixtral"}[
        WORK[case.workload].name.split("/")[0]
    ]


def transfer_refs(case, refs, generation, model_family):
    return [
        ref
        for ref in refs
        if ref.case.mode == case.mode
        and ref.case.gpu != case.gpu
        and (
            not generation
            or DEVICES[ref.case.gpu].generation != DEVICES[case.gpu].generation
        )
        and (
            family(ref.case) != family(case)
            if model_family
            else ref.case.workload == case.workload
        )
    ]


def predictions(case, refs, model_family=False):
    return dict(
        forecast=estimate(case, refs, unseen_workload=model_family),
        compute_only=estimate(
            case, refs, scaling="compute", unseen_workload=model_family
        ),
        default=baseline(case),
    )


def transfer(refs, generation=False, model_family=False):
    """Compare all methods on identical supported rows. Never substitute a fallback."""
    rows = []
    unsupported = []
    for case, watts, rate in wall_rows():
        eligible = transfer_refs(case, refs, generation, model_family)
        if not eligible:
            unsupported.append(asdict(case))
            continue
        measured = watts / rate
        ratios = {
            method: value / measured
            for method, value in predictions(case, eligible, model_family).items()
        }
        rows.append(
            dict(
                case=asdict(case),
                references=len(eligible),
                measured_J_per_token=measured,
                predicted_over_measured=ratios,
            )
        )
    metrics = {}
    if rows:
        for name in rows[0]["predicted_over_measured"]:
            ratios = [r["predicted_over_measured"][name] for r in rows]
            typical, bias, low, worst = error_metrics(ratios)
            metrics[name] = dict(
                typical_factor=typical,
                geometric_bias=bias,
                underestimates=low,
                worst_factor=worst,
                within_2x=sum(0.5 <= v <= 2 for v in ratios),
            )
    return dict(scored=len(rows), unsupported=unsupported, metrics=metrics, rows=rows)


def meter_run(folder):
    config = json.loads((folder / "run.json").read_text())
    require(type(config.get("synthetic")) is bool, "Specify synthetic status")
    require(isinstance(config.get("case"), dict), "Missing benchmark configuration")
    case = Case(**config["case"])
    require(type(case.cap_w) is not bool, "Invalid cap")
    require(config.get("gpus") == 8, "Expected eight GPUs")
    require(config.get("bits") == DEVICES[case.gpu].bits, "Unexpected precision")
    actual = reconcile(folder)
    measured = actual["ac_J_per_successful_output_token"]
    require(
        measured and math.isfinite(measured) and measured > 0,
        "Need positive delivered tokens and AC energy",
    )
    return config, case, actual


def matches_shape(case, actual):
    shape = WORK[case.workload]
    tasks = actual["successful_tasks"]
    return (
        actual["successful_cached_tokens"] == 0
        and actual["successful_prompt_tokens"] == tasks * shape.prompt
        and actual["successful_output_tokens"] == tasks * shape.output
    )


def score(folder):
    config, case, actual = meter_run(folder)
    measured = actual["ac_J_per_successful_output_token"]
    refs = references(json.loads(SNAP.read_text()))
    predicted = predictions(case, refs)
    groups = calibration(refs)
    known = groups.pop((case.gpu, case.workload, case.cap_w), None) is not None
    spread = factor(groups.values(), 0.8)
    shape = WORK[case.workload]
    matches = matches_shape(case, actual)
    ratios = {k: v / measured for k, v in predicted.items()}
    covered = None
    if spread is not None and matches and not actual["synthetic"]:
        covered = 1 / spread <= ratios["forecast"] <= spread
    return dict(
        run_id=config["run_id"],
        case=asdict(case),
        readings=actual,
        assumed_shape=asdict(shape),
        matches_assumed_mean_lengths_and_cache=matches,
        known_configuration=known,
        calibration_pairs=len(groups),
        predicted_J_per_token=predicted,
        predicted_over_measured=ratios,
        factor_80=spread,
        covered=covered,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    commands.add_parser("transfer")
    commands.add_parser("score").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        result = score(args.folder)
    else:
        refs = references(json.loads(SNAP.read_text()))
        if args.command == "transfer":
            result = dict(
                device=transfer(refs),
                generation=transfer(refs, True),
                model_family=transfer(refs, False, True),
                generation_and_model_family=transfer(refs, True, True),
            )
        else:
            groups = calibration(refs)
            result = [audit(groups, level) for level in (0.8, 0.9)]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
