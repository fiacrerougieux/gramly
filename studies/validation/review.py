"""Offline candidate screens. No result authorizes production promotion."""

import argparse
import json
from pathlib import Path

from studies.validation.comparison import benchmark, decisions, pinned_runs, recommends
from studies.validation.trial import SNAP, matches_shape, meter_run, references, require


def meter_runs(folders):
    runs = {}
    ids = set()
    for folder in folders:
        config, case, actual = meter_run(folder)
        require(not actual["synthetic"], "Synthetic run")
        require(matches_shape(case, actual), "Unexpected workload or cache counts")
        require(config["run_id"] not in ids, "Duplicate run ID")
        require(case not in runs, "Duplicate case")
        ids.add(config["run_id"])
        runs[case] = actual["ac_J_per_successful_output_token"]
    return runs


def routing(rows, threshold):
    selected = decisions(rows, "forecast", threshold)
    baseline = decisions(rows, "default", 1)
    common = [
        row
        for row in rows
        if row["values"]["default"] != 1
        and recommends(row["values"]["forecast"], threshold)
    ]
    candidate = decisions(common, "forecast", threshold)
    default = decisions(common, "default", 1)
    return dict(
        forecast=selected,
        default=baseline,
        common_forecast=candidate,
        common_default=default,
        passes_screen=(
            len(common) == baseline["selected"]
            and candidate["worse"] <= default["worse"]
            and candidate["mean_excess"] <= default["mean_excess"]
        )
        if common
        else None,
    )


def review(result):
    screens = {}
    for section, scores in result.items():
        metrics = scores["metrics"]
        screens[section] = (
            metrics["forecast"]["typical_factor"] < metrics["default"]["typical_factor"]
            if metrics
            else None
        )
    rows = result["systems"]["rows"]
    outside = [
        row
        for row in rows
        if not any(
            row[key]["gpu"] == "b200" and row[key]["workload"] == "llama2-70b"
            for key in ("a", "b")
        )
    ]
    return dict(
        lower_error_than_default=screens,
        routing=routing(rows, 1),
        routing_125=routing(rows, 1.25),
        outside_b200_llama2_125=routing(outside, 1.25),
        benchmark=result,
    )


def evaluate(folders):
    runs = meter_runs(folders) if folders else pinned_runs()
    refs = references(json.loads(SNAP.read_text()))
    folds = {}
    for name, generation, family in (
        ("gpu", False, False),
        ("generation", True, False),
        ("gpu_and_family", False, True),
        ("generation_and_family", True, True),
    ):
        folds[name] = review(
            benchmark(refs, runs=runs, generation=generation, model_family=family)
        )
    return dict(
        evidence="meter_exports_unverified" if folders else "retrospective",
        folds=folds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", nargs="*", type=Path, help="Private meter run folders"
    )
    print(json.dumps(evaluate(parser.parse_args().folders), indent=2, allow_nan=False))
