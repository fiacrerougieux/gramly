"""Read-only transfer diagnostics. All errors are in J/output token or natural logs."""

from collections import Counter
from math import exp, log
from statistics import median, mean
from unittest.mock import patch
import json

import token_carbon as tc
from scripts import validate_mlperf_power as full
from scripts import validate_tsinghua as bench, validate_wall as wall


def metrics(rows):
    # Rows are (lower, midpoint, upper, observation).
    errors = [log(m / y) for _, m, _, y in rows]
    widths = [log(h / l) for l, _, h, _ in rows]
    penalty = [10 * max(0, log(l / y), log(y / h)) for l, _, h, y in rows]
    return tuple(
        round(x, 4)
        for x in (
            len(rows),
            median(abs(m - y) for _, m, _, y in rows),
            median(errors),
            exp(median(map(abs, errors))),
            mean(map(abs, errors)),
            mean(l <= y <= h for l, _, h, y in rows),
            median(widths),
            mean(widths) + mean(penalty),
        )
    )


def folds(rows, groups):
    """Leave one label out. Training residuals have one vote per setting."""
    result = []
    for row, label in zip(rows, groups, strict=True):
        train = sorted(
            abs(log(m / y)) for (_, m, _, y), g in zip(rows, groups) if g != label
        )
        q = train[(4 * len(train) - 1) // 5]
        _, m, _, y = row
        result.append((m * exp(-q), m, m * exp(q), y))
    return result


def restrict(kind, chip, model, bits):
    canonical = tc._canonical_ix_model(model)

    def keep(key, r):
        gpu = r["gpu_family"]
        return {
            "baseline": True,
            "exact": gpu == chip,
            "direct": key != canonical or gpu == chip,
            "anchors": key == canonical or gpu == chip,
            "no anchors": key == canonical,
            "analytical": False,
            "hopper": gpu in ("h100", "h200"),
            "other NVIDIA": not gpu.startswith(("h", "mi")),
            "AMD": gpu.startswith("mi"),
            "precision": tc.QUANT_TO_BITS.get(r["precision"]) == bits,
        }[kind]

    return {
        k: dict(v, rows=rows)
        for k, v in tc.INFERENCEX_POWER.items()
        if (rows := [r for r in v["rows"] if keep(k, r)])
    }


def replay(kind):
    data = bench.load()
    rows, methods, labels = [], [], []
    for r in data["rows"]:
        if r["active_b"] is None:
            continue
        with patch.object(
            tc, "INFERENCEX_POWER", restrict(kind, "h100", r["id"], r["bits"])
        ):
            p = bench.predict(r, data["_meta"])
        rows.append((p["low"], p["mid"], p["high"], r["steady_j"]))
        methods.append((p["method"], p["source"]))
        labels.append(r["id"])
    return rows, methods, labels


def wall_rows():
    for r in json.loads(wall.SNAP.read_text()):
        seconds = (
            wall.timestamp(r["power_end"]) - wall.timestamp(r["power_begin"])
        ).total_seconds()
        y = r["mean_w"] / r["tokens_s"]
        print(
            r["gpu"],
            r["model"],
            r["scenario"],
            round(seconds, 3),
            round(seconds * r["mean_w"] / 1e6, 4),
            round(wall.node_power(r, True) / r["mean_w"], 4),
        )
        yield (*wall.predict(r), y)


def exclusions():
    runs = [r for r in full.load() if r["workload"] in full.WORK]
    rows = [(*full.band(r), full.measured_j(r)) for r in runs]
    print("extended AC", metrics(rows))
    for key in ("submitter", "system", "gpu", "workload", "scenario"):
        groups = [r[key] for r in runs]
        factors = [
            metrics([row for row, g in zip(rows, groups) if g != x])[3]
            for x in sorted(set(groups))
        ]
        print(
            key,
            len(set(groups)),
            min(factors),
            max(factors),
            metrics(folds(rows, groups)),
        )


if __name__ == "__main__":
    exclusions()
    ratio = tc.IT_TO_GPU_RATIO
    with patch.object(tc, "IT_TO_GPU_RATIO_BAND", (ratio, ratio, ratio)):
        print(
            "GPU fixed conversion",
            metrics(replay("baseline")[0]),
            metrics(replay("exact")[0]),
        )
    base, methods, labels = replay("baseline")
    for k in (
        "baseline",
        "exact",
        "direct",
        "anchors",
        "no anchors",
        "analytical",
        "hopper",
        "other NVIDIA",
        "AMD",
        "precision",
    ):
        rows, paths, _ = replay(k)
        print(
            k, metrics(rows), Counter((a, b) for a, b in zip(methods, paths) if a != b)
        )
        if k in ("baseline", "exact"):
            print("held model", metrics(folds(rows, labels)))
            print(
                "worst model",
                max(
                    metrics([r for r, g in zip(rows, labels) if g == label])[3]
                    for label in set(labels)
                ),
            )
    exact = replay("exact")[0]
    print("changed", sorted({g for g, a, b in zip(labels, base, exact) if a != b}))
    print("wall", metrics(list(wall_rows())))
