"""Offline ridge correction to the eight-GPU analytical throughput model."""

from dataclasses import dataclass
import math
from statistics import median

from scripts.serving_candidate import Case, DEVICES, WORK, ideal_rate, node_watts

PENALTY = 1.0


def gpu(case):
    return case.gpu.split("_")[0]


def family(case):
    return case.workload.split("-")[0].rstrip("0123456789.")


def features(case):
    """Fixed units keep scaling independent of the evaluation fold."""
    d, w = DEVICES[case.gpu], WORK[case.workload]
    return (
        1.0,
        math.log(d.peak_tflops / 2000),
        math.log(d.bw_gbs / 3350),
        math.log(d.bits / 8),
        math.log(w.active / 70),
        math.log(w.total / w.active),
        math.log(w.prompt / w.output),
        math.log(w.batch / 256),
        float(case.mode == "Server"),
    )


@dataclass(frozen=True)
class Hybrid:
    coefficients: tuple[float, ...]

    def rate(self, case: Case):
        adjustment = math.fsum(
            a * b for a, b in zip(self.coefficients, features(case), strict=True)
        )
        return ideal_rate(case) * math.exp(adjustment)

    def joules_per_token(self, case: Case):
        return node_watts(case) / self.rate(case)


def fit(refs):
    """One log-efficiency response per hardware/workload/mode cell."""
    cells = {}
    for r in refs:
        if not r.vendor.strip() or r.case.cap_w is not None:
            raise ValueError("Expected named vendors and uncapped reference runs")
        vendors = cells.setdefault(r.case, {})
        vendors.setdefault(r.vendor, []).append(
            math.log(r.tokens_s / ideal_rate(r.case))
        )
    if not cells:
        raise ValueError("No training references")
    rows = [
        (*features(c), median(median(v) for v in vendors.values()))
        for c, vendors in cells.items()
    ]
    n = len(rows[0]) - 1
    # Augmented normal equations. Positive ridge on all slopes and at least
    # one row make the left block positive definite even for one-chip folds.
    matrix = [
        [
            math.fsum(row[i] * row[j] for row in rows)
            + (PENALTY if i == j and i else 0)
            for j in range(n + 1)
        ]
        for i in range(n)
    ]
    for i, pivot in enumerate(matrix):
        scale = pivot[i]
        pivot[:] = [v / scale for v in pivot]
        for j, row in enumerate(matrix):
            if i != j:
                row[:] = [v - row[i] * p for v, p in zip(row, pivot)]
    return Hybrid(tuple(row[-1] for row in matrix))
