"""Research only. Forecast generated tokens/s from configured serving limits."""

import math
from statistics import mean, median

import token_carbon as tc
from scripts.serving_candidate import DEVICES


def positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive value")
    return value


def rate_at_limit(anchor_rate, limit, knee, *, anchor_limit=8):
    """Shared step overhead plus constant per-sequence time, under backlog.

    At the knee throughput reaches half the asymptotic rate. The anchor must
    use the same hardware, checkpoint, task, precision and parallel layout.
    """
    return (
        positive(anchor_rate)
        * (1 + positive(knee) / positive(anchor_limit))
        / (1 + knee / positive(limit))
    )


def fit_knee(sweeps):
    """Minimise mean absolute log error with equal weight per sweep."""
    panels = list(sweeps)
    if not panels or any(8 not in p or len(p) < 2 for p in panels):
        raise ValueError("Need calibration at eight and at least one other limit")

    def loss(k):
        return mean(
            mean(
                abs(math.log(rate_at_limit(p[8], b, k) / positive(y)))
                for b, y in p.items()
                if b != 8
            )
            for p in panels
        )

    return min((2 ** (i / 4) for i in range(49)), key=loss)


def cap_factor(case):
    """Sensitivity assumption of proportional speed below normal board draw."""
    if case.cap_w is None:
        return 1.0
    normal = DEVICES[case.gpu].tdp * tc.GPU_LOAD_FRACTION_BAND[1]
    return min(1.0, case.cap_w / normal)


def median_gains(sweeps):
    """Relative to an eight-sequence anchor, one vote per available sweep."""
    panels = list(sweeps)
    if not panels or any(8 not in p or len(p) < 2 for p in panels):
        raise ValueError("Incomplete sweep")
    return {
        positive(b): median(positive(p[b]) / positive(p[8]) for p in panels if b in p)
        for b in sorted(set().union(*panels))
    }


def transfer_rate(anchor_rate, limit, gains):
    """Use the closest observed log limit, preferring the smaller on ties."""
    positive(limit)
    nearest = min(gains, key=lambda b: (abs(math.log(b / limit)), b))
    return positive(anchor_rate) * positive(gains[nearest])
