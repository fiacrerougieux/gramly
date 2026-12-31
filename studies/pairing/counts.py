"""Local aggregate export after eligibility review. No file IO or identifiers returned."""

import math
from studies.server_meter.reconcile import require


def count_pairs(left, right, left_j, right_j, expected, relative_bound=0):
    """One positive elapsed time per accepted query, no failures or retries.

    Inputs are mappings keyed by the same locally assigned workload occurrence.
    The caller must verify window completeness, identity and service equivalence.
    """
    require(
        type(expected) is int
        and expected > 0
        and len(left) == len(right) == expected
        and left.keys() == right.keys()
        and all(isinstance(k, str) and k.strip() for k in left),
        "incomplete occurrence match",
    )

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    require(
        positive(left_j)
        and positive(right_j)
        and all(positive(x) for side in (left, right) for x in side.values()),
        "invalid measurement",
    )
    require(
        type(relative_bound) in (int, float) and 0 <= relative_bound < 1, "error bound"
    )
    low, high = 1 - relative_bound, 1 + relative_bound

    def order(a, b):
        return int(a * low > b * high) - int(a * high < b * low)

    base = order(left_j, right_j)
    lsum, rsum = math.fsum(left.values()), math.fsum(right.values())
    result = dict(queries=expected, reversals=0, agreements=0, ties=0)
    for key in left:
        sign = base * order(left_j * (left[key] / lsum), right_j * (right[key] / rsum))
        result["ties" if not sign else "agreements" if sign > 0 else "reversals"] += 1
    strict = result["reversals"] + result["agreements"]
    return dict(
        result, strict=strict, rate=result["reversals"] / strict if strict else None
    )
