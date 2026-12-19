"""Compare prompt-reuse assumptions on Saturday and Sunday, holding out both days."""

from collections import defaultdict
from math import fsum
from statistics import median


def weighted(rows):
    return sum(r.cached for r in rows) / sum(r.prompt for r in rows)


def evaluate(rows):
    scores = []
    for population in ("observed", "complete"):
        study = [
            r for r in rows if r.prompt > 0 and (population == "observed" or r.complete)
        ]
        train = [r for r in study if r.day <= "2026-06-05"]
        test = [r for r in study if r.day > "2026-06-05"]
        if not train or not test:
            continue
        ref = weighted(train)
        bins = defaultdict(list)
        for r in train:
            bins[r.group].append(r)
        lookup = {key: weighted(group) for key, group in bins.items()}
        for method, constant in [
            ("50%", 0.50),
            ("90%", 0.90),
            ("weekday", ref),
            ("call_group", None),
        ]:
            errs = []
            rel = []
            for r in test:
                pred = constant if constant is not None else lookup.get(r.group, ref)
                error = r.cached - r.prompt * pred
                errs.append(error)
                rel.append(abs(error / r.prompt))
            actual = sum(r.prompt - r.cached for r in test)
            scores.append(
                dict(
                    population=population,
                    method=method,
                    train_n=len(train),
                    test_n=len(test),
                    fitted_share=constant,
                    actual_weekend_cache=weighted(test),
                    actual_uncached=actual,
                    predicted_uncached=actual + fsum(errs),
                    signed_error=fsum(errs) / actual,
                    sum_absolute_error_over_actual=fsum(map(abs, errs)) / actual,
                    session_mae=fsum(rel) / len(test),
                    median_absolute_share_error=median(rel),
                )
            )
    return scores
