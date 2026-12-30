"""Offline allocation study. All energies in joules."""

import json
from collections import Counter
from itertools import combinations, product
from scripts.validate_light_load import DATA, usable
from hashlib import sha256
from math import isclose, isfinite

RULES = ["equal", "tokens", "weighted", "overlap", "attention", "reserved"]


def split(total, weights, held=0):
    if (
        not all(isfinite(x) and x >= 0 for x in [total, held, *weights.values()])
        or held > total
    ):
        raise ValueError("invalid budget")
    norm = sum(weights.values())
    shares = {k: (total - held) * w / norm if norm else 0 for k, w in weights.items()}
    rest = held if norm else total
    if not isclose(sum(shares.values()) + rest, total, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError("unbalanced")
    return shares, rest


def example(side, background, retry, share, idle):
    # Constant active power across 0..8. Empty 8..10.
    end, other, budget = (8, 4, 10000) if side == "A" else (4, 8, 12000)
    rows = [
        ("target", int(retry), end, 100, 100, 1),
        ("other", 0, other, background, 100, 2),
    ]
    if retry:
        rows.append(("target", 0, 1, 100, 10, 1))
    times = sorted({t for _, a, b, *_ in rows for t in (a, b)})
    weights = {k: Counter() for k in RULES}
    for task, a, b, p, d, slots in rows:
        duration = sum(
            (y - x) / sum(start <= x < r for _, start, r, *_ in rows)
            for x, y in zip(times, times[1:])
            if a <= x < b
        )
        n = p + d
        for k, w in zip(
            RULES,
            [1, n, p + 4 * d, duration, n * (n + 1) // 2, slots * (b - a)],
            strict=True,
        ):
            weights[k][task] += w
    return {
        k: dict(meter=budget, unassigned=u, **s)
        for k, v in weights.items()
        for s, u in [split(budget, v, 0 if share else idle)]
    }


def compare(a, b):
    return "A" if 1.01 * a < 0.99 * b else "B" if 1.01 * b < 0.99 * a else "tie"


def scenario(mix, retry, share, idle):
    a, b = [example(side, p, retry, share, idle) for side, p in zip("AB", mix)]
    wins = {k: compare(a[k]["target"], b[k]["target"]) for k in RULES}
    flips = [
        pair for pair in combinations(RULES, 2) if {wins[k] for k in pair} == {"A", "B"}
    ]
    return dict(
        background=mix,
        retry=retry,
        share_idle=share,
        idle_J=idle,
        A=a,
        B=b,
        lower=wins,
        reversals=flips,
        pairs=len(RULES) * (len(RULES) - 1) // 2,
        ties=list(wins.values()).count("tie"),
        robust=len(set(wins.values())) == 1 and "tie" not in wins.values(),
    )


def observed():
    raw = DATA.read_bytes().replace(b"\r\n", b"\n")
    if (
        sha256(raw).hexdigest()
        != "51a052129e6ae1fd14c79ff014354fc8d183deec410f7edbc8a9243d8013c7c3"
    ):
        raise ValueError("changed input")
    hours = usable(json.loads(raw))
    if len({h["hour_utc"] for h in hours}) != len(hours):
        raise ValueError("duplicate hour")
    energy = sum(h["server_w"] * 3600 for h in hours)
    results = {}
    for factor in [1, 4]:
        assigned = Counter()
        weights = Counter()
        empty = 0
        for h in hours:
            w = {k: p + factor * d for k, (p, d) in h["tokens"].items()}
            s, u = split(h["server_w"] * 3600, w)
            assigned.update(s)
            weights.update(w)
            empty += u
        for pool in [False, True]:
            extra, held = split(empty, weights if pool else {})
            by_model = assigned + Counter(extra)
            if not isclose(sum(by_model.values()) + held, energy, rel_tol=1e-12):
                raise ValueError("bad aggregate")
            results[f"decode{factor}_pool{pool}"] = dict(
                model_J=by_model, unassigned_J=held
            )
    out = sum(d for h in hours for _, d in h["tokens"].values())
    return dict(
        hours=len(hours),
        empty_hours=sum(not h["tokens"] for h in hours),
        total_J=energy,
        empty_J=empty,
        output_tokens=out,
        empty_fraction=empty / energy,
        pooled_J_per_output=energy / out if out else None,
        occupied_J_per_output=(energy - empty) / out if out else None,
        allocations=results,
        eligible_service_pairs=0,
        reversal_rate=None,
        decision="abstain",
    )


def replay():
    cases = [
        scenario(*args)
        for args in product(
            [(100, 100), (900, 900), (900, 100), (100, 900)],
            [False, True],
            [True, False],
            [1000, 1500],
        )
    ]
    return dict(synthetic=cases, orfeo=observed())


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
