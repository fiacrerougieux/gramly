#!/usr/bin/env python3
"""Write docs/factors/v1.json: electricity per request, for tools that already count tokens.

    python3 scripts/build_factors.py            # rewrite the file
    python3 scripts/build_factors.py --check    # fail if it is stale

A flat figure per token is wrong: longer prompts cost more per token, for input and for output. Each model has
five coefficients fitted to Gramly's own estimate over a grid of request sizes, and the largest fitting error.
Wh only: no grid, price or location data, so none of those licences apply. See DATA_LICENSES.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import report  # noqa: E402
import token_carbon as tc  # noqa: E402

OUT = ROOT / "docs" / "factors" / "v1.json"
PROMPTS = (500, 2_000, 10_000, 30_000, 60_000, 100_000, 150_000, 200_000)
CACHED = (0.0, 0.5, 0.9)
OUTPUTS = (100, 500, 2_000)
AT = "2026-12-31T00:00:00Z"
TERMS = ("fresh", "fresh_context", "cached", "output", "output_context")
PRICE_TIERS = ("flagship", "mid", "small")


def terms(prompt: float, cached: float, output: float) -> list[float]:
    """What each coefficient multiplies. Token counts are in thousands."""
    p, c, o = prompt / 1000, cached / 1000, output / 1000
    return [p - c, p * p - c * c, c, o, o * p]


def solve(rows: list[list[float]], target: list[float]) -> list[float]:
    """Least squares by normal equations, keeping every coefficient at zero or above."""
    active = list(range(len(rows[0])))
    while True:
        a = [[sum(r[i] * r[j] for r in rows) for j in active] + [sum(r[i] * y for r, y in zip(rows, target))]
             for i in active]
        for i in range(len(a)):
            pivot = max(range(i, len(a)), key=lambda k: abs(a[k][i]))
            a[i], a[pivot] = a[pivot], a[i]
            a[i] = [x / a[i][i] for x in a[i]]
            for k in range(len(a)):
                if k != i:
                    a[k] = [x - a[k][i] * y for x, y in zip(a[k], a[i])]
        found = dict(zip(active, (row[-1] for row in a)))
        if all(v >= 0 for v in found.values()):
            return [found.get(i, 0.0) for i in range(len(rows[0]))]
        active.remove(min(found, key=lambda i: found[i]))


def estimate(model: str, prompt: int, cached: int, output: int, tier: str | None = None) -> tuple[float, float, float]:
    call = report.ui.Call(call_id="factor", agent="sdk", model_raw=model, model=model, provider=None, created_at=AT,
                          tokens_prompt=prompt, tokens_cached=cached, tokens_out=output)
    e = report.estimate_call(call, {"tier": tier} if tier else None)
    if "err" in e:
        raise ValueError(f"{model}: {e['err']}")
    return e["wh_lo"], e["wh_mid"], e["wh_hi"]


def sig(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


def fit(model: str, tier: str | None = None) -> dict:
    grid = [(p, round(p * share), o) for p in PROMPTS for share in CACHED for o in OUTPUTS]
    known = [estimate(model, *g, tier) for g in grid]
    rows = [terms(*g) for g in grid]
    # Weight by 1/estimate, so that small requests count as much as large ones.
    coefficients = [sig(x) for x in solve([[x / k[1] for x in r] for r, k in zip(rows, known)], [1.0] * len(rows))]
    ratios = [sum(x * y for x, y in zip(r, coefficients)) / k[1] for r, k in zip(rows, known)]
    return {
        "wh": dict(zip(TERMS, coefficients)),
        "range": [sig(min(k[0] / k[1] for k in known), 2), sig(max(k[2] / k[1] for k in known), 2)],
        "fit_error_pct": math.ceil(100 * max(abs(r - 1) for r in ratios)),
    }


def models() -> list[str]:
    """Models with a published size, and closed models that have their own size row."""
    ids = set(tc.MODELS) | {m for m in report.PRICES["models"]
                           if report.is_published(m) or report.size_tier(m, AT) not in PRICE_TIERS}
    return sorted(m for m in ids if not tc.unsupported_workload(m, None, None))


def build() -> dict:
    listed = {}
    for m in models():
        listed[m] = {"size": "published" if report.is_published(m) else "assumed", **fit(m)}
    loads = [x / tc.IDLE_OVERHEAD_MID for _, _, lo, hi, _ in tc.LOAD_SCENARIOS for x in (lo, hi)]
    return {
        "schema": 1,
        "gramly": tc.__version__,
        "about": "Electricity per LLM request, in Wh, with cooling and other facility overhead. "
                 "Estimates, not readings. Not for formal emissions reporting.",
        "formula": "wh = fresh*(p-c) + fresh_context*(p*p-c*c) + cached*c + output*o + output_context*o*p",
        "units": "p = all prompt tokens, c = cached prompt tokens, o = output tokens with reasoning. All in thousands, "
                 "for one request. Do not add requests together first.",
        "range": "Multiply wh by a model's range for size and serving setup. Multiply by any_load if you do not know "
                 "how busy the server was, and show whichever range is wider.",
        "any_load": [sig(min(loads), 2), sig(max(loads), 2)],
        "valid_for": {"prompt_tokens": [PROMPTS[0], PROMPTS[-1]], "output_tokens": [OUTPUTS[0], OUTPUTS[-1]]},
        "carbon": "Multiply Wh by your grid's gCO2e per kWh and divide by 1000.",
        "docs": "https://github.com/fiacrerougieux/gramly/blob/main/METHODOLOGY.md",
        "licence": "MIT. Built from ML.ENERGY and InferenceX measurements (Apache-2.0) and published equations. "
                   "See https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md",
        "aliases": dict(sorted(tc._MODEL_ALIASES.items())),
        "models": listed,
        "unlisted": {t: fit(f"unlisted/{t}", t) for t in PRICE_TIERS},
        "unlisted_rule": "For other closed models, by list price in USD per million output tokens: "
                         "flagship from {flagship_at_or_above:g}, mid from {mid_at_or_above:g}, else small.".format(**report.SIZES["price_rule"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the file is stale")
    args = ap.parse_args(argv)
    text = json.dumps(build(), indent=1) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT.relative_to(ROOT)} is stale. Run python3 scripts/build_factors.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
