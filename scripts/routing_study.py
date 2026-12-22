"""Experimental joint endpoint and portfolio simulation. No live routing or dispatch."""

import argparse
import csv
import io
import json
import math
import random
import statistics as st
import sys
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_router_baselines as audit
import router
import token_carbon as tc

REPORT = ROOT / "reports/Joint routing.md"
NOTES = ROOT / "research_notes/Joint routing"
SEED = 20261222
DRAWS = 10000
THRESHOLD = 0.85


@dataclass
class Candidate:
    score: router.EndpointScore
    location: tuple
    cdf: list
    intensities: list
    mean_mg: float
    sigma: float
    pue_span: float


def candidate(s, uniform=False):
    if s.missing_zones or not s.zones or s.btm_blended:
        raise ValueError("Study requires complete, unblended zone data")
    zones = sorted((z["zone"], z["carbonIntensity"]) for z in s.zones)
    labels, values = zip(*zones)
    weights = None if uniform else tc.zone_weights(list(labels), s.provider_name)
    mass = [weights[z] if weights else 1 for z in labels]
    cdf = [v / sum(mass) for v in accumulate(mass)]
    intensity = st.fmean(values, weights=mass)
    mean = s.it_wh_mid * s.pue * intensity
    if not uniform and not math.isclose(mean, 1000 * s.carbon_g_mid, rel_tol=1e-9):
        raise ValueError("Zone distribution does not reproduce router midpoint")
    sigma = math.log(s.it_wh_high / s.it_wh_low) / (2 * 1.645)
    span = min(s.pue - s.pue_low, s.pue_high - s.pue, s.pue - 1)
    if span < 0 or sigma < 0:
        raise ValueError("Invalid uncertainty range")
    return Candidate(
        s, (s.provider_name, labels, tuple(cdf)), cdf, list(values), mean, sigma, span
    )


def eligible(candidates, max_usd=None, max_latency_ms=None):
    return [
        i
        for i, c in enumerate(candidates)
        if c.score.feasible
        and (
            max_usd is None
            or (c.score.task_cost_usd is not None and c.score.task_cost_usd <= max_usd)
        )
        and router._evaluate_feasibility(c.score, max_latency_ms=max_latency_ms)[0]
    ]


def location_value(cs, key):
    """Exact expected reduction in loss after learning one provider placement."""
    base = min(c.mean_mg for c in cs)
    cdf = next(c.cdf for c in cs if c.location == key)
    after = 0.0
    prev = 0.0
    for j, bound in enumerate(cdf):
        after += (bound - prev) * min(
            c.score.it_wh_mid * c.score.pue * c.intensities[j]
            if c.location == key
            else c.mean_mg
            for c in cs
        )
        prev = bound
    return max(0.0, base - after)


def draw(c, model, rng, shared, independent_locations=False):
    s = c.score

    def normal(key):
        if key not in shared:
            shared[key] = rng.gauss(0, 1)
        return shared[key]

    def uniform(key):
        if key not in shared:
            shared[key] = rng.random()
        return shared[key]

    loc = c.location if not independent_locations else (model, s.tag)
    i = bisect_right(c.cdf, uniform(("placement", loc)))
    grid = c.intensities[i] * (0.9 + 0.2 * uniform(("grid", c.location[1][i])))
    pue = s.pue + c.pue_span * (2 * uniform(("pue", s.provider_name)) - 1)
    z = (
        normal(("model", model))
        + normal(("hardware", s.hardware_class))
        + normal(("provider", s.provider_name))
        + rng.gauss(0, 1)
    ) / 2
    return s.it_wh_mid * math.exp(c.sigma * z - 0.5 * c.sigma**2) * pue * grid


def simulate(groups, n, seed, independent_locations=False):
    rng = random.Random(seed)
    samples = {m: [[] for c in cs] for m, cs in groups.items()}
    for _ in range(n):
        shared = {}
        for m, cs in groups.items():
            for c, col in zip(cs, samples[m]):
                col.append(draw(c, m, rng, shared, independent_locations))
    return samples


def paired_min(columns):
    """Weakest pair score of the first endpoint under the same joint law."""
    a, *others = columns
    return min(
        sum((x < y) + 0.5 * (x == y) for x, y in zip(a, b, strict=True)) / len(a)
        for b in others
    )


def metrics(columns):
    wins = [0.0] * len(columns)
    regrets = [0.0] * len(columns)
    for values in zip(*columns, strict=True):
        best = min(values)
        ties = values.count(best)
        for i, value in enumerate(values):
            if value == best:
                wins[i] += 1 / ties
            regrets[i] += value - best
    n = len(columns[0])
    return [dict(p_best=w / n, regret_mg=r / n) for w, r in zip(wins, regrets)]


def interval(columns, shuffle=False):
    rng = random.Random(SEED + 1)
    if shuffle:
        columns = [rng.sample(col, len(col)) for col in columns]
    totals = sorted(map(sum, zip(*columns, strict=True)))
    return dict(
        mean_mg=st.fmean(totals),
        p05_mg=totals[math.ceil(0.05 * len(totals)) - 1],
        p95_mg=totals[math.ceil(0.95 * len(totals)) - 1],
    )


def inputs():
    check = audit.verify_manifest()
    if check["status"] != "reproduced":
        raise ValueError("Router audit no longer reproduces")
    groups = {}
    with tc.grid.offline_mode(True, pinned=True):
        snapshot = json.loads(audit.DEFAULT_SNAPSHOT.read_text())["models"]
        for m, eps in sorted(snapshot.items()):
            if m not in tc.MODELS:
                continue
            scores = router.rank_endpoints(
                eps,
                model=m,
                rank_by="carbon",
                strategy="high",
                prompt_tokens=1500,
                output_tokens=500,
            )
            if len(scores) > 1:
                groups[m] = scores
    return groups, check["digest"]


def analyze(scores, n, uniform=False, independent=False):
    groups = {m: [candidate(s, uniform) for s in ss] for m, ss in scores.items()}
    samples = simulate(groups, n, SEED, independent)
    rows = {}
    portfolio = []
    for m, cs in groups.items():
        stats = metrics(samples[m])
        for c, v in zip(cs, stats):
            v.update(tag=c.score.tag, mean_mg=c.mean_mg, usd=c.score.task_cost_usd)

        def choose(indices):
            return min(indices, key=lambda i: cs[i].mean_mg, default=None)

        pick = choose(eligible(cs))
        cap = 2 * min(c.score.task_cost_usd for c in cs)
        budget = choose(eligible(cs, max_usd=cap))
        fast = choose(eligible(cs, max_latency_ms=1000))
        likely = max(range(len(cs)), key=lambda i: stats[i]["p_best"])
        portfolio.append(samples[m][pick])
        rows[m] = dict(
            endpoints=stats,
            sampled_pair=paired_min(samples[m]),
            mean_ties=sum(math.isclose(c.mean_mg, cs[pick].mean_mg) for c in cs),
            paired=router.confidence_tie_set(scores[m])["min_prob_lower"],
            pick=pick,
            likely=likely,
            budget=budget,
            fast=fast,
            premium_mg=cs[budget].mean_mg - cs[pick].mean_mg,
        )
        if not independent:
            keys = list(dict.fromkeys(c.location for c in cs))
            rows[m]["disclosures"] = [
                dict(provider=k[0], zones=k[1], value_mg=location_value(cs, k))
                for k in keys
            ]
    return dict(
        models=rows, portfolio=interval(portfolio), shuffled=interval(portfolio, True)
    )


def study(n=DRAWS):
    scores, digest = inputs()
    primary = analyze(scores, n)
    sensitivity = {}
    for label, uniform, independent in (
        ("equal_weights", True, False),
        ("independent_locations", False, True),
    ):
        alt = analyze(scores, n, uniform, independent)
        sensitivity[label] = {
            m: dict(
                pick=r["pick"],
                p_best=r["endpoints"][r["pick"]]["p_best"],
                high_p_best=r["endpoints"][0]["p_best"],
            )
            for m, r in alt["models"].items()
        }
    return dict(audit=digest, draws=n, seed=SEED, **primary, sensitivity=sensitivity)


def markdown(data):
    rows = data["models"]
    n = len(rows)
    paired = sum(v["paired"] < THRESHOLD for v in rows.values())
    same = sum(v["sampled_pair"] < THRESHOLD for v in rows.values())
    joint = sum(v["endpoints"][0]["p_best"] < THRESHOLD for v in rows.values())
    ties = sum(v["mean_ties"] > 1 for v in rows.values())
    changed = sum(v["budget"] != v["pick"] for v in rows.values())
    lines = [
        f"""# How often does a carbon routing choice win jointly?

**Keep the production router unchanged.** At an illustrative {THRESHOLD:.0%} cutoff, the existing high strategy falls below threshold on {paired}/{n} models using its weakest pair score. The same endpoint falls below on {same}/{n} using simulated pair scores and {joint}/{n} using joint wins. The simulation has no metered winners. These counts measure sensitivity to assumptions, not calibration or emissions avoided.

The [baseline audit](Router%20baseline%20audit.md) supplies {sum(len(v["endpoints"]) for v in rows.values())} endpoints, 1,500 prompt and 500 output tokens per request, with annual electricity intensities. The simulation preserves each midpoint in expectation. Minimising expected regret therefore selects a minimum midpoint by construction. This agrees with the high pick on {sum(v["pick"] == 0 for v in rows.values())}/{n} models, including {ties} tied minima resolved in audit order.

## Same decision under three scores

Pair is the production score. Sim pair is the weakest head-to-head win frequency in the joint draws. Joint is the share of draws beating all other endpoints. Split exact ties evenly. Regret averages the excess over the lowest operational mgCO2e in each draw. The highest win frequency can favour a different endpoint from the lowest expected loss. Small win differences are sensitive to simulation noise.

| Model | High pick | Pair | Sim pair | Joint | Mean mg | Regret mg | Most frequent winner |
|---|---|---:|---:|---:|---:|---:|---|"""
    ]
    for m, v in rows.items():
        e = v["endpoints"][0]
        lines.append(
            f"| {m} | {e['tag']} | {v['paired']:.1%} | {v['sampled_pair']:.1%} | {e['p_best']:.1%} | {e['mean_mg']:.2f} | {e['regret_mg']:.2f} | {v['endpoints'][v['likely']]['tag']} |"
        )
    lines.append(f"""
## Price and latency constraints

Limiting each request to twice the cheapest listed task price changes {changed}/{n} choices. The table lists switches, with extra expected carbon relative to the unconstrained minimum. A separate 1,000 ms median latency limit leaves {sum(v["fast"] is not None for v in rows.values())}/{n} models eligible. All latency readings are missing. This gate excludes unknowns and says nothing about real speed.

| Model | Capped choice | Original USD | Capped USD | Extra mg |
|---|---|---:|---:|---:|""")
    for m, v in rows.items():
        if v["budget"] != v["pick"]:
            a, b = (v["endpoints"][v[k]] for k in ("pick", "budget"))
            lines.append(
                f"| {m} | {b['tag']} | {a['usd']:.7f} | {b['usd']:.7f} | {v['premium_mg']:.2f} |"
            )
    lines.append("""
## Which location disclosure helps?

For one provider and candidate-zone distribution at a time, enumerate its possible placements, recompute all affected conditional means and choose the lowest before averaging over placements. The reduction from the original minimum is the expected value of learning that placement before dispatch. The five highest values below are per request. Overlapping disclosures cannot be added.

| Model | Provider | Zones | Value in mg |
|---|---|---:|---:|""")
    values = [
        (d["value_mg"], m, d["provider"], len(d["zones"]))
        for m, v in rows.items()
        for d in v["disclosures"]
    ]
    for value, m, provider, count in sorted(values, reverse=True)[:5]:
        lines.append(f"| {m} | {provider} | {count} | {value:.2f} |")
    lines.append(f"""
## Correlated portfolio

One request per model at the fixed minimum-mean picks, regardless of abstention. The exact sum of router midpoints is {sum(v["endpoints"][v["pick"]]["mean_mg"] for v in rows.values()) / 1000:.3f} g. Shuffle each model's draws separately to preserve marginal samples while breaking cross-model dependence. These are scenario percentiles for this synthetic mix.

| Dependence | Mean g | 5th percentile g | 95th percentile g |
|---|---:|---:|---:|""")
    for label in ("portfolio", "shuffled"):
        v = data[label]
        lines.append(
            f"| {label} | {v['mean_mg'] / 1000:.3f} | {v['p05_mg'] / 1000:.3f} | {v['p95_mg'] / 1000:.3f} |"
        )
    lines.append("""
## Assumptions and sensitivity

- Draw one discrete location per provider and identical zone distribution per scenario. Use repository weights where available and equal mass otherwise. Within a zone, apply one shared uniform grid multiplier from 0.9 to 1.1. No second grid range is applied.
- For IT energy, interpret log(high/low) divided by 3.29 as a scenario standard deviation. Allocate equal log variance to model, hardware class, provider and endpoint load. Share each of the first three by its label. Independent standard normal components enter with coefficient 0.5 each. Correct the lognormal mean by subtracting half the variance in log space. Load is included once.
- Share a uniform PUE shock per provider, symmetric around the midpoint up to the nearer band edge with a floor of one. Factor shares, distribution shapes and grid spread are experimental assumptions.
""")
    for label, alt in data["sensitivity"].items():
        delta = max(
            abs(a["high_p_best"] - rows[m]["endpoints"][0]["p_best"])
            for m, a in alt.items()
        )
        lines.append(
            f"- {label.replace('_', ' ').capitalize()} leave {sum(a['high_p_best'] < THRESHOLD for a in alt.values())}/{n} high picks below threshold. Largest absolute change in joint share is {delta * 100:.1f} percentage points. Minimum-mean choices change for {sum(a['pick'] != rows[m]['pick'] for m, a in alt.items())} models."
        )
    lines.append(f"""
Each scenario uses {data["draws"]:,} draws with seed {data["seed"]}. The maximum Monte Carlo standard error for a single win share is {50 / math.sqrt(data["draws"]):.2f} percentage points. This excludes uncertainty about the assumptions. Validate against future paired meter readings with recorded locations, prices and latency before changing thresholds.

Run `python3 scripts/no_network.py -- python3 scripts/routing_study.py --check` to replay the audit and simulations. Use `--write` for the report and JSON/CSV under `research_notes/Joint routing/`. Audit result digest is `{data["audit"]}`.
""")
    return "\n".join(lines)


def artifacts(data):
    report = markdown(data)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "endpoint",
            "high_pick",
            "mean_pick",
            "budget_pick",
            "usd",
            "mean_mg",
            "p_best",
            "regret_mg",
        ]
    )
    for m, v in data["models"].items():
        for i, e in enumerate(v["endpoints"]):
            writer.writerow(
                [
                    m,
                    e["tag"],
                    i == 0,
                    i == v["pick"],
                    i == v["budget"],
                    round(e["usd"], 10),
                    round(e["mean_mg"], 6),
                    round(e["p_best"], 8),
                    round(e["regret_mg"], 6),
                ]
            )
    rounded = json.loads(
        json.dumps(data, allow_nan=False), parse_float=lambda f: round(float(f), 10)
    )
    return {
        REPORT: report,
        NOTES / REPORT.name: report.replace(
            "(Router%20baseline%20audit.md)",
            "(../../reports/Router%20baseline%20audit.md)",
        ),
        NOTES / "results.csv": buf.getvalue(),
        NOTES / "results.json": json.dumps(rounded, indent=2, allow_nan=False) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = artifacts(study())
    if args.write:
        NOTES.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            path.write_text(content, encoding="utf-8")
    elif args.check:
        for path, content in files.items():
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale routing study file {path}")
    else:
        print(files[REPORT], end="")


if __name__ == "__main__":
    main()
