"""What would knowing a supplier's serving zone before dispatch change?

Study code only. Keep the minimum-mean decision separate from the production
recommendation with its pairwise threshold and load check. No requests are sent.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, pairwise, product
from math import comb, fsum, isclose, prod

from scripts import routing_study as study
import router

EPS = 1e-9  # mg per request, only to suppress floating point noise in equal minima
CAP_MULTIPLE = 2


def outcomes(key):
    """One draw per provider and identical placement distribution within a model."""
    _, zones, cdf = key
    for zone, (lo, hi) in zip(zones, pairwise((0.0, *cdf)), strict=True):
        if hi > lo:
            yield zone, hi - lo


def minimum(cs):
    return min(c.mean_mg for c in cs)


def informed_mean(cs, provider=None, *, signal=1.0):
    """Exact E[min E[mg | placements]]. Merge identical minima after each draw.

    Undisclosed groups stay at their expected emissions. The support can grow
    by at most the number of new distinct values, avoiding a Cartesian product.
    """
    if not 0 <= signal <= 1:
        raise ValueError("Signal reliability must be between zero and one")
    groups = defaultdict(list)
    for c in cs:
        groups[c.location].append(c)
    dist = {float("inf"): 1.0}
    for key, group in groups.items():
        if provider is not None and key[0] != provider:
            conditional = [(minimum(group), 1.0)]
        else:
            conditional = []
            for i, (lo, hi) in enumerate(pairwise((0.0, *key[2]))):
                # With probability 'signal' the message is the execution zone,
                # otherwise a fresh sample from the same prior. The posterior
                # mean is the same mixture. The buyer cannot tell which occurred.
                value = min(signal * c.score.it_wh_mid * c.score.pue * c.intensities[i]
                            + (1 - signal) * c.mean_mg for c in group)
                conditional.append((value, hi - lo))
        nxt = defaultdict(float)
        for value, mass in conditional:
            for best, prob in dist.items():
                nxt[min(best, value)] += prob * mass
        dist = nxt
    if not isclose(fsum(dist.values()), 1.0, abs_tol=1e-12):
        raise ValueError("Placement probabilities must sum to one")
    return fsum(x * p for x, p in dist.items())


def benefit(cs, provider=None, *, signal=1.0):
    gain = minimum(cs) - informed_mean(cs, provider, signal=signal)
    if gain < -EPS:
        raise ValueError("Additional information increased the minimum expected loss")
    return gain if gain > EPS else 0.0


def pue_switch(cs, *, wide=False):
    """Can learning PUE alone ever make another endpoint strictly better?

    With a shared shock, differences are linear on each side of the midpoint.
    The midpoint already favours the incumbent. With independent shocks the
    worst case is the incumbent's high value against the challenger's low.
    """
    def ends(c):
        s = c.score
        lo, hi = (s.pue_low, s.pue_high) if wide else (s.pue - c.pue_span, s.pue + c.pue_span)
        return c.mean_mg * lo / s.pue, c.mean_mg * hi / s.pue

    best = min(cs, key=lambda c: c.mean_mg)
    low, high = ends(best)
    for c in cs:
        a, b = ends(c)
        gap = min(a - low, b - high) if c.score.provider_name == best.score.provider_name else a - high
        if gap < -EPS:
            return True
    return False


def supplier_mixture(cs, *, zones, pue):
    """Distribution of one supplier's lowest conditional mean in mg.

    Enumerate that supplier's placement groups only. Within each assignment
    all endpoints share the same uniform PUE shock. Their costs are linear
    and nondecreasing in that shock. Split where any two lines cross, so the
    minimum on each piece is uniform on an interval (or a point mass).
    """
    groups = dict.fromkeys(c.location for c in cs)
    choices = []
    for key in groups:
        if zones:
            choices.append([(i, b - a) for i, (a, b) in enumerate(pairwise((0.0, *key[2]))) if b > a])
        else:
            choices.append([(None, 1.0)])
    for assignment in product(*choices):
        probability = prod(p for _, p in assignment)
        picks = dict(zip(groups, assignment, strict=True))
        lines = []
        for c in cs:
            i, _ = picks[c.location]
            level = c.mean_mg if i is None else c.score.it_wh_mid * c.score.pue * c.intensities[i]
            half = level * c.pue_span / c.score.pue if pue else 0
            lines.append((level - half, 2 * half))
        cuts = {0.0, 1.0}
        for (a, b), (d, e) in combinations(lines, 2):
            if b != e and 0 < (x := (d - a) / (b - e)) < 1:
                cuts.add(x)
        for start, stop in pairwise(sorted(cuts)):
            lo, hi = [min(a + b * x for a, b in lines) for x in (start, stop)]
            yield lo, hi, probability * (stop - start)


def joint_mean(cs, *, zones=True, pue=True):
    """Integrate P(all supplier minima exceed x) without sampling.

    Between support endpoints each supplier's survival is linear in t on [0,1].
    Multiply those linear functions in powers of t and (1-t). The integral of
    t^k (1-t)^(n-k) is 1 / ((n+1) * comb(n,k)). All terms are nonnegative.
    """
    offers = defaultdict(list)
    for c in cs:
        offers[c.score.provider_name].append(c)
    mixtures = [list(supplier_mixture(group, zones=zones, pue=pue)) for group in offers.values()]
    knots = sorted({0.0} | {x for mix in mixtures for lo, hi, _ in mix for x in (lo, hi)})
    areas = []
    for x, y in pairwise(knots):
        coefficients = [1.0]
        for mix in mixtures:
            left = right = 0.0
            for lo, hi, probability in mix:
                if lo >= y:
                    left += probability
                    right += probability
                elif hi > x:
                    left += probability * (hi - x) / (hi - lo)
                    right += probability * (hi - y) / (hi - lo)
            if left == 0:
                # No larger minimum is possible.
                return fsum(areas)
            terms = [0.0] * (len(coefficients) + 1)
            for k, value in enumerate(coefficients):
                terms[k] += value * left
                terms[k + 1] += value * right
            coefficients = terms
        n = len(mixtures)
        areas.append((y - x) * fsum(c / comb(n, i) for i, c in enumerate(coefficients)) / (n + 1))
    return fsum(areas)


def signal_tests(cs):
    base = minimum(cs)
    location = informed_mean(cs)
    partial = informed_mean(cs, signal=0.5)
    overhead = joint_mean(cs, zones=False)
    both = joint_mean(cs)
    if not isclose(joint_mean(cs, pue=False), location, abs_tol=EPS, rel_tol=1e-12):
        raise ValueError("Independent integrations of the placement signal disagree")
    if partial > base + EPS or location > partial + EPS or overhead > base + EPS or both > min(location, overhead) + EPS:
        raise ValueError("Conditional information cannot increase the minimum expected loss")
    return dict(noisy_base_mg=base, noisy_known_mg=partial, pue_only_mg=overhead,
                zone_and_pue_mg=both, pue_after_zone_mg=max(0.0, location - both))


def pin(score, zone):
    """Change only the grid zone. Keep the original energy and PUE distributions."""
    row, = (z for z in score.zones if z["zone"] == zone)
    i = row["carbonIntensity"]
    return replace(score, zones=[row], total_zones=1, pinned=True,
                   intensity_low=i, intensity_mid=i, intensity_high=i,
                   carbon_g_low=score.energy_wh_low * i / 1000,
                   carbon_g_mid=score.energy_wh_mid * i / 1000,
                   carbon_g_high=score.energy_wh_high * i / 1000)


def decision(scores):
    ordered = sorted(scores, key=router._sort_key_for("carbon", "high"))
    result = router.confidence_tie_set(ordered, threshold=study.THRESHOLD)
    return None if result["abstain"] else result["best_tag"]


def transitions(cs, key, initial):
    """Conditional chances under the study weights, never observed traffic rates."""
    chance = Counter()
    for zone, prob in outcomes(key):
        final = decision([pin(c.score, zone) if c.location == key else c.score for c in cs])
        if final == initial:
            event = "unchanged"
        elif initial is None:
            event = "recommend"
        elif final is None:
            event = "withdraw"
        else:
            event = "reverse"
        chance[event] += prob
    return {event: round(chance[event], 9) for event in ("recommend", "withdraw", "reverse", "unchanged")}


def price_limited(cs):
    """An unknown price cannot establish compliance with a price ceiling."""
    prices = [c.score.task_cost_usd for c in cs if c.score.task_cost_usd is not None]
    if not prices:
        raise ValueError("No prices available for this model")
    return [cs[i] for i in study.eligible(cs, max_usd=CAP_MULTIPLE * min(prices))]


def location_link(name, links, companies):
    company = links.get(name)
    row = companies.get(company, {})
    # A maker-only link says nothing about a purchased endpoint.
    field = row["grades"]["location"] if row.get("role") == "host" else {}
    return dict(provider=name, company=company, linked_role=row.get("role", "unlinked"),
                location_grade=field.get("g"), checked=field.get("checked"),
                recheck_failed=field.get("recheck_failed"))


def evaluate(scores, index):
    """Compare each supplier alone, all placements together and two sensitivities."""
    links = {r["name"]: r["disclosure_company"] for r in index["providers"]}
    companies = {c["name"]: c for c in index["companies"]}
    models, placements, by_model = [], [], []
    providers = {}
    for model, ss in sorted(scores.items()):
        cs = [study.candidate(s) for s in ss]
        if len(cs) < 2 or len(study.eligible(cs)) != len(cs):
            raise ValueError(f"{model} needs at least two comparable, feasible endpoints")
        equal = [study.candidate(s, uniform=True) for s in ss]
        capped = price_limited(cs)
        initial = decision(ss)
        base = minimum(cs)
        gain = benefit(cs)
        models.append(dict(model=model, endpoints=len(cs), base_mg=base, known_mg=base - gain,
                           reduction_mg=gain, equal_base_mg=minimum(equal), equal_known_mg=informed_mean(equal),
                           capped_endpoints=len(capped), capped_base_mg=minimum(capped),
                           capped_known_mg=informed_mean(capped), pue_switch=pue_switch(cs),
                           wide_pue_switch=pue_switch(cs, wide=True), initial_recommendation=initial,
                           **signal_tests(cs)))
        for key in dict.fromkeys(c.location for c in cs):
            provider = key[0]
            group = [c for c in cs if c.location == key]
            changes = transitions(cs, key, initial) if len(key[1]) > 1 else {}
            placements.append(dict(model=model, **location_link(provider, links, companies),
                                   endpoints="|".join(c.score.tag for c in group),
                                   endpoint_count=len(group), zones="|".join(key[1]),
                                   zone_count=len(key[1]), reduction_mg=study.location_value(cs, key),
                                   **{f"p_{k}": changes.get(k) for k in ("recommend", "withdraw", "reverse", "unchanged")}))
        # A supplier may have more than one placement group for the same model.
        # Reveal them together. Adding their individual gains could double count.
        for name in sorted({c.score.provider_name for c in cs}):
            row = providers.setdefault(name, dict(**location_link(name, links, companies),
                endpoints=0, models=0, helped=0, eligible_models=0, reduction_mg=0.0,
                equal_reduction_mg=0.0, capped_reduction_mg=0.0, noisy_reduction_mg=0.0))
            value = benefit(cs, name)
            item = dict(model=model, provider=name, reduction_mg=value, noisy_reduction_mg=benefit(cs, name, signal=0.5),
                        equal_reduction_mg=benefit(equal, name), capped_reduction_mg=benefit(capped, name),
                        eligible=any(c.score.provider_name == name for c in capped))
            by_model.append(item)
            row["endpoints"] += sum(c.score.provider_name == name for c in cs)
            row["models"] += 1
            row["helped"] += int(value > 0)
            row["eligible_models"] += int(item["eligible"])
            for field in ("reduction_mg", "equal_reduction_mg", "capped_reduction_mg", "noisy_reduction_mg"):
                row[field] += item[field]

    ordered = sorted(providers.values(), key=lambda r: (-r["reduction_mg"], r["provider"]))
    return {"models": models, "placements": placements, "providers": ordered, "by_model": by_model}


def summary(rows):
    models = rows["models"]
    groups = [r for r in rows["placements"] if r["zone_count"] > 1]
    result = dict(models=len(models), endpoints=sum(m["endpoints"] for m in models),
                  groups=len(rows["placements"]), multizone=len(groups),
                  abstentions=sum(m["initial_recommendation"] is None for m in models),
                  pue_switch=sum(m["pue_switch"] for m in models),
                  wide_pue_switch=sum(m["wide_pue_switch"] for m in models))
    for event in ("recommend", "withdraw", "reverse", "unchanged"):
        result[event] = sum(r["p_" + event] == 1 if event == "unchanged" else r["p_" + event] > 0 for r in groups)
    for role in ("host", "maker", "unlinked"):
        result[role] = sum(r["endpoint_count"] for r in rows["placements"] if r["linked_role"] == role)
    for prefix in ("", "equal_", "capped_", "noisy_"):
        base, after = (fsum(m[prefix + k] for m in models) for k in ("base_mg", "known_mg"))
        result[prefix + "base_mg"] = base
        result[prefix + "known_mg"] = after
        result[prefix + "helped"] = sum(m[prefix + "base_mg"] - m[prefix + "known_mg"] > EPS for m in models)
        result[prefix + "reduction_pct"] = 100 * (base - after) / base if base else None
    for key in ("pue_only", "zone_and_pue"):
        total = fsum(m[key + "_mg"] for m in models)
        result[key + "_mg"] = total
        result[key + "_helped"] = sum(m["base_mg"] - m[key + "_mg"] > EPS for m in models)
    result["pue_after_zone_mg"] = fsum(m["pue_after_zone_mg"] for m in models)
    result["pue_after_zone_helped"] = sum(m["pue_after_zone_mg"] > EPS for m in models)
    return result
