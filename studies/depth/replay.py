"""Frozen diagnostic for the December 2026 evidence review. No calibration writes."""
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from random import Random
from statistics import median
from unittest.mock import patch

import router
import token_carbon as tc
from scripts import validate_tsinghua as bench
from scripts import validate_wall as wall
from scripts.audit_router_baselines import DEFAULT_SNAPSHOT


def metrics(rows):
    errors = [math.log(r["ratio"]) for r in rows]
    return (len(rows), median(abs(r["mid"] - r["steady_j"]) for r in rows),
            median(errors), math.exp(median(map(abs, errors))), sum(r["inside"] for r in rows),
            median(r["high"] / r["low"] for r in rows))


def same_chip(chip):
    exact = {}
    for key, entry in tc.INFERENCEX_POWER.items():
        rows = [r for r in entry["rows"] if r["gpu_family"] == chip]
        if rows:
            exact[key] = dict(entry, rows=rows)
    return exact


def wall_gate():
    groups = defaultdict(list)
    for r in json.loads(wall.SNAP.read_text()):
        observed = r["mean_w"] / r["tokens_s"]
        original = wall.predict(r)
        with patch.object(tc, "INFERENCEX_POWER", same_chip(r["gpu"])):
            candidate = wall.predict(r)
        for label, (lo, mid, hi) in (("baseline", original), ("matched", candidate)):
            point = dict(mid=mid, low=lo, high=hi, steady_j=observed,
                         ratio=mid / observed, inside=lo <= observed <= hi)
            for group in ("wall", r["gpu"], r["scenario"]):
                groups[group, label].append(point)
    for group, rows in groups.items():
        print(group, metrics(rows))
    return groups


def hardware_gate():
    data = bench.load()
    baseline = bench.score(data)
    # Restrict measured lookups to the actual GPU. Fall through to the existing
    # analytical model when there is no match.
    with patch.object(tc, "INFERENCEX_POWER", same_chip("h100")):
        candidate = bench.score(data)
    groups = defaultdict(list)
    for a, b in zip(baseline, candidate, strict=True):
        assert a["test"] == b["test"] and a["task"] == b["task"]
        groups[a["id"].split("/")[0]].append((a, b))
    for task in ("all", "chat", "code"):
        for side in (baseline, candidate):
            print(task, metrics([r for r in side if task in ("all", r["task"])]))
    rng = Random(154)
    changes = []
    for _ in range(2000):
        sample = [p for group in rng.choices(list(groups.values()), k=len(groups)) for p in group]
        left, right = zip(*sample)
        changes.append(metrics(right)[3] - metrics(left)[3])
    print(len(groups), "groups, paired factor delta", sorted(changes)[49], sorted(changes)[1949])
    return baseline, candidate


def narrow(score, signal):
    """Collapse selected spreads at their midpoint, preserving all eligibility checks."""
    def band(key, mid):
        return (mid, mid, mid) if key in signal else (
            getattr(score, key + "_low"), mid, getattr(score, key + "_high"))
    it = band("it_wh", score.it_wh_mid)
    pue = band("pue", score.pue)
    grid = band("intensity", score.intensity_mid)
    alt = None if "pue" in signal else tc.PROVIDER_ZONES.get(score.provider_name, {}).get("pue_alternative")
    a, _, b, c, _, d = tc._meter_bands(it, pue, grid, alt)
    return replace(score, it_wh_low=it[0], it_wh_high=it[2], pue_low=pue[0], pue_high=pue[2],
                   intensity_low=grid[0], intensity_high=grid[2], energy_wh_low=a, energy_wh_high=b,
                   carbon_g_low=c, carbon_g_high=d)


def routes():
    counts, pairs, providers = Counter(), Counter(), Counter()
    decisions = {}
    signals = Counter()
    with tc.grid.offline_mode(True, pinned=True):
        for model, endpoints in sorted(json.loads(DEFAULT_SNAPSHOT.read_text())["models"].items()):
            if model not in tc.MODELS:
                continue
            scores = router.rank_endpoints(endpoints, model=model, strategy="high", rank_by="carbon",
                                           prompt_tokens=1500, output_tokens=500)
            if len(scores) < 2:
                continue
            best = scores[0]
            vote = router.confidence_tie_set(scores)
            for signal in ("intensity", "pue", "it_wh", "it_wh pue intensity"):
                fixed = sorted([narrow(s, signal.split()) for s in scores],
                               key=router._sort_key_for("carbon", "high"))
                signals[signal, "picks"] += int(not router.confidence_tie_set(fixed)["abstain"])
                signals[signal, "below"] += sum(router.paired_prob_lower(fixed[0], a) < vote["threshold"]
                                                 for a in fixed[1:])
            reasons = set()
            for alt in scores[1:]:
                flags = set(router._comparison_limits(best, alt))
                if router.paired_prob_lower(best, alt) < vote["threshold"]:
                    flags.add("score")
                if router._load_known(best, alt):
                    test = tc.load_check(best.carbon_g_mid, alt.carbon_g_mid)
                    if not test or not test["holds_at_moderate_load"]:
                        flags.add("no moderate load lead")
                pairs.update(flags)
                reasons.update(flags)
            providers.update({s.provider_name for s in scores})
            counts.update(reasons)
            decisions[model] = (best.tag, vote["abstain"], vote["one_host"])
    print(counts, pairs, providers, signals)
    print(len(decisions), "models, abstentions", sum(x[1] for x in decisions.values()),
          "single hosts", sum(x[2] for x in decisions.values()))
    return counts, decisions, signals


def scenarios():
    base = routes()[1]
    expanded = {k: dict(v, annual_span=True) if v.get("zones") == ["@GLOBAL"] else v
                for k, v in tc.PROVIDER_ZONES.items()}
    with patch.object(tc, "PROVIDER_ZONES", expanded):
        after = routes()[1]
    print("changed leaders", [m for m in base if base[m][0] != after[m][0]])
    for name, hw in (("Morph", "b300"), ("Wafer", "mi355x"), ("Relace", "b300"),
                     ("InferenceNet", "h100"), ("InferenceNet", "h200"),
                     ("Pareto Inference", "b300"), ("Anthropic", "trainium2"),
                     ("Anthropic", "tpu_v6e"), ("Anthropic", "h100")):
        gen = dict(provider_name=name, model="qwen/qwen3-coder-30b-a3b-instruct",
                   native_tokens_prompt=1500, native_tokens_completion=500)
        with tc.grid.offline_mode(True, pinned=True):
            default = tc.footprint(gen)
            chip = tc.footprint(gen, hardware=hw)
            with patch.object(tc, "PROVIDER_ZONES", expanded):
                wide = tc.footprint(gen)
        print(name, hw, default.energy_wh, chip.energy_wh,
              (default.usage_g_low, default.usage_g_high), (wide.usage_g_low, wide.usage_g_high))


if __name__ == "__main__":
    wall_gate()
    hardware_gate()
    scenarios()
