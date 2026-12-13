#!/usr/bin/env python3
"""Router stay-or-switch test: does the router's choice survive real prompt-cache lifetimes?

The router keeps a session with its incumbent endpoint when the incumbent's warm prompt cache saves
more carbon than a cleaner endpoint would after a cold start. Its own assumption (`rank_endpoints`
with `current_provider`) is that every other endpoint reads none of the cache. This script sets the
cached share from the Mooncake FAST'25 trace replay (`replay_mooncake.py`) instead of assuming it,
and counts how often the recommendation changes with cache lifetime.

For each trace and cache lifetime L:
  * workload: the trace's mean input and mean output tokens per request;
  * stay: the incumbent reads `shared(L)` of the input from cache (one cache serves every request);
  * switch, router assumption: every other endpoint reads nothing (the router's current behaviour);
  * switch, trace-measured: every other endpoint reads `split(L)` (requests alternate between two
    caches, the replay's only measure of reuse when traffic is not concentrated at one cache).

Each (model, incumbent endpoint) pair from the pinned OpenRouter snapshot is one decision: stay,
or switch to the best other endpoint. Grid intensity is the annual average (offline), as in the
published router audit, so the result is reproducible without network access. A "contested" pair
is one where the incumbent is not already the best endpoint with no cache at all, so the cache
is what decides.

This tests the router's decision rule on one service's cache statistics. It measures neither any
provider's real cache nor energy saved.

Run:
    python3 scripts/stay_or_switch.py
    python3 scripts/stay_or_switch.py --json
    python3 scripts/stay_or_switch.py --strategy mid
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import replay_mooncake as rm  # noqa: E402
import router  # noqa: E402
import token_carbon as tc  # noqa: E402

SNAPSHOT = ROOT / "data" / "openrouter_endpoints_snapshot.json"
ASSUMPTIONS = ("router", "trace")


def load_snapshot(path: Path = SNAPSHOT) -> dict[str, list[dict]]:
    """Models in the estimator with at least two active endpoints, in a fixed order."""
    snap = json.loads(path.read_text())
    out: dict[str, list[dict]] = {}
    for model in sorted(snap["models"]):
        eps = [e for e in snap["models"][model] if e.get("status") in (None, 0)]
        if model in tc.MODELS and len(eps) >= 2:
            out[model] = eps
    return out


def _tag(ep) -> str:
    return ep.tag if hasattr(ep, "tag") else (ep.get("tag") or ep.get("provider_name"))


def _rank(eps, model, *, prompt, output, cached, strategy, current=None):
    return router.rank_endpoints(eps, model=model, strategy=strategy, rank_by="carbon",
                                 prompt_tokens=prompt, output_tokens=output,
                                 cached_tokens=cached, current_provider=current)


def _carbon(s, strategy: str) -> float:
    v = {"high": s.carbon_g_high, "mid": s.carbon_g_mid, "low": s.carbon_g_low}[strategy]
    return float("inf") if v is None else round(v, 9)


def _choose(inc, others: list, strategy: str) -> tuple[str, bool]:
    """Stay unless another endpoint is strictly lower; a tie is no reason to move a session."""
    best = min(others, key=lambda s: (_carbon(s, strategy), s.tag))
    if _carbon(best, strategy) < _carbon(inc, strategy):
        return best.tag, False
    return inc.tag, True


def decide_model(model: str, eps: list[dict], *, prompt: int, output: int, stay_frac: float,
                 switch_frac: float, strategy: str) -> list[dict]:
    """One decision per incumbent endpoint under both switch assumptions.

    Decisions compare the strategy's carbon figure only (the router's primary sort key), so
    endpoints that tie on carbon and differ in a tie-breaker such as price do not count as a switch.
    """
    stay_c = round(stay_frac * prompt)
    switch_c = round(switch_frac * prompt)
    cold = _rank(eps, model, prompt=prompt, output=output, cached=0, strategy=strategy)
    if len(cold) < 2:
        return []
    best_cold = min(_carbon(s, strategy) for s in cold)
    warm_stay = {s.tag: s for s in _rank(eps, model, prompt=prompt, output=output, cached=stay_c,
                                         strategy=strategy)}
    warm_switch = {s.tag: s for s in _rank(eps, model, prompt=prompt, output=output, cached=switch_c,
                                           strategy=strategy)}
    rows = []
    for c in cold:
        inc = c.tag
        if inc not in warm_stay:
            continue
        # Router assumption: the router's own code path, other endpoints charged a cold prefill.
        ranked = {s.tag: s for s in _rank(eps, model, prompt=prompt, output=output, cached=stay_c,
                                          strategy=strategy, current=inc)}
        r_pick, r_stay = _choose(ranked[inc], [s for t, s in ranked.items() if t != inc], strategy)
        # Trace-measured: incumbent at shared(L), the others at split(L).
        t_pick, t_stay = _choose(warm_stay[inc], [s for t, s in warm_switch.items() if t != inc], strategy)
        rows.append({
            "model": model, "incumbent": inc, "contested": _carbon(c, strategy) > best_cold,
            "router": {"pick": r_pick, "stay": r_stay},
            "trace": {"pick": t_pick, "stay": t_stay},
        })
    return rows


def run(*, strategy: str = "high", lifetimes=rm.LIFETIMES_S, snapshot: Path = SNAPSHOT) -> dict:
    eps_by_model = load_snapshot(snapshot)
    orig = tc.grid.intensity
    tc.grid.intensity = lambda *_a, **_kw: None  # annual averages only: offline and reproducible
    pinned = tc.grid.offline_mode(True, pinned=True)  # nor the machine's cached region map
    pinned.__enter__()
    try:
        out: dict = {"source": rm.SOURCE, "snapshot": snapshot.name,
                     "snapshot_checked": json.loads(snapshot.read_text())["_meta"].get("checked"),
                     "strategy": strategy, "grid": "annual average (offline)",
                     "n_models": len(eps_by_model), "traces": {}}
        for name in rm.TRACES:
            reqs = rm.load_trace(name)
            prompt = round(statistics.mean(r["input_length"] for r in reqs))
            output = max(1, round(statistics.mean(r["output_length"] for r in reqs)))
            by_life = []
            decisions: dict[tuple, dict] = {}
            for life in lifetimes:
                shared = rm.replay(reqs, 1, life)["reused_pct"] / 100.0
                split = rm.replay(reqs, 2, life)["reused_pct"] / 100.0
                rows = []
                for model, eps in eps_by_model.items():
                    rows += decide_model(model, eps, prompt=prompt, output=output,
                                         stay_frac=shared, switch_frac=split, strategy=strategy)
                for r in rows:
                    decisions.setdefault((r["model"], r["incumbent"]), {})[life] = r
                cont = [r for r in rows if r["contested"]]
                entry = {"lifetime_s": life, "stay_cached_pct": round(shared * 100, 2),
                         "switch_cached_pct": round(split * 100, 2),
                         "pairs": len(rows), "contested": len(cont)}
                for a in ASSUMPTIONS:
                    entry[f"{a}_stay_contested"] = sum(r[a]["stay"] for r in cont)
                entry["assumptions_disagree"] = sum(r["router"]["pick"] != r["trace"]["pick"] for r in rows)
                by_life.append(entry)
            changed = {a: [] for a in ASSUMPTIONS}
            for (model, inc), per in decisions.items():
                for a in ASSUMPTIONS:
                    picks = [per[l][a]["pick"] for l in lifetimes if l in per]
                    if len(set(picks)) > 1:
                        changed[a].append({"model": model, "incumbent": inc,
                                           "picks": {("none" if l is None else str(l)): per[l][a]["pick"]
                                                     for l in lifetimes if l in per}})
            out["traces"][name] = {
                "requests": len(reqs), "prompt_tokens": prompt, "output_tokens": output,
                "by_lifetime": by_life,
                "pairs_changing_with_lifetime": {a: len(v) for a, v in changed.items()},
                "changes": changed,
            }
    finally:
        pinned.__exit__(None, None, None)
        tc.grid.intensity = orig
    return out


def format_table(res: dict) -> str:
    lines = [f"Router stay-or-switch on Mooncake cache lifetimes ({res['n_models']} models, snapshot "
             f"{res['snapshot_checked']}, strategy {res['strategy']}, {res['grid']})",
             "stay = incumbent reads the one-cache share; switch = others read nothing (router) or the "
             "two-cache share (trace)", ""]
    for name, t in res["traces"].items():
        lines.append(f"{name}: {t['prompt_tokens']:,} input / {t['output_tokens']:,} output tokens per request")
        lines.append(f"  {'lifetime':>10} {'stay cache':>10} {'switch cache':>12} {'contested':>9} "
                     f"{'stay: router':>12} {'stay: trace':>11} {'picks differ':>12}")
        for r in t["by_lifetime"]:
            life = "no expiry" if r["lifetime_s"] is None else f"{r['lifetime_s']:g} s"
            c = r["contested"]
            lines.append(f"  {life:>10} {r['stay_cached_pct']:>9.2f}% {r['switch_cached_pct']:>11.2f}% "
                         f"{c:>9} {r['router_stay_contested']:>5}/{c:<6} {r['trace_stay_contested']:>4}/{c:<6} "
                         f"{r['assumptions_disagree']:>5}/{r['pairs']}")
        ch = t["pairs_changing_with_lifetime"]
        lines.append(f"  pairs whose pick changes with lifetime: router {ch['router']}, trace {ch['trace']} "
                     f"(of {t['by_lifetime'][0]['pairs']})")
        lines.append("")
    lines.append("Decision rule on one service's cache statistics; not any provider's cache, not energy saved.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=["high", "mid", "low"], default="high")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run(strategy=args.strategy)
    print(json.dumps(res, indent=2) if args.json else format_table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
