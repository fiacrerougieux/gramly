"""Does the estimator predict how much energy per token falls as more users share a machine?

RULE, fixed and committed before any inferd sweep was scored
------------------------------------------------------------
Sweep      Rows that share source, machine, accelerator count, model, weights, engine, drafter,
           workload and token lengths. Repeats at one user count are averaged geometrically.
Eligible   Comparable rows, one user plus 16 or 32 users, and a model whose size is in SIZES.
Measured   J/token at one user divided by J/token at 32 users, or at 16 if 32 is missing.
Predicted  The same quotient from the unmodified estimator with batch set to the user count and the
           H100 profile. No small machine has a profile, so this tests the shape and not the level.
           Input counts as cached for inferd, which leaves out context priming, and as uncached elsewhere.
Groups     inferd is new. gb10-cluster-bench and yt-experiment-002 informed the claim being tested, so
           they are reported as already seen and cannot pass or fail it.
Primary    New sweeps with drafter "none". Typical error is averaged within each machine, then across
           machines with equal weight.
Pass       Primary typical error at most 1.5x, and lower than a model that ignores load.
Secondary  New sweeps with speculative drafting on or unclear, reported without a pass mark.
Expected   An earlier look at unlicensed data found errors near 3x on a Mac Studio, so Macs may fail.

    python3 scripts/validate_load_scaling.py --check
    python3 scripts/validate_load_scaling.py --write
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402

DATA = ROOT / "data/small_machine_power.json"
REPORT = ROOT / "reports/Load scaling validation.md"
PASS_AT = 1.5
SEEN = {"gb10-cluster-bench", "yt-experiment-002"}
# Total and active billions of parameters, as stated in each model's published name.
SIZES = {
    "Qwen4-35B-A3B": (35.0, 3.0),
    "Qwen3.6-35B-A3B": (35.0, 3.0),
    "NemoChonk-Nano 95B-A7B": (95.0, 7.0),
    "Qwen3.8-27B": (27.0, 27.0),
    "qwen3.8-27b": (27.0, 27.0),
}
KEYS = ("source", "machine", "accelerators", "model", "weights", "engine", "drafter", "workload", "input_tokens", "output_tokens")


def bits(weights: str) -> int:
    name = weights.lower()
    return 8 if "fp8" in name or "8bit" in name else 4


def predict_j(sweep: dict, users: int) -> float:
    total, active = SIZES[sweep["model"]]
    name = sweep["model"].lower()
    out, given = sweep["output_tokens"] or 500, sweep["input_tokens"] or 0
    cached = given if sweep["source"] == "inferd" else 0
    b = bits(sweep["weights"])
    ls, _ = tc.model_context_profile(name, total, active)
    est = tc.estimate_it_energy(name, None, total, active, out, given - cached, cached,
                                tc._pred_duration_s(active, out, given - cached, cached, b, ls), b, "user", False,
                                hardware="h100", apply_idle=False, batch=users)
    return est["it_wh_mid"] * 3600 / out


def sweeps(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not r.get("not_comparable") and r["model"] in SIZES:
            groups[tuple(r.get(k) for k in KEYS)][r["users"]].append(math.log(r["j_per_token"]))
    result = []
    for key, points in groups.items():
        top = next((u for u in (32, 16) if u in points), None)
        if 1 not in points or top is None:
            continue
        s = dict(zip(KEYS, key))
        measured = math.exp(stats.mean(points[1]) - stats.mean(points[top]))
        predicted = predict_j(s, 1) / predict_j(s, top)
        group = "seen" if s["source"] in SEEN else "primary" if s["drafter"] == "none" else "secondary"
        result.append({**s, "users": top, "measured": measured, "predicted": predicted, "ratio": predicted / measured, "group": group})
    return sorted(result, key=lambda s: (s["group"], s["machine"], s["model"], s["weights"], str(s["engine"]), str(s["workload"]), s["input_tokens"] or 0))


def typical(values: list[tuple[str, float]]) -> float:
    """Typical multiplicative error, averaged within machines and then across them."""
    by = defaultdict(list)
    for machine, ratio in values:
        by[machine].append(abs(math.log(ratio)))
    return math.exp(stats.mean(stats.mean(v) for v in by.values()))
