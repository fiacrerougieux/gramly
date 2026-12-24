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


def evaluate(rows: list[dict]) -> dict:
    found = sweeps(rows)
    result = {"sweeps": found}
    for group in ("primary", "secondary", "seen"):
        pick = [s for s in found if s["group"] == group]
        result[group] = {"n": len(pick), "machines": len({s["machine"] for s in pick}),
                         "error": typical([(s["machine"], s["ratio"]) for s in pick]),
                         "no_load": typical([(s["machine"], 1 / s["measured"]) for s in pick])}
    main_ = result["primary"]
    result["passed"] = main_["error"] <= PASS_AT and main_["error"] < main_["no_load"]
    return result


def report(rows: list[dict]) -> str:
    ev = evaluate(rows)
    p, seen, found = ev["primary"], ev["seen"], ev["sweeps"]
    machines = defaultdict(list)
    for s in found:
        machines[s["machine"]].append(s)
    comparable = {r["source"] for r in rows if not r.get("not_comparable")}
    m6_name = "Mac mini M6 32 GB"
    m6_points = {u: math.exp(stats.mean(math.log(r["j_per_token"]) for r in rows
                                        if r["machine"] == m6_name and r["model"] == "Qwen4-35B-A3B" and r["users"] == u
                                        and not r.get("not_comparable")))
                 for u in (1, 4, 16)}
    sec_no_m6 = typical([(s["machine"], s["ratio"]) for s in found if s["group"] == "secondary" and s["machine"] != m6_name])
    out = [
        "# Does Gramly predict how load changes energy per token?", "",
        f"**The test {'passed' if ev['passed'] else 'failed'}.** On {p['n']} new sweeps without speculative drafting, the predicted fall in energy per token "
        f"was off by **{p['error']:.2f} times** on average. The pass mark was {PASS_AT}. Ignoring load would be off by {p['no_load']:.1f} times.", "",
        "The rule was committed before these sweeps were scored. It is at the top of `scripts/validate_load_scaling.py`.", "",
        "| Group | Sweeps | Machines | Typical error | If load is ignored |", "|---|---:|---:|---:|---:|",
        *(f"| {label} | {ev[g]['n']} | {ev[g]['machines']} | {ev[g]['error']:.2f}× | {ev[g]['no_load']:.1f}× |" for g, label in (
            ("primary", "**New, no drafting (the test)**"), ("secondary", "New, drafting on or unclear"), ("seen", "Already seen when the claim was made"))), "",
        "Typical error is averaged within each machine and then across machines.", "",
        "## By machine", "", "| Machine | Sweeps | Measured fall | Predicted fall | Predicted ÷ measured |", "|---|---:|---|---|---|",
    ]

    def span(values):
        lo, hi = min(values), max(values)
        return f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f} to {hi:.1f}"

    for name, group in sorted(machines.items(), key=lambda kv: typical([("", s["ratio"]) for s in kv[1]])):
        out.append(f"| {name} | {len(group)} | {span([s['measured'] for s in group])} | {span([s['predicted'] for s in group])} | {span([s['ratio'] for s in group])} |")
    out += [
        "", "## What this means", "",
        f"- Gramly overstates the fall on {sum(s['ratio'] > 1 for s in found)} of {len(found)} sweeps.",
        "- Errors are smallest on NVIDIA machines and largest on Macs. This split was noticed after scoring, so treat it as a lead and not a finding.",
        f"- On the {m6_name} secondary sweep, energy per token falls from {m6_points[1]:.2f} J/token at 1 user to {m6_points[4]:.2f} at 4 users, "
        f"then rebounds to {m6_points[16]:.2f} at 16 users (the data do not establish the cause). Leaving out that sweep lowers secondary typical error "
        f"from {ev['secondary']['error']:.2f}× to {sec_no_m6:.2f}×; we keep it in the table.",
        f"- The earlier close match ({seen['error']:.2f}×) holds on the {seen['n']} sweeps that suggested it. It does not carry over to new machines and engines.",
        "- Do not use Gramly's batch setting to compare load levels on Apple hardware.",
        "- Nothing here tests data-centre servers. For those see the [light load report](Light%20load%20validation.md).", "",
        "## Every sweep", "",
        "| Group | Machine | Model | Engine | Drafter | Workload | Input tokens | Users | Measured fall | Predicted fall | Ratio |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
        *(f"| {s['group']} | {s['machine']} | {s['model']} | {s['engine']} | {s['drafter']} | {s['workload']} | {s['input_tokens'] or 'n/a'} | "
          f"1 to {s['users']} | {s['measured']:.2f}× | {s['predicted']:.2f}× | {s['ratio']:.2f} |" for s in found), "",
        "## Limits", "",
        f"- The test has only {p['n']} sweeps on {p['machines']} machines. All come from one project, whose authors make the engine.",
        "- Users are not the same as active batch. The estimator is given the user count.",
        "- No small machine has a profile, so the H100 one is used. The test covers the shape of the curve, not its level.",
        "- Smart plugs were not checked against a reference meter.",
        f"- Sweeps are skipped when the model's size is not in its published name. {len(comparable)} projects have comparable rows and {len({s['source'] for s in found})} have eligible sweeps.",
        "- A larger set from another project shaped the original claim. It has no licence, so it is not included or reproduced.", "",
        "Data: [small-machine power table](../data/small_machine_power.json). No estimator coefficient was changed.",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report(json.loads(DATA.read_text(encoding="utf-8"))["rows"])
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Load scaling validation report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
