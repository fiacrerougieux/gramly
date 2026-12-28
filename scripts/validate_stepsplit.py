#!/usr/bin/env python3
"""External validation: how the estimator splits a measured batch's GPU energy among its requests.

Source: JouleShare StepSplit (rocky-lq/LLM-Energy-Attribution @ 70cf904, MIT). One NVIDIA H100
running Qwen2.5-7B-Instruct under vLLM: 16 groups of 8 requests, each group run under static and
continuous batching, and the measured busy GPU energy of all 255 nonempty subsets of each group.

The reference split is the exact Shapley value of each request over those measured subsets: its
average marginal energy over every admission order. The sensor measures the group; the Shapley split
is a declared accounting choice, not a measurement of any single request.

Two metrics per batching regime, groups weighted equally:
  * share error: normalize the 8 predicted and the 8 reference values separately and take the
    L1 distance (0 = exact, 2 = disjoint). Half of it is the fraction of the batch's energy that
    would have to move between requests to match the reference.
  * total ratio: sum of the 8 predicted GPU energies over the measured energy of the full group.
    Reported as evidence only. The measured value is busy energy (idle power subtracted), so it is
    not the same boundary as the estimator's GPU term.

The same subsets show what skipping a request saves: the energy of the full group minus the energy of
the group without it, against the share it is charged. The authors' calibration runs, batches of
identical requests, show how that changes from 1 to 256 requests at once.

This is a single-model, single-GPU stress test. It does not justify a fleet-wide correction and
must not be used to retune the production batch default.

Run:
    python3 scripts/validate_stepsplit.py            # score from the vendored data (offline)
    python3 scripts/validate_stepsplit.py --json
    python3 scripts/validate_stepsplit.py --check    # is reports/Shared batch check.md current?
    python3 scripts/validate_stepsplit.py --write
    python3 scripts/validate_stepsplit.py --refresh  # re-download the pinned files and re-vendor
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

DATA_PATH = ROOT / "data" / "stepsplit_h100_qwen2.5-7b.json"
REPO = "rocky-lq/LLM-Energy-Attribution"
COMMIT = "70cf9043bd57daef76b59c47148a5e8fd584e09b"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/stepsplit/data/groups/h100_qwen2.5-7b"
FILES = RAW.removesuffix("/groups/h100_qwen2.5-7b")
CALIBRATION = "calibration/h100_qwen2.5-7b.jsonl"
REPORT = ROOT / "reports" / "Shared batch check.md"
REGIMES = ("static", "continuous")
TRACES = ("azure_code", "azure_conv", "burstgpt_conv", "mooncake_tool")
GROUPS_PER_TRACE = 4
N = 8

# Qwen2.5-7B-Instruct: 7.61B parameters (dense), BF16 weights; KV bytes per token from config.json
# (28 layers x 4 KV heads x 128 head dim x 2 (K, V) x 2 bytes).
QWEN_TOTAL_B = 7.61
QWEN_KV_BYTES_PER_TOK = 28 * 4 * 128 * 2 * 2  # 57,344

# The upstream token baseline: energy proportional to input + 5 x output tokens.
TOKEN_BASELINE_OUTPUT_WEIGHT = 5


# --- data -----------------------------------------------------------------------------------------

def refresh(path: Path = DATA_PATH) -> dict:
    """Download the 32 pinned group files and write the reduced, hashed copy this check reads."""
    groups, files = [], {}
    for regime in REGIMES:
        for trace in TRACES:
            for g in range(GROUPS_PER_TRACE):
                name = f"{regime}/{trace}_g{g:02d}.json"
                with urllib.request.urlopen(f"{RAW}/{name}", timeout=60) as r:
                    raw = r.read()
                files[name] = hashlib.sha256(raw).hexdigest()
                d = json.loads(raw)
                if d.get("regime") != regime or d.get("trace") != trace:
                    raise ValueError(f"{name}: regime/trace mismatch")
                sub = d["subset_busy_energy_j"]
                if len(d["requests"]) != N or len(sub) != 2 ** N - 1:
                    raise ValueError(f"{name}: expected {N} requests and {2 ** N - 1} subsets")
                groups.append({
                    "regime": regime,
                    "trace": trace,
                    "group": g,
                    "requests": [[q["input_tokens"], q["output_tokens"], q["arrival_s"]]
                                 for q in d["requests"]],
                    # index i holds the subset whose bit mask is i + 1 (bit k = request k)
                    "subset_busy_energy_j": [sub[str(m)] for m in range(1, 2 ** N)],
                })
    from scripts.validate_scheduler import CALIBRATION_SHA, calibration_energy  # it imports this module
    with urllib.request.urlopen(f"{FILES}/{CALIBRATION}", timeout=60) as r:
        raw = r.read()
    files[CALIBRATION] = hashlib.sha256(raw).hexdigest()
    if files[CALIBRATION] != CALIBRATION_SHA:
        raise ValueError(f"{CALIBRATION}: unexpected SHA-256")
    runs = [json.loads(line) for line in raw.splitlines()]
    identical = [[q["p"][0], q["d"][0], q["m"], round(e, 4)]
                 for q, e in zip(runs, calibration_energy(runs), strict=True)]
    out = {
        "_meta": {
            "source": f"https://github.com/{REPO}/tree/{COMMIT}/stepsplit/data",
            "commit": COMMIT,
            "license": "MIT",
            "gpu": "NVIDIA H100",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "engine": "vLLM",
            "retrieved": dt.date.today().isoformat(),
            "fields": {
                "requests": "[input_tokens, output_tokens, arrival_s] per request",
                "subset_busy_energy_j": "measured busy GPU energy (J) of subset mask i+1, bit k = request k",
                "identical_batches": "[input_tokens, output_tokens, requests at once, busy GPU energy (J)] per static "
                                     "run of identical requests, with idle and host stalls removed as in the study",
            },
            "upstream_sha256": files,
        },
        "groups": groups,
        "identical_batches": identical,
    }
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    return out


def load(path: Path = DATA_PATH) -> dict:
    return json.loads(path.read_text())


# --- reference split ------------------------------------------------------------------------------

def shapley(subset_energy: list[float], n: int = N) -> list[float]:
    """Exact Shapley value of each of n players; subset_energy[m-1] is the value of bit mask m."""
    def v(mask: int) -> float:
        return subset_energy[mask - 1] if mask else 0.0
    w = [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)]
    phi = [0.0] * n
    for i in range(n):
        bit = 1 << i
        for mask in range(2 ** n):
            if mask & bit:
                continue
            phi[i] += w[bin(mask).count("1")] * (v(mask | bit) - v(mask))
    return phi


def share_error(pred: list[float], ref: list[float]) -> float:
    """L1 distance between the two vectors after each is normalized to sum to one."""
    sp, sr = sum(pred), sum(ref)
    return sum(abs(p / sp - r / sr) for p, r in zip(pred, ref))


# --- what skipping saves --------------------------------------------------------------------------

def skipped_saving(subset_energy: list[float], k: int = 1, n: int = N) -> float:
    """Energy saved by leaving out k of n requests, over their Shapley share, across every choice of k.

    Each request is in comb(n - 1, k - 1) of those choices, so the shares sum to that many full groups.
    """
    full = subset_energy[-1]
    saved = sum(full - (subset_energy[(2 ** n - 1 ^ m) - 1] if k < n else 0.0)
                for m in range(1, 2 ** n) if m.bit_count() == k)
    return saved / (math.comb(n - 1, k - 1) * full)


def halving_saving(data: dict, output: int = 256) -> dict[int, list[float]]:
    """For each batch of identical requests: energy saved by halving it, over half its energy.

    One value per prompt length, using only the lengths run at every batch size. Identical requests have identical shares, so half the batch is charged half.
    """
    runs: dict[tuple[int, int], list[float]] = {}
    for p, d, m, e in data["identical_batches"]:
        if d == output:
            runs.setdefault((p, m), []).append(e)
    mean = {key: statistics.fmean(v) for key, v in runs.items()}
    sizes = {m for _, m in mean}
    lengths = {p for p, _ in mean if all((p, m) in mean for m in sizes)}
    out: dict[int, list[float]] = {}
    for (p, m), e in sorted(mean.items()):
        if m > 1 and p in lengths:
            out.setdefault(m, []).append((e - mean[p, m // 2]) / (e / 2))
    return out


# --- candidate rules ------------------------------------------------------------------------------

def token_baseline(requests: list[list[float]]) -> list[float]:
    return [i + TOKEN_BASELINE_OUTPUT_WEIGHT * o for i, o, _ in requests]


def plain_tokens(requests: list[list[float]]) -> list[float]:
    return [i + o for i, o, _ in requests]


def local_dense_j(requests: list[list[float]], batch: int) -> list[float]:
    """This project's GPU term for each request, in joules, at an assumed batch size."""
    return [3600.0 * tc.energy(QWEN_TOTAL_B, QWEN_TOTAL_B, int(o), 0.0, quant_bits=16,
                               uncached_in_tokens=int(i), batch=batch,
                               kv_bytes_per_tok=QWEN_KV_BYTES_PER_TOK).gpu_wh
            for i, o, _ in requests]


def rules() -> dict:
    return {
        "plain_tokens": ("Plain token count, input + output", plain_tokens),
        "token_baseline": ("Upstream token baseline, input + 5 x output", token_baseline),
        "local_b1": ("Local dense GPU estimate, assumed batch 1", lambda r: local_dense_j(r, 1)),
        "local_b8": ("Local dense GPU estimate, assumed batch 8", lambda r: local_dense_j(r, 8)),
        "local_b64": ("Local dense GPU estimate, assumed batch 64", lambda r: local_dense_j(r, 64)),
    }


# --- scoring --------------------------------------------------------------------------------------

def score(data: dict | None = None) -> dict:
    data = data or load()
    out: dict = {"commit": data["_meta"]["commit"], "regimes": {}}
    for regime in REGIMES:
        groups = [g for g in data["groups"] if g["regime"] == regime]
        per_rule = {}
        for key, (label, fn) in rules().items():
            errs, ratios, by_trace = [], [], {}
            for g in groups:
                ref = shapley(g["subset_busy_energy_j"])
                pred = fn(g["requests"])
                e = share_error(pred, ref)
                errs.append(e)
                by_trace.setdefault(g["trace"], []).append(e)
                if key.startswith("local"):
                    ratios.append(sum(pred) / g["subset_busy_energy_j"][-1])
            per_rule[key] = {
                "label": label,
                "share_error": statistics.fmean(errs),
                "energy_moved": statistics.fmean(errs) / 2,
                "share_error_by_trace": {t: statistics.fmean(v) for t, v in sorted(by_trace.items())},
                "total_ratio_median": statistics.median(ratios) if ratios else None,
                "total_ratio_range": [min(ratios), max(ratios)] if ratios else None,
            }
        single = [skipped_saving(g["subset_busy_energy_j"]) for g in groups]
        out["regimes"][regime] = {
            "n_groups": len(groups), "rules": per_rule,
            "skip_one": {"mean": statistics.fmean(single), "range": [min(single), max(single)],
                         "by_trace": {t: statistics.fmean(x for x, g in zip(single, groups) if g["trace"] == t) for t in TRACES}},
            "skip_k": {k: statistics.fmean(skipped_saving(g["subset_busy_energy_j"], k) for g in groups)
                       for k in range(1, N + 1)},
        }
    out["halving"] = halving_saving(data)
    return out


TRACE_NAMES = {"azure_code": "Azure code", "azure_conv": "Azure chat", "burstgpt_conv": "BurstGPT chat", "mooncake_tool": "Mooncake tools and agents"}


def report(res: dict) -> str:
    s, c = res["regimes"]["static"], res["regimes"]["continuous"]
    half = res["halving"]
    pct = "{:.0%}".format
    names = {"plain_tokens": "Plain token count (input + output)", "token_baseline": "Output tokens count five times",
             "local_b8": "Our formula, told eight at once", "local_b64": "Our formula, usual batch of 64"}
    out = [
        "# Shared batch check", "",
        "Generated by `scripts/validate_stepsplit.py --write`.", "",
        "When requests share a GPU, two questions have different answers. What share of the energy is each request charged? "
        "And how much would skipping it save?", "",
        f"**Skipping one request saves less than its share.** With eight requests at once on one H100, leaving one out saved on average "
        f"{pct(s['skip_one']['mean'])} of its share when all started together, and {pct(c['skip_one']['mean'])} when they arrived half a second apart. "
        "The GPU reads the model's weights at every step, whoever else is there. Shares are right for dividing a total. "
        "They overstate what one skipped request saves.", "",
        "## What skipping one request saves", "",
        "Energy saved, as a percentage of the share charged. Each row averages four groups of eight real request sizes.", "",
        "| Requests from | Start together | Arrive 0.5 s apart |", "|---|---:|---:|",
    ]
    out += [f"| {TRACE_NAMES[t]} | {pct(s['skip_one']['by_trace'][t])} | {pct(c['skip_one']['by_trace'][t])} |" for t in TRACES]
    out += [
        f"| **All 16 groups** | **{pct(s['skip_one']['mean'])}** | **{pct(c['skip_one']['mean'])}** |",
        f"| Lowest and highest group | {pct(s['skip_one']['range'][0])} to {pct(s['skip_one']['range'][1])} | "
        f"{pct(c['skip_one']['range'][0])} to {pct(c['skip_one']['range'][1])} |", "",
        "Short code replies barely overlap when they arrive apart, so skipping one saves nearly all of its share.", "",
        "## Skipping more requests saves more", "",
        "| Skipped, out of eight | " + " | ".join(str(k) for k in (1, 2, 4, 6, 8)) + " |",
        "|---|" + "---:|" * 5,
    ]
    out += [f"| {label} | " + " | ".join(pct(x["skip_k"][k]) for k in (1, 2, 4, 6, 8)) + " |"
            for label, x in (("Start together", s), ("Arrive 0.5 s apart", c))]
    out += [
        "", "## Busier servers", "",
        "The same study ran batches of identical requests with 256 output tokens. This is what halving the batch saves, "
        "as a percentage of the half that is dropped. It averages the two prompt lengths run at every size, 128 and 512 tokens.", "",
        "| Requests at once | " + " | ".join(str(m) for m in half) + " |", "|---|" + "---:|" * len(half),
        "| Saved | " + " | ".join(pct(statistics.fmean(v)) for v in half.values()) + " |", "",
        "On fuller servers the fixed work is spread thin, so savings move back towards the share. Our default assumes 64 requests at once. "
        "Identical requests all finish together, so dropping some never shortens the run. Real mixes behave differently.", "",
        "## How well we split a batch", "",
        "The reference is the Shapley value: a request's average added energy over every order the eight could join in. "
        "It is an accounting choice, not a reading of one request. The table shows how much of the energy each rule gives to the wrong requests.", "",
        "| Rule | Start together | Arrive 0.5 s apart |", "|---|---:|---:|",
    ]
    out += [f"| {label} | {pct(s['rules'][k]['energy_moved'])} | {pct(c['rules'][k]['energy_moved'])} |" for k, label in names.items()]
    out += [
        "", "Told how many requests run at once, our formula splits better than either token rule. At its usual batch of 64 it does slightly worse than "
        "counting output tokens five times, but only eight requests ran here.", "",
        "## Limits", "",
        "- One 7.6B dense model on one H100. A mixture-of-experts model shares its weight reads differently.",
        "- GPU energy only. The host's power hardly changes when one request is skipped, so whole-server savings are probably smaller.",
        "- Idle power is counted while the GPU works and left out otherwise. A server that stays on keeps drawing it, so real savings are smaller again.",
        "- Over months, less demand can mean fewer servers. These short runs cannot show that.",
        "- Differences between two runs are noisy. A few single requests appear to save less than nothing, so we report group averages.",
        "- Prefix caching was off.",
        "- We had used the eight-request readings before, so this is not a blind test. No estimate changed.", "",
        f"Source: [StepSplit](https://arxiv.org/abs/2611.13802) by Luo et al., the follow-up to [JouleShare](https://arxiv.org/abs/2608.00026). "
        f"[Data](https://github.com/{REPO}/tree/{COMMIT}/stepsplit/data), MIT licence. [Our copy](../data/{DATA_PATH.name}).",
    ]
    return "\n".join(out) + "\n"


def format_table(res: dict) -> str:
    lines = [f"StepSplit H100 Qwen2.5-7B-Instruct @ {res['commit'][:7]}: per-request split of measured batch energy",
             "share error = mean normalized L1 vs exact Shapley reference (0 exact; half = share of energy moved)",
             "",
             f"{'Rule':<46} {'static':>8} {'contin.':>8}   total/measured (median, static | contin.)"]
    for key in rules():
        s = res["regimes"]["static"]["rules"][key]
        c = res["regimes"]["continuous"]["rules"][key]
        tot = ("" if s["total_ratio_median"] is None else
               f"   {s['total_ratio_median']:.2f}x | {c['total_ratio_median']:.2f}x")
        lines.append(f"{s['label']:<46} {s['share_error']:>8.3f} {c['share_error']:>8.3f}{tot}")
    lines.append("")
    lines.append("Skipping one of eight saves, over its share: " + ", ".join(
        f"{x['skip_one']['mean']:.0%} {name}" for name, x in res["regimes"].items()))
    lines.append("Single model, single GPU: a stress test, not a calibration. Do not retune the batch default from it.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refresh", action="store_true", help="re-download the pinned upstream files")
    ap.add_argument("--json", action="store_true", help="print the scores as JSON")
    ap.add_argument("--write", action="store_true", help="write the report")
    ap.add_argument("--check", action="store_true", help="fail if the report is stale")
    args = ap.parse_args(argv)
    data = refresh() if args.refresh else load()
    res = score(data)
    if args.write:
        REPORT.write_text(report(res), encoding="utf-8")
        return 0
    if args.check:
        if REPORT.read_text(encoding="utf-8") != report(res):
            print("Shared batch check report is stale", file=sys.stderr)
            return 1
        return 0
    print(json.dumps(res, indent=2) if args.json else format_table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
