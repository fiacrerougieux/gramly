"""Score the default estimator's GPU energy against Tsinghua's October 2026 benchmark.

The benchmark reads GPU sensors only, so this tests the GPU part of the estimate and not whole-server energy.

    python3 scripts/validate_tsinghua.py --check
    python3 scripts/validate_tsinghua.py --write
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics as stats
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402

DATA = ROOT / "data/tsinghua_gpu_energy.json"
MLENERGY = ROOT / "data/mlenergy_v3.json"
REPORT = ROOT / "reports/Tsinghua GPU validation.md"
TASKS = {"chat": "Chat", "code": "Code completion"}
GPT_OSS = "openai/gpt-oss-120b"


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def reply_tokens(row: dict, meta: dict) -> float:
    """Output tokens per request, from full-cycle energy and energy per token."""
    return row["cycle_kj"] * 1000 / row["cycle_j"] / meta["requests"][row["task"]]


def predict(row: dict, meta: dict) -> dict:
    """GPU joules per output token at the default batch. The band keeps the estimator's server-overhead spread."""
    return gpu_band(row["id"], row["total_b"], row["active_b"], row["bits"], reply_tokens(row, meta), meta["input_tokens"][row["task"]])


def gpu_band(model: str, total: float, active: float, bits: int, out: float, given: float) -> dict:
    ls, _ = tc.model_context_profile(model, total, active)
    est = tc.estimate_it_energy(model, None, total, active, out, given, 0, tc._pred_duration_s(active, out, given, 0, bits, ls),
                                bits, "user", False, hardware="h100", apply_idle=False)
    source = (est["inferencex_row"] or {}).get("gpu_family") if "gpu_measured" in est["energy_basis"] else None
    server = tc.hw_it_to_gpu_ratio(source) if source else tc.IT_TO_GPU_RATIO
    low, mid, high = (est[f"it_wh_{q}"] * 3600 / out / server for q in ("low", "mid", "high"))
    return {"low": low, "mid": mid, "high": high, "source": source, "method": est["energy_method"]}


def score(data: dict) -> list[dict]:
    meta = data["_meta"]
    result = []
    for row in data["rows"]:
        if row["active_b"] is not None:
            p = predict(row, meta)
            req_j = row["cycle_j"] * row["request_kj"] / row["cycle_kj"]
            result.append({**row, **p, "ratio": p["mid"] / row["steady_j"], "inside": p["low"] <= row["steady_j"] <= p["high"],
                           "req_j": req_j, "req_ratio": p["mid"] / req_j, "req_inside": p["low"] <= req_j <= p["high"]})
    return result


def with_medians():
    """The estimator as it was when it read InferenceX's median over all loads, not the reading at 64 requests."""
    old = {m: {**e, "rows": [{k: v for k, v in r.items() if not k.endswith(f"_at_{tc.BATCH}")} for r in e["rows"]]}
           for m, e in tc.INFERENCEX_POWER.items()}
    return patch.object(tc, "INFERENCEX_POWER", old)


def typical(ratios: list[float]) -> float:
    return math.exp(stats.mean(abs(math.log(r)) for r in ratios))


def bias(ratios: list[float]) -> float:
    return math.exp(stats.mean(math.log(r) for r in ratios))


def rank_agreement(rows: list[dict], key: str = "steady_j") -> float:
    """Spearman's correlation. Python 3.11 has no ranked option, and these values have no ties."""
    def ranks(values):
        order = sorted(values)
        return [order.index(v) for v in values]
    return stats.correlation(ranks([r["mid"] for r in rows]), ranks([r[key] for r in rows]))


def mlenergy_gpt_oss() -> dict[int, float]:
    """ML.ENERGY's lowest H100 reading for gpt-oss-120b at each sequence limit."""
    found: dict[int, float] = {}
    for r in json.loads(MLENERGY.read_text(encoding="utf-8"))["rows"]:
        if r["openrouter_id"] == GPT_OSS and r["gpu_model"] == "H100":
            n = r["max_num_seqs"]
            found[n] = min(found.get(n, math.inf), r["energy_per_token_joules"])
    return found


def mlenergy_ratios() -> list[float]:
    """Default estimate over the reading, for each ML.ENERGY gpt-oss-120b run on H100s with 16 to 256 at once."""
    return [gpu_band(GPT_OSS, *tc.MODELS[GPT_OSS], 4, r["avg_output_len"], 300)["mid"] / r["energy_per_token_joules"]
            for r in json.loads(MLENERGY.read_text(encoding="utf-8"))["rows"]
            if r["openrouter_id"] == GPT_OSS and r["gpu_model"] == "H100" and 16 <= r["max_num_seqs"] <= 256]


def report(data: dict) -> str:
    rows = score(data)
    other = mlenergy_ratios()
    with with_medians():
        old, old_other = score(data), mlenergy_ratios()
    by = {t: [r for r in rows if r["task"] == t] for t in TASKS}
    ratios = [r["ratio"] for r in rows]
    req_ratios = [r["req_ratio"] for r in rows]
    rest = [r["ratio"] for r in rows if r["id"] != GPT_OSS]
    oss = [r for r in rows if r["id"] == GPT_OSS]
    old_oss = [r["ratio"] for r in old if r["id"] == GPT_OSS]
    ml = mlenergy_gpt_oss()
    table = {r["gpu_family"]: r for r in tc.INFERENCEX_POWER[GPT_OSS]["rows"] if r["scenario"] == "1k/1k"}
    cycle = {t: stats.median(r["cycle_kj"] / r["request_kj"] for r in data["rows"] if r["task"] == t) for t in TASKS}

    def summary(label, pick, ratio_key="ratio", inside_key="inside", measure_key="steady_j"):
        x = [r[ratio_key] for r in pick]
        return (f"| {label} | {len(pick)} | {typical(x):.2f}× | {bias(x):.2f}× | "
                f"{sum(r[inside_key] for r in pick)} of {len(pick)} | {rank_agreement(pick, measure_key):.2f} |")

    out = [
        "# Gramly's GPU energy against Tsinghua's benchmark", "",
        f"On {len(rows)} runs of {len({r['model'] for r in rows})} open models, the default is typically off by **{typical(ratios):.1f} times** "
        f"and averages {bias(ratios):.1f} times the measured GPU energy. {sum(r['inside'] for r in rows)} of {len(rows)} readings fall inside its range.", "",
        "**This covers GPU energy only, on one server.** The benchmark did not measure the rest of the server, "
        "so these runs do not count towards the [whole-server results](MLPerf%20power%20validation.md).", "",
        "| Workload | Runs | Typical error | Average ratio | Inside range | Rank agreement |", "|---|---:|---:|---:|---:|---:|",
        *(summary(TASKS[t], by[t]) for t in TASKS), "",
        "Average ratio is estimate divided by reading, so above 1 means too high. Rank agreement is Spearman's correlation: 1 means the models are in the same order.", "",
        "### Request-only energy sensitivity", "",
        f"The headline uses the paper's steady-state figure. Using request-only GPU energy per token (`cycle_j × request_kj ÷ cycle_kj`), "
        f"typical error across all {len(rows)} runs is **{typical(req_ratios):.2f}×** (vs {typical(ratios):.2f}× steady-state) "
        f"and **{sum(r['req_inside'] for r in rows)} of {len(rows)}** readings fall inside the default range (vs {sum(r['inside'] for r in rows)} of {len(rows)}). "
        "We keep steady-state as the headline rather than switching after seeing the smaller error.", "",
        "| Workload (request-only) | Runs | Typical error | Average ratio | Inside range | Rank agreement |", "|---|---:|---:|---:|---:|---:|",
        *(summary(TASKS[t], by[t], "req_ratio", "req_inside", "req_j") for t in TASKS), "",
        "## Every run", "",
        "| Model | Workload | Measured J/token | Default low / mid / high | Default ÷ measured | Estimate built from |", "|---|---|---:|---|---:|---|",
        *(f"| {r['model']} | {TASKS[r['task']]} | {r['steady_j']:.3f} | {r['low']:.2f} / {r['mid']:.2f} / {r['high']:.2f} | {r['ratio']:.2f} | "
          f"{r['method']}{' (' + r['source'].upper() + ')' if r['source'] else ''} |" for r in sorted(rows, key=lambda r: (r["task"], -r["ratio"]))), "",
        "## Why the default fell in January 2027", "",
        f"InferenceX tests each chip at many loads. The default used to take the median over all of them, and many of those serve few users fast. "
        f"It now takes the reading at {tc.BATCH} requests at once, the load we say we assume. "
        f"On these runs the average ratio went from {bias([r['ratio'] for r in old]):.2f} to {bias(ratios):.2f} and typical error from {typical([r['ratio'] for r in old]):.2f} to {typical(ratios):.2f} times. "
        "We knew these readings before making the change, so this is not a blind test.", "",
        f"gpt-oss-120b moved most. The measured table has no H100 row for it, so the estimator scales one from the {oss[0]['source'].upper()}, "
        f"where the reading falls from {table['h200']['gpu_j_p50']:.2f} J/token at the median to {table['h200'][f'gpu_j_at_{tc.BATCH}']:.2f} at {tc.BATCH} requests. "
        f"The default was {min(old_oss):.1f} to {max(old_oss):.1f} times Tsinghua's reading and is now {min(r['ratio'] for r in oss):.1f} to {max(r['ratio'] for r in oss):.1f} times. "
        f"ML.ENERGY reads {ml[64]:.2f} on H100s at 64 sequences and {ml[128]:.2f} at 128. Against its {len(other)} runs with 16 to 256 requests at once, "
        f"the average ratio went from {bias(old_other):.1f} to {bias(other):.1f}.", "",
        f"Before that, until December 2026, the estimator scaled this model from a 4-bit run on an AMD MI325X, which reads {table['mi325x']['gpu_j_p50']:.2f} J/token at the median. "
        "That chip handles 4-bit weights in software, so its run now only answers for its own chip.", "",
        f"Without gpt-oss-120b, typical error is {typical(rest):.2f} times.", "",
        "## Starting and stopping the server", "",
        f"Counting startup and shutdown, GPU energy was a median {cycle['chat']:.1f} times the request energy for chat ({data['_meta']['requests']['chat']} requests) "
        f"and {cycle['code']:.1f} times for code ({data['_meta']['requests']['code']:,} requests). "
        "The estimator leaves this out. It matters for short jobs on a server started for them, not for a service that stays up.", "",
        "## Method and limits", "",
        "- Measured values in the headline are the paper's steady-state GPU joules per output token; request-only GPU energy (`cycle_j × request_kj ÷ cycle_kj`) is shown alongside it.",
        "- The default uses its usual batch of 64 on an H100. The benchmark allowed up to 128 active sequences, and does not report how many ran.",
        "- Input length is the paper's average per workload. Reply length is worked out from its energy totals.",
        "- To get GPU energy, the default is divided by its own server-to-GPU ratio. Its range still includes the spread in that ratio, so it is slightly wide.",
        "- All models ran across eight GPUs, which wastes energy on the smallest ones. Each setting ran once.",
        "- DeepSeek-V4-Flash is left out because its model card gives no active parameter count. Image runs are left out because the estimator has no image tokens.",
        "- The runs were seen before this report was written, so it describes past fit and is not a blind test.",
        "- No estimator coefficient was changed.", "",
        "Source: [Tsinghua University, Benchmark 1.5](https://aitra.ai/assets/research/Tsinghua-LLM-Inference-Energy-Efficiency-Benchmark-1.5-EN-2026-10.pdf), October 2026 "
        "([methods](https://www.aitra.ai/benchmark/results/tsinghua-1-5/methodology)). Data: [cited figures](../data/tsinghua_gpu_energy.json).",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report(load())
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Tsinghua GPU validation report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
