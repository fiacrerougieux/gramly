#!/usr/bin/env python3
"""How well does the estimate handle long prompts? Uses GPU readings already in data/. Changes no estimate.

    python3 scripts/validate_prompts.py --write | --check

Three checks of the extra energy each prompt token adds: SweetSpot (small dense models), InferenceX (large models,
with every InferenceX row hidden from the estimator) and Tsinghua (the same model at two prompt lengths).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics as stats
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import validate_mlperf_power as mlperf  # noqa: E402
from scripts import validate_sweetspot as sweetspot  # noqa: E402
from scripts import validate_tsinghua as tsinghua  # noqa: E402
from scripts.validate_sweetspot import average, typical  # noqa: E402

REPORT = ROOT / "reports" / "Long prompts.md"
SHORT, LONG, REPLY = 64, 4096, 256        # SweetSpot lengths compared
IX_SHORT, IX_LONG, IX_REPLY = 1000, 8000, 1000
BITS = {"fp4": 4, "fp8": 8, "bf16": 16}
MAVERICK = "meta-llama/llama-4-maverick"
LOAD = f"at_{tc.BATCH}"                   # InferenceX's reading at the load the estimate assumes
TSINGHUA_LOAD = 128                       # the most requests that benchmark ran at once


def small_models(batch: int | None = None) -> dict:
    """Growth from a short to a long prompt, and extra energy per prompt token over the reading, by model."""
    readings = json.loads(sweetspot.READINGS.read_text(encoding="utf-8"))["models"]
    grew, read_grew, extra = [], [], {}
    for name, (model, size) in sweetspot.MODELS.items():
        seen = {(i, o): j for i, o, j, _ in readings[name]}
        a, b = (sweetspot.predict(model, size, i, REPLY, batch=batch)[1] for i in (SHORT, LONG))
        c, d = seen[SHORT, REPLY], seen[LONG, REPLY]
        grew.append(b / a)
        read_grew.append(d / c)
        extra[name] = (b - a) / (d - c)
    return {"grew": stats.median(grew), "read_grew": stats.median(read_grew), "extra": extra}


def large_models() -> list[dict]:
    """InferenceX pairs at 1k and 8k prompts, against the estimate made without any InferenceX row.

    The estimate assumes 64 requests at once, so mixture-of-experts rows use the reading at that load. The Llama
    rows record no load, so they keep the 10th and 25th percentiles of their sweeps.
    """
    table = tc.INFERENCEX_POWER
    found = []
    with patch.object(tc, "INFERENCEX_POWER", {}):
        for model, entry in table.items():
            pairs: dict = defaultdict(dict)
            for r in entry["rows"]:
                pairs[r["gpu_family"], r["precision"], r["basis"]][r["scenario"]] = r
            total, active = tc.MODELS[model]
            for (gpu, precision, basis), q in pairs.items():
                if len(q) < 2:
                    continue
                bits = BITS[precision]
                l_star, _ = tc.model_context_profile(model, total, active)
                a, b = (tc.estimate_it_energy(model, None, total, active, IX_REPLY, i, 0, tc._pred_duration_s(active, IX_REPLY, i, 0, bits, l_star),
                                              bits, "user", False, hardware=gpu, apply_idle=False)["it_wh_mid"] * 3600 / IX_REPLY / tc.IT_TO_GPU_RATIO
                        for i in (IX_SHORT, IX_LONG))
                short, long = q["1k/1k"], q["8k/1k"]
                moe = active < 0.99 * total
                keys = (LOAD,) if moe else ("p10", "p25")
                found.append({"model": model, "moe": moe, "gpu": gpu, "precision": precision, "sensor": basis == "gpu_measured",
                              **({"long": b / long[f"gpu_j_{LOAD}"]} if moe else {}),
                              **{k: (b - a) / (long[f"gpu_j_{k}"] - short[f"gpu_j_{k}"]) for k in keys}})
    return found


def by_model(rows: list[dict], key: str) -> dict[str, float]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r[key])
    return {m: average(v) for m, v in groups.items()}


def leave_one_out(ratios: dict[str, float]) -> dict[str, float]:
    """Each model's ratio after a single correction worked out from the other models."""
    return {m: v / average([x for n, x in ratios.items() if n != m]) for m, v in ratios.items()}


def split(chat: tuple[float, float, float], code: tuple[float, float, float]) -> tuple[float, float]:
    """Joules per prompt token and per reply token, from two (prompt tokens, reply tokens, joules per request)."""
    (i1, o1, e1), (i2, o2, e2) = chat, code
    det = i1 * o2 - i2 * o1
    return (e1 * o2 - e2 * o1) / det, (i1 * e2 - i2 * e1) / det


def two_lengths() -> list[dict]:
    data = tsinghua.load()
    meta, tasks = data["_meta"], defaultdict(dict)
    for r in tsinghua.score(data):
        tasks[r["id"]][r["task"]] = r
    found = []
    for pair in tasks.values():
        def part(key):
            return split(*((meta["input_tokens"][t], tsinghua.reply_tokens(pair[t], meta), pair[t][key] * tsinghua.reply_tokens(pair[t], meta))
                           for t in ("chat", "code")))
        r = pair["chat"]
        est, steady, request = part("mid"), part("steady_j"), part("req_j")
        found.append({"model": r["model"], "id": r["id"], "moe": r["active_b"] < 0.99 * r["total_b"], "method": r["method"],
                      "prompt": est[0] / steady[0], "prompt_request": est[0] / request[0],
                      "reply": est[1] / steady[1], "reply_request": est[1] / request[1]})
    return found


def at_load(requests: int):
    """The estimator with a different number of requests at once as its default."""
    return patch.dict(tc.SERVING_REGIME_BATCH, {"single_node": (requests, (max(1, requests // 2), requests * 2))})


def totals(times: float) -> dict[tuple[str, str], list[float]]:
    """Estimate over reading for whole requests, by runs and load, with the prompt term of mixture-of-experts models multiplied."""
    mixtral = [r for r in mlperf.load() if r["workload"] == "mixtral-8x7b"]
    batches = [r["configured_batch"] for r in mixtral]
    own = []
    with patch.object(tc, "PREFILL_WH_PER_B_ACTIVE_BF16", tc.PREFILL_WH_PER_B_ACTIVE_BF16 * times):
        def maverick():
            return [r["ratio"] for r in tsinghua.score(tsinghua.load()) if r["id"] == MAVERICK]
        for r, batch in zip(mixtral, batches, strict=True):
            with at_load(batch):
                own.append(mlperf.band(r)[1] / mlperf.measured_j(r))
        with at_load(TSINGHUA_LOAD):
            busy = maverick()
        return {
            ("InferenceX, 8,000-token prompts (5 models, readings hidden)", f"{tc.BATCH}, as measured"):
                list(by_model([r for r in large_models() if r["moe"]], "long").values()),
            ("Tsinghua, Llama 4 Maverick", f"{tc.BATCH}, our default"): maverick(),
            ("Tsinghua, Llama 4 Maverick", f"{TSINGHUA_LOAD}, its limit"): busy,
            ("MLPerf whole servers, Mixtral 8x7B", f"{tc.BATCH}, our default"): [mlperf.band(r)[1] / mlperf.measured_j(r) for r in mixtral],
            ("MLPerf whole servers, Mixtral 8x7B", f"{min(batches):,} to {max(batches):,}, its limit"): own,
        }


def report() -> str:
    now, dense = small_models(), small_models(sweetspot.REQUESTS)
    big = [m for m, (_, size) in sweetspot.MODELS.items() if size >= 7]
    ix = large_models()
    moe, llama = [r for r in ix if r["moe"]], [r for r in ix if not r["moe"]]
    extra_moe = by_model(moe, LOAD)
    held = leave_one_out(extra_moe)
    times = 1 / average(list(extra_moe.values()))
    ts = two_lengths()
    mav = next(r for r in ts if r["id"] == MAVERICK)
    before, after = totals(1.0), totals(times)
    extra = list(now["extra"].values())
    return "\n".join([
        "# Long prompts", "", "*Generated by `scripts/validate_prompts.py --write`.*", "",
        "How much energy does each extra prompt token add, and does our estimate match GPU readings? **No estimate changes.**", "",
        f"- **Small dense models: the average is about right.** Extra prompt energy averages {average([now['extra'][m] for m in big]):.2f} times the readings "
        f"for models of 7B to 9B, and {average(extra):.2f} times across all {len(extra)}. Single models range from {min(extra):.2f} to {max(extra):.2f}.",
        f"- **Mixture-of-experts models without readings of their own: too low.** The formula gives {average(list(extra_moe.values())):.2f} times the measured extra energy, about {times:.1f} times too little.",
        "- **We have not corrected it.** Raising the prompt part alone improves total energy on one set of runs and makes it worse on two, where the formula already reads too high.",
        "- **Corrected in January 2027.** We had compared an estimate for 64 requests at once with the middle of each InferenceX sweep, which mostly served fewer. "
        f"That made the formula look too low: 0.53 times the reading for whole requests with 8,000-token prompts, where the same load gives {average(before[next(iter(before))]):.2f}.", "",
        "## Small dense models", "",
        f"SweetSpot ran {len(extra)} models on one H100. This compares prompts of {SHORT} and {LONG:,} tokens with {REPLY} tokens out.", "",
        "| | Growth in energy | Extra energy per prompt token, estimate over reading |", "|---|---:|---:|",
        f"| Readings | {now['read_grew']:.1f}× | |",
        f"| Estimate, default (64 at once) | {now['grew']:.1f}× | {average(extra):.2f}× |",
        f"| Estimate, 1,000 at once | {dense['grew']:.1f}× | {average(list(dense['extra'].values())):.2f}× |", "",
        "The default grows less because it starts too high on short prompts, not because it charges too little for long ones. The [SweetSpot report](SweetSpot%20GPU%20validation.md) "
        "gives 2.1 times for the frozen prediction, which used an older formula for models under 7B.", "",
        "## Large models, with their readings hidden", "",
        "InferenceX ran the same models with prompts of about 1,000 and 8,000 tokens. The estimator normally uses these readings, so we hid all of them and compared the formula alone. "
        f"Both sides are at {tc.BATCH} requests at once.", "",
        "| Model | Pairs | Extra prompt energy, estimate over reading | After a correction from the other models |", "|---|---:|---:|---:|",
        *(f"| {m} | {sum(r['model'] == m for r in moe)} | {extra_moe[m]:.2f}× | {held[m]:.2f}× |" for m in extra_moe),
        f"| **Mixture-of-experts average** | {len(moe)} | **{average(list(extra_moe.values())):.2f}×** | typical error {typical(list(extra_moe.values())):.2f}× to {typical(list(held.values())):.2f}× |",
        "",
        f"For the dense Llama 3.3 70B, our data doesn't record the load, so the mismatch remains. Over {len(llama)} pairs the formula gives {average([r['p10'] for r in llama]):.2f} times the extra energy at the "
        f"10th percentile of each sweep, its busiest end, and {average([r['p25'] for r in llama]):.2f} at the 25th. Those figures also assume GPUs draw their rated power, so they are weak evidence.", "",
        "## A second source", "",
        "Tsinghua ran each model with 580 and 2,000 prompt tokens. Two runs give two equations, so we can split prompt energy from reply energy. This assumes each token costs the same in both runs. "
        "We show it for the benchmark's steady-state and request-only energy.", "",
        "| Model | Type | Prompt, estimate over reading (steady / request) | Reply (steady / request) | Estimate built from |", "|---|---|---:|---:|---|",
        *(f"| {r['model']} | {'Mixture of experts' if r['moe'] else 'Dense'} | {r['prompt']:.2f}× / {r['prompt_request']:.2f}× | "
          + (f"{r['reply']:.2f}× / {r['reply_request']:.2f}×" if r["id"] != "sbintuitions/sarashina2.2-3b" else "no valid split") + f" | {r['method']} |" for r in ts), "",
        f"Only Llama 4 Maverick uses the formula tested above. Its prompt energy is {mav['prompt']:.2f} to {mav['prompt_request']:.2f} times the reading, and its reply energy {mav['reply_request']:.2f} to {mav['reply']:.2f} times. "
        "That supports the finding, but it is one model. "
        f"The dense models read low here too, at {average([r['prompt'] for r in ts if not r['moe']]):.2f} to {average([r['prompt_request'] for r in ts if not r['moe']]):.2f} times on average. "
        "Every model was spread across eight GPUs in this test, which may add prompt energy that one GPU would not use. "
        "The two gpt-oss-120b results disagree, so two runs are a weak basis for any single model.", "",
        "## Why we did not correct it", "",
        f"We tried multiplying the prompt part by {times:.1f}. The table shows total energy, as estimate over reading.", "",
        "| Runs | Requests at once in the estimate | Now | With the correction |", "|---|---|---:|---:|",
        *(f"| {k[0]} | {k[1]} | {average(before[k]):.2f}× | {average(after[k]):.2f}× |" for k in before), "",
        "The Tsinghua and MLPerf servers were allowed more than 64 requests at once, so we score them at both loads. Their limits are the most they could run, not what they averaged. "
        "The formula reads closer at the limit, and the correction still makes both worse.", "",
        "A fair fix has to change the prompt and reply parts together. We have used all these readings now, so it also needs new ones to test it: "
        "one mixture-of-experts model on a metered server, at several prompt lengths with the reply length fixed.", "",
        "**Later test:** the [GB300 report](GB300%20validation.md) tries an earlier version of this correction, 2.5 times, on new GPU readings. It helps the formula but not the default estimate, so it is still not applied.", "",
        "## Who this affects", "",
        "Models of this type that have no InferenceX readings and use the expert-routing formula, on requests with long prompts that are not cached. "
        "Their prompt energy is probably too low. Models with their own readings already follow them. For dense models the evidence is mixed: about right on one H100, too low across eight.", "",
        "## Limits", "",
        "- GPU energy only. No whole-server reading varies the prompt length alone.",
        "- InferenceX's reading at 64 requests is the median over the setups it tested. They can differ between the two prompt lengths, in GPU count for example, so the difference includes more than prompt energy.",
        "- The ELF readings remain sealed. They cover one decode step, so they cannot test prompts.",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = report()
    if a.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Long prompts report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
