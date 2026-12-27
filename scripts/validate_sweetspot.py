#!/usr/bin/env python3
"""Test the default estimator on GPU energy it has not seen: 13 small models on an H100.

    python3 scripts/validate_sweetspot.py --freeze              # write the predictions, before opening any reading
    python3 scripts/validate_sweetspot.py --import dataset.zip  # reduce the published dataset to one row per setting
    python3 scripts/validate_sweetspot.py --write | --check     # score the frozen predictions

Predictions and scoring rules were committed before the readings were opened. --freeze refuses to replace them.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics as stats
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402

FROZEN = ROOT / "data" / "frozen_predictions.json"
READINGS = ROOT / "data" / "sweetspot_h100.json"
REPORT = ROOT / "reports" / "SweetSpot GPU validation.md"
LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096)
REQUESTS = 1000
ZIP_SHA256 = "bf0db0d401bb4eeb0ae62754eb93cf3368c709314599492fffed0af8484e81c9"
ELF_SHA256 = "a56d497900e86127d34388306dd7c55f04616716b59385c4f0a56fff4108099b"
# Folder in the dataset -> estimator ID and billions of parameters, counted from the published weights.
MODELS = {
    "falcon-rw-7b": ("tiiuae/falcon-rw-7b", 7.782),
    "gemma-2-2b-it": ("google/gemma-2-2b-it", 2.614),
    "gemma-2-9b-it": ("google/gemma-2-9b-it", 9.242),
    "granite-3b-code-base-2k": ("ibm-granite/granite-3b-code-base-2k", 3.483),
    "granite-8b-code-base-4k": ("ibm-granite/granite-8b-code-base-4k", 8.055),
    "Llama-3.1-8B-Instruct": ("meta-llama/llama-3.1-8b-instruct", 8.030),
    "Llama-3.2-1B-Instruct": ("meta-llama/llama-3.2-1b-instruct", 1.236),
    "Llama-3.2-3B-Instruct": ("meta-llama/llama-3.2-3b-instruct", 3.213),
    "opt-1.3b": ("facebook/opt-1.3b", 1.316),
    "opt-2.7b": ("facebook/opt-2.7b", 2.652),
    "opt-6.7b": ("facebook/opt-6.7b", 6.658),
    "Qwen2-1.5B": ("qwen/qwen2-1.5b", 1.544),
    "Qwen2-7B": ("qwen/qwen2-7b", 7.616),
}
RULES = [
    "The reading is GPU joules per output token: Energy (KJ) x 1000 / (requests x output length), prompts included.",
    "Score the 49 input and output lengths run with 1,000 requests for each model. Leave out the extra batch size and request count runs of Llama 3.2 1B. If a setting was run more than once with 1,000 requests, use the largest batch size.",
    "The headline method is the default: 64 requests at once, 16-bit weights, H100. The dataset allowed up to 1,024 at once, so the same estimate at 1,000 is scored beside it and never replaces it.",
    "Typical error is exp(mean |ln(estimate / reading)|). Average ratio is exp(mean ln(estimate / reading)). Every setting counts equally, and every model has the same number.",
    "Also report: readings inside the default range, results by model, results under 7B parameters against the rest, and rank agreement across models at each setting.",
    "Input scaling is energy at 4,096 input tokens divided by energy at 64, with 256 output tokens. Output scaling is energy per output token at 4,096 output tokens divided by 64, with 256 input tokens. Compare the median across models with the estimate.",
    "No estimator number changes because of this score alone.",
]


def predict(model: str, size: float, given: int, out: int, *, batch: int | None = None, hardware: str = "h100") -> list[float]:
    """GPU joules per output token (low, middle, high), as in the Tsinghua comparison."""
    l_star, _ = tc.model_context_profile(model, size, size)
    est = tc.estimate_it_energy(model, None, size, size, out, given, 0, tc._pred_duration_s(size, out, given, 0, 16, l_star),
                                16, "user", False, hardware=hardware, apply_idle=False, batch=batch)
    source = (est["inferencex_row"] or {}).get("gpu_family") if "gpu_measured" in est["energy_basis"] else None
    server = tc.hw_it_to_gpu_ratio(source or hardware) if source or hardware != "h100" else tc.IT_TO_GPU_RATIO
    return [float(f"{est[f'it_wh_{q}'] * 3600 / out / server:.5g}") for q in ("low", "mid", "high")]


def freeze(today: str) -> dict:
    rows = [{"model": name, "input": i, "output": o, "default": predict(mid, size, i, o),
             "at_1000": predict(mid, size, i, o, batch=REQUESTS)[1]}
            for name, (mid, size) in MODELS.items() for i in LENGTHS for o in LENGTHS]
    pair = {hw: predict("elf/llm-decode", 1.208, 1, 256, batch=32, hardware=hw)[1] for hw in ("a100", "l4")}
    return {
        "_meta": {
            "description": "Gramly predictions written before the matching readings were opened.",
            "frozen": today, "gramly_version": tc.__version__,
            "token_carbon_sha256": hashlib.sha256((ROOT / "token_carbon.py").read_bytes()).hexdigest(), "license": "MIT",
        },
        "sweetspot": {"source": "https://doi.org/10.5281/zenodo.18714476", "file_sha256": ZIP_SHA256, "rules": RULES, "rows": rows},
        "elf": {
            "source": "https://doi.org/10.5281/zenodo.22058568", "file_sha256": ELF_SHA256, "status": "sealed",
            "why": "Final test. Do not open the readings until a change to the estimator is ready to be judged.",
            "rules": [
                "Its only language model job is a synthetic 1.2B decode step, so it can test the ratio between two GPUs and not energy per token.",
                "The reading is energy_J_per_step on the L4 divided by the A100: workload llm_decode, batch 32, control_primary rows at each card's highest power cap.",
                "The estimate passes if it is within 1.5 times of that ratio.",
            ],
            "l4_to_a100_gpu_energy": float(f"{pair['l4'] / pair['a100']:.4g}"),
        },
    }


def read_dataset(path: Path) -> dict:
    """One row per scored setting: input and output length, then GPU J per output token and mean GPU watts."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ZIP_SHA256:
        raise SystemExit("This is not the file the predictions were frozen for.")
    models = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in MODELS:
            best: dict[tuple[int, int], dict] = {}
            for r in csv.DictReader(io.StringIO(z.read(f"dataset/{name}/{name}.csv").decode("utf-8-sig"))):
                key = int(r["Input Length"]), int(r["Output Length"])
                if int(r["Number of requests"]) == REQUESTS and int(r["Max Batch Size"]) > int(best.get(key, {}).get("Max Batch Size", 0)):
                    best[key] = r
            models[name] = [[i, o, float(f"{float(r['Energy (KJ)']) * 1000 / REQUESTS / o:.5g}"),
                             round(float(r["Energy (KJ)"]) * 1e6 / float(r["Total Latency"]))]
                            for (i, o), r in sorted(best.items())]
    return {"_meta": {
        "description": "GPU energy for 13 models on one H100 with TensorRT-LLM: 1,000 requests, up to 1,024 at once.",
        "source": "https://doi.org/10.5281/zenodo.18714476", "paper": "https://arxiv.org/abs/2602.05695", "license": "CC-BY-4.0",
        "changes": "Selected the 1,000-request runs, divided energy by output tokens and energy by total latency.",
        "file_sha256": ZIP_SHA256, "columns": ["input_tokens", "output_tokens", "gpu_j_per_output_token", "mean_gpu_w"]}, "models": models}


def typical(ratios: list[float]) -> float:
    return math.exp(stats.mean(abs(math.log(r)) for r in ratios))


def average(ratios: list[float]) -> float:
    return math.exp(stats.mean(math.log(r) for r in ratios))


def score(frozen: dict, readings: dict) -> list[dict]:
    seen = {(m, i, o): (j, w) for m, rows in readings["models"].items() for i, o, j, w in rows}
    out = []
    for r in frozen["sweetspot"]["rows"]:
        j, w = seen[r["model"], r["input"], r["output"]]
        low, mid, high = r["default"]
        out.append({**r, "size": MODELS[r["model"]][1], "read": j, "watts": w, "mid": mid, "ratio": mid / j,
                    "ratio_1000": r["at_1000"] / j, "inside": low <= j <= high})
    return out


def rank_agreement(rows: list[dict]) -> float:
    """Median Spearman correlation across the models, one for each input and output length."""
    def ranks(values):
        order = sorted(values)
        return [order.index(v) + (order.count(v) - 1) / 2 for v in values]
    return stats.median(stats.correlation(ranks([r["mid"] for r in pick]), ranks([r["read"] for r in pick]))
                        for i in LENGTHS for o in LENGTHS
                        for pick in [[r for r in rows if (r["input"], r["output"]) == (i, o)]])


def scaling(rows: list[dict], key: str, vary: str) -> float:
    """Median across models of energy at 4,096 tokens over energy at 64."""
    fixed = {"input": ("output", 256), "output": ("input", 256)}[vary]
    at = {(r["model"], r[vary]): r[key] for r in rows if r[fixed[0]] == fixed[1]}
    return stats.median(at[m, 4096] / at[m, 64] for m in MODELS)


def report(frozen: dict, readings: dict) -> str:
    rows = score(frozen, readings)
    small, large = [r for r in rows if r["size"] < 7], [r for r in rows if r["size"] >= 7]
    ratios = [r["ratio"] for r in rows]
    now = {**frozen, "sweetspot": {**frozen["sweetspot"], "rows": [
        {**r, "default": predict(*MODELS[r["model"]], r["input"], r["output"])} for r in frozen["sweetspot"]["rows"]]}}
    current = score(now, readings)

    def line(label, pick):
        x = [r["ratio"] for r in pick]
        return (f"| {label} | {len(pick)} | {typical(x):.2f}× | {average(x):.2f}× | {sum(r['inside'] for r in pick)} of {len(pick)} | "
                f"{typical([r['ratio_1000'] for r in pick]):.2f}× | {average([r['ratio_1000'] for r in pick]):.2f}× |")

    def at(m, key):
        return next(r[key] for r in rows if (r["model"], r["input"], r["output"]) == (m, 256, 256))
    head = ("| Models | Settings | Typical error | Average ratio | Inside range | Typical error at 1,000 | Average ratio at 1,000 |",
            "|---|---:|---:|---:|---:|---:|---:|")
    order = sorted(MODELS, key=lambda m: MODELS[m][1])
    return "\n".join([
        "# Gramly's GPU energy against SweetSpot", "",
        f"On {len(rows)} settings of {len(MODELS)} small models, the default is typically off by **{typical(ratios):.1f} times** and averages "
        f"{average(ratios):.1f} times the measured GPU energy. {sum(r['inside'] for r in rows)} of {len(rows)} readings fall inside its range.", "",
        f"**The predictions were frozen first.** They were committed on {frozen['_meta']['frozen']} with the scoring rules, before the readings were opened. "
        "This covers GPU energy on one H100 kept busy, so it does not count towards the [whole-server results](MLPerf%20power%20validation.md).", "",
        *head, line("All", rows), line("Under 7B parameters", small), line("7B and over", large), "",
        "Average ratio is estimate divided by reading, so above 1 means too high. The default assumes 64 requests at once. "
        "The last two columns repeat the estimate for 1,000 at once, closer to this test, which allowed up to 1,024.", "",
        "## Smaller models", "",
        f"The frozen default gave {'more' if at(order[0], 'mid') > at('Llama-3.1-8B-Instruct', 'mid') else 'less'} energy to a 1.2B model than to an 8B one. "
        f"With 256 tokens in and out it said {at(order[0], 'mid'):.2f} against {at('Llama-3.1-8B-Instruct', 'mid'):.2f} J per token. "
        f"The readings are {at(order[0], 'read'):.3f} and {at('Llama-3.1-8B-Instruct', 'read'):.3f}. Models under 7B used an older formula that was not joined to the one for larger models.", "",
        f"Rank agreement across the {len(MODELS)} models is **{rank_agreement(rows):.2f}** (Spearman, median over the settings). 1 means the same order and -1 means reversed.", "",
        "| Model | Parameters | Typical error | Average ratio | Inside range |", "|---|---:|---:|---:|---:|",
        *(f"| {m} | {MODELS[m][1]:.1f}B | {typical(x):.2f}× | {average(x):.2f}× | {n} of 49 |" for m in order
          for x, n in [([r["ratio"] for r in rows if r["model"] == m], sum(r["inside"] for r in rows if r["model"] == m))]), "",
        "## After the change for small models", "",
        "These readings led us to use the formula for larger models below 7B too. **This is not a test**, because the readings were known by then. "
        "No number was fitted to them.", "",
        "| Models under 7B | Typical error | Average ratio | Inside range | Rank agreement, all models |", "|---|---:|---:|---:|---:|",
        *(f"| {label} | {typical([r['ratio'] for r in pick if r['size'] < 7]):.2f}× | {average([r['ratio'] for r in pick if r['size'] < 7]):.2f}× | "
          f"{sum(r['inside'] for r in pick if r['size'] < 7)} of {len(small)} | {rank_agreement(pick):.2f} |"
          for label, pick in (("Frozen prediction", rows), ("Current estimate", current))), "",
        "**Whole-server readings agree.** On 12 busy MLPerf runs of GPT-J (6B) across 5 systems, the average ratio went from 2.91 to 0.99 times "
        "and readings inside the range from 0 to 11, counting the four beams the server generates. Counting only credited tokens, it went from 0.91 to 0.46 times "
        "([MLPerf report](MLPerf%20power%20validation.md)).", "",
        "**One benchmark disagrees.** The [Tsinghua benchmark](Tsinghua%20GPU%20validation.md) ran a 3B model across eight GPUs. The new estimate is 0.26 to 0.29 times those two readings, "
        "and the old one was 0.79 to 1.34 times. A small model spread over many GPUs wastes energy, and the estimate assumes one GPU.", "",
        "## Longer prompts and replies", "",
        "| Change | Measured energy per output token | Frozen prediction | Current estimate |", "|---|---:|---:|---:|",
        *(f"| {label} | {scaling(rows, 'read', v):.2f}× | {scaling(rows, 'mid', v):.2f}× | {scaling(current, 'mid', v):.2f}× |" for label, v in
          (("Prompt from 64 to 4,096 tokens, 256 out", "input"), ("Reply from 64 to 4,096 tokens, 256 in", "output"))), "",
        "The current estimate is not a test, because these readings were known by then. [Long prompts](Long%20prompts.md) looks at the energy each extra prompt token adds.", "",
        "## Rules fixed in advance", "", *(f"- {r}" for r in frozen["sweetspot"]["rules"]), "",
        "## Limits", "",
        "- One H100 and one serving engine (TensorRT-LLM 0.18). How many requests really ran at once is not reported.",
        f"- The GPU drew a median {stats.median(r['watts'] for r in rows):.0f} W, so these are busy-server readings. They say nothing about quiet servers.",
        "- The settings are not independent: 49 come from each model.",
        "- These readings have now been seen. A fix made because of them needs other data to prove it.",
        f"- A second prediction, for the [ELF dataset]({frozen['elf']['source']}), is frozen and its readings remain unopened.", "",
        f"Source: Cavagna et al., [SweetSpot dataset]({frozen['sweetspot']['source']}), CC BY 4.0 ([paper](https://arxiv.org/abs/2602.05695)). "
        "Data: [reduced readings](../data/sweetspot_h100.json) and [frozen predictions](../data/frozen_predictions.json).",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--import", dest="dataset", type=Path, metavar="ZIP")
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.freeze:
        if FROZEN.exists():
            print("Predictions are already frozen. Replacing them after seeing readings would make the test meaningless.", file=sys.stderr)
            return 1
        data = freeze(dt.date.today().isoformat())
        text = json.dumps(data, indent=1, ensure_ascii=False)
        FROZEN.write_text(text.replace(",\n     ", ", ").replace("[\n     ", "[").replace("\n    ]", "]") + "\n", encoding="utf-8")
        return 0
    if a.dataset:
        text = json.dumps(read_dataset(a.dataset), indent=1, ensure_ascii=False)
        READINGS.write_text(re.sub(r"\[\s+(\d+),\s+(\d+),\s+([\d.e-]+),\s+(\d+)\s+\]", r"[\1, \2, \3, \4]", text) + "\n", encoding="utf-8")
        return 0
    text = report(json.loads(FROZEN.read_text(encoding="utf-8")), json.loads(READINGS.read_text(encoding="utf-8")))
    if a.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("SweetSpot report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
