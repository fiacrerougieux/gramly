#!/usr/bin/env python3
"""Test the default estimator on GPU energy it has not seen: 13 small models on an H100.

    python3 scripts/validate_sweetspot.py --freeze              # write the predictions, before opening any reading
    python3 scripts/validate_sweetspot.py --import dataset.zip  # reduce the published dataset to one row per setting
    python3 scripts/validate_sweetspot.py --write | --check     # score the frozen predictions

Predictions and scoring rules were committed before the readings were opened. --freeze refuses to replace them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args(argv)
    if a.freeze:
        if FROZEN.exists():
            print("Predictions are already frozen. Replacing them after seeing readings would make the test meaningless.", file=sys.stderr)
            return 1
        data = freeze(dt.date.today().isoformat())
        text = json.dumps(data, indent=1, ensure_ascii=False)
        FROZEN.write_text(text.replace(",\n     ", ", ").replace("[\n     ", "[").replace("\n    ]", "]") + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
