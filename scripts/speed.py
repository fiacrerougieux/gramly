"""The numbers behind docs/speed.html: what it costs in electricity to promise fast answers.

GPU readings come from data/mlenergy_v3.json and hourly demand from data/request_patterns.json.
scripts/build_notes.py puts them in the page.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts.bits import TASK, rows  # noqa: E402

Setup = tuple[str, str, int, str]
LLAMA: Setup = ("meta-llama/llama-3.3-70b-instruct", "H100", 4, "bf16")
DEEPSEEK: Setup = ("deepseek/deepseek-v3.1", "B200", 8, "fp8")
QWEN: Setup = ("qwen/qwen3-235b-a22b", "B200", 8, "bf16")
SMALL: Setup = ("qwen/qwen3-30b-a3b", "B200", 1, "bf16")
TARGETS = (50, 30, 20, 10)  # tokens a second for each person
TRACES = (("Azure, code", "azure_code"), ("Azure, chat", "azure_chat"))


def runs(data: list[dict[str, Any]], setup: Setup) -> list[dict[str, float]]:
    """Every clean chat run of one model on one set of GPUs. Speed comes from the median time between tokens."""
    found = [{"group": r["max_num_seqs"], "speed": 1000 / r["median_itl_ms"], "j": r["energy_per_token_joules"]} for r in data
             if (r["openrouter_id"], r["gpu_model"], r["num_gpus"], r["precision"], r["task"]) == (*setup, TASK) and not r["known_artefact"]]
    return sorted(found, key=lambda r: r["group"])


def best(data: list[dict[str, Any]], setup: Setup, target: float) -> dict[str, float]:
    """The run that uses the least energy per token among those at least this fast."""
    return min((r for r in runs(data, setup) if r["speed"] >= target), key=lambda r: r["j"])


def speed_figure(data: list[dict[str, Any]]) -> str:
    heads = ("Llama 3.3 70B, J per token", "DeepSeek V3.1, J per token")
    picks = [(t, best(data, LLAMA, t), best(data, DEEPSEEK, t)) for t in TARGETS]
    tops = [max(p[i]["j"] for p in picks) * 1.08 for i in (1, 2)]

    def bar(run: dict[str, float], i: int) -> str:
        return (f'<p class="bar{" left" if i == 0 else ""}"><i class="use" style="--v:{run["j"] / tops[i]:.4f}"></i>'
                f'<span><span class="sr">{heads[i]}: </span>{run["j"]:.2f}</span></p>')
    return f'<div class="hall head"><span>{heads[0]}</span><span>{heads[1]}</span></div>' + "".join(
        f'<div class="hall"><b class="name">{t} tokens/s or more</b>{bar(a, 0)}{bar(b, 1)}</div>' for t, a, b in picks)


def demand() -> dict[str, float]:
    """The average hour as a share of the busiest one."""
    traces = json.loads((ROOT / "data/request_patterns.json").read_text(encoding="utf-8"))["traces"]
    return {key: traces[key]["hourly_requests"]["mean"] / traces[key]["hourly_requests"]["peak"] for _, key in TRACES}


def demand_figure(shares: dict[str, float]) -> str:
    return '<ul class="rows">' + "".join(
        f'<li class="ready"><b>{name}</b><p class="bar"><i class="use" style="--v:{shares[key]:.4f}"></i>'
        f'<i class="lost" style="--v:{1 - shares[key]:.4f}"></i><span>{shares[key]:.0%}</span></p></li>' for name, key in TRACES) + "</ul>"


def values() -> dict[str, Any]:
    data, shares = rows(), demand()
    fast, slow = (best(data, DEEPSEEK, t) for t in (50, 20))

    def drop(setup: Setup) -> str:
        return f'{best(data, setup, 50)["j"] / best(data, setup, 20)["j"]:.1f}'
    small, slowest = best(data, SMALL, 50), runs(data, DEEPSEEK)[-1]
    return {
        "SPEED_LLAMA": drop(LLAMA), "SPEED_DEEPSEEK": drop(DEEPSEEK), "SPEED_QWEN": drop(QWEN),
        "SPEED_FAST_GROUP": fast["group"], "SPEED_SLOW_GROUP": slow["group"],
        "SPEED_DEFAULT": tc.DENSE_DEFAULT_BATCH,
        "SPEED_LLAMA_DEFAULT": f'{next(r["speed"] for r in runs(data, LLAMA) if r["group"] == tc.DENSE_DEFAULT_BATCH):.0f}',
        "SPEED_DEEPSEEK_DEFAULT": f'{next(r["speed"] for r in runs(data, DEEPSEEK) if r["group"] == tc.DENSE_DEFAULT_BATCH):.0f}',
        "SPEED_SMALL_J": f'{small["j"]:.2f}', "SPEED_SMALL": f'{small["speed"]:.0f}',
        "SPEED_BIG_J": f'{slowest["j"]:.2f}', "SPEED_BIG": f'{slowest["speed"]:.0f}',
        "SPEED_CODE": f'{shares["azure_code"]:.0%}', "SPEED_CHAT": f'{shares["azure_chat"]:.0%}',
        "FIG_SPEED": speed_figure(data), "FIG_SPEED_DEMAND": demand_figure(shares),
    }
