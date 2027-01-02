"""The numbers behind docs/bits.html: when a model stored in fewer bits uses less electricity, and when it uses more.

The GPU readings come from data/mlenergy_v3.json and the host labels from data/openrouter_endpoints_snapshot.json.
The rest are figures from three papers, with the section or table they come from. scripts/build_notes.py puts them in the page.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

QWEN, LLAMA = "qwen/qwen3-235b-a22b", "meta-llama/llama-3.1-405b-instruct"
# GPUs holding the 16-bit and the 8-bit copy. Both models get half as many B200s at 8 bits.
GPUS = {QWEN: (4, 2), LLAMA: (8, 4)}
GROUPS = (8, 16, 32, 64, 128, 256)
TASK = "lm-arena-chat"
ANSWER, PROMPT = 800, 300  # tokens, for our estimate. The benchmark doesn't give its prompt length.
# What was compared, where, the change in energy, and what it is a share of.
# arXiv:2610.41672, abstract and sections 5.1 and 5.2: 4-bit weights with 16-bit maths against 8-bit weights and maths.
AGENTS = (
    ("The same calls, replayed", "Every request fits in memory", "10–25% less", "energy for the same work"),
    ("Live agents, plenty of memory", "Four at once on an 80 GB A100", "49% more", "energy per finished task"),
    ("Live agents, tight memory", "Four at once on a 40 GB A100", "54% less", "energy per finished task"),
)
# arXiv:2601.22362, section 3.2, then arXiv:2601.09527, Table 7.
SOFTWARE = (
    ("8-bit against 32-bit", "bitsandbytes, seven small models, H100", "2–3 times", "the energy per token written, often"),
    ("4-bit against 32-bit", "Same test", "About equal", "energy per token written"),
    ("4-bit against 16-bit", "NVIDIA’s NVFP4 in vLLM, Qwen3 8B, RTX 5090", "41% less", "energy per token"),
)


def rows() -> list[dict[str, Any]]:
    return json.loads((ROOT / "data/mlenergy_v3.json").read_text(encoding="utf-8"))["rows"]


def reading(data: list[dict[str, Any]], model: str, chip: str, bits: str, gpus: int, group: int) -> dict[str, Any]:
    """The one chat run with this setup."""
    found = [r for r in data if (r["openrouter_id"], r["gpu_model"], r["precision"], r["num_gpus"], r["task"], r["max_num_seqs"])
             == (model, chip, bits, gpus, TASK, group)]
    if len(found) != 1 or found[0]["known_artefact"]:
        raise ValueError(f"Expected one clean run for {model}, {chip}, {bits}, {gpus} GPUs, {group} requests")
    return found[0]


def measured(data: list[dict[str, Any]], model: str, group: int, chip: str = "B200", gpus: tuple[int, int] | None = None) -> float:
    """8-bit joules per token over 16-bit joules per token."""
    full, half = gpus or GPUS[model]
    return (reading(data, model, chip, "fp8", half, group)["energy_per_token_joules"]
            / reading(data, model, chip, "bf16", full, group)["energy_per_token_joules"])


def estimated(model: str, group: int) -> float:
    """The same ratio from our estimator, told the chip, the GPUs and the group size."""
    total, active = tc.MODELS[model]

    def joules(bits: int, name: str, gpus: int) -> float:
        return tc.estimate_it_energy(model, None, total, active, ANSWER, PROMPT, 0, 20.0, bits, name, False, hardware="b200",
                                     apply_idle=False, batch=group, gpus=gpus)["it_wh_mid"]
    full, half = GPUS[model]
    return joules(8, "fp8", half) / joules(16, "bf16", full)


def change(ratio: float) -> str:
    return f"{abs(ratio - 1):.0%} {'more' if ratio > 1 else 'less'}"


def pair_figure(heads: tuple[str, str], pairs: list[tuple[int, float, float]], top: float) -> str:
    def bar(ratio: float, side: str, head: str) -> str:
        return (f'<p class="bar{side}"><i class="{"lost" if ratio > 1 else "use"}" style="--v:{ratio / top:.4f}"></i>'
                f'<span><span class="sr">{head}: </span>{ratio:.0%}</span></p>')
    return f'<div class="hall head"><span>{heads[0]}</span><span>{heads[1]}</span></div>' + "".join(
        f'<div class="hall"><b class="name">{group} at once</b>{bar(left, " left", heads[0])}{bar(right, "", heads[1])}</div>'
        for group, left, right in pairs)


def test_figure(tests: tuple[tuple[str, str, str, str], ...]) -> str:
    return '<ul class="rows">' + "".join(
        f'<li class="test"><div><b>{name}</b><span class="sub">{where}</span></div>'
        f'<div><b class="big">{result}</b><span class="sub">{of}</span></div></li>' for name, where, result, of in tests) + "</ul>"


def labels() -> tuple[Counter[str], int]:
    """Listings by bits per weight, and how many models they cover."""
    models = json.loads((ROOT / "data/openrouter_endpoints_snapshot.json").read_text(encoding="utf-8"))["models"]
    return Counter(str(tc.QUANT_TO_BITS.get(e["quantization"], "unknown")) for m in models.values() for e in m), len(models)


def values() -> dict[str, Any]:
    data = rows()
    meter = {m: [measured(data, m, g) for g in GROUPS] for m in GPUS}
    ours = {m: [estimated(m, g) for g in GROUPS] for m in GPUS}
    top = max(r for m in GPUS for r in meter[m] + ours[m]) * 1.05
    same = {g: measured(data, QWEN, g, "H100", (8, 8)) for g in (8, 64)}
    before, after = (reading(data, QWEN, "H100", bits, 8, 8) for bits in ("bf16", "fp8"))
    listed, models = labels()
    total = tc.MODELS[QWEN][0]
    return {
        "BITS_16_GB": f"{total * tc.QUANT_TO_BYTES[16]:.0f}", "BITS_8_GB": f"{total * tc.QUANT_TO_BYTES[8]:.0f}",
        "BITS_4_GB": f"{total * tc.QUANT_TO_BYTES[4]:.0f}",
        "BITS_QWEN_QUIET": change(meter[QWEN][0]), "BITS_QWEN_BUSY": change(meter[QWEN][-1]),
        "BITS_LLAMA_LEAST": f"{1 - max(meter[LLAMA]):.0%}", "BITS_LLAMA_MOST": f"{1 - min(meter[LLAMA]):.0%}",
        "BITS_H100_QUIET": change(measured(data, QWEN, 8, "H100", (8, 4))),
        "BITS_SAME_QUIET": change(same[8]), "BITS_SAME_BUSY": change(same[64]),
        "BITS_WATTS": change(after["avg_power_watts"] / before["avg_power_watts"]),
        "BITS_WAIT": f'{after["median_itl_ms"] / before["median_itl_ms"] - 1:.0%}',
        "BITS_OURS_QUIET": change(ours[QWEN][0]), "BITS_OURS_BUSY": change(ours[QWEN][-1]),
        "BITS_OURS_LLAMA": change(ours[LLAMA][0]), "BITS_METER_LLAMA": change(meter[LLAMA][0]),
        "BITS_OURS_LLAMA_BUSY": change(ours[LLAMA][-1]), "BITS_METER_LLAMA_BUSY": change(meter[LLAMA][-1]),
        "BITS_LISTED": sum(listed.values()), "BITS_MODELS": models, "BITS_UNKNOWN": listed["unknown"],
        "BITS_EIGHT": listed["8"], "BITS_FOUR": listed["4"], "BITS_SIXTEEN": listed["16"],
        "FIG_BITS_LOAD": pair_figure(("Qwen3 235B, with experts", "Llama 3.1 405B, without"), list(zip(GROUPS, meter[QWEN], meter[LLAMA], strict=True)), top),
        "FIG_BITS_OURS": pair_figure(("GPU readings", "Our estimate"), list(zip(GROUPS, meter[QWEN], ours[QWEN], strict=True)), top),
        "FIG_BITS_AGENTS": test_figure(AGENTS), "FIG_BITS_SOFTWARE": test_figure(SOFTWARE),
    }
