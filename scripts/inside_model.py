"""The numbers behind docs/inside.html: what one new token costs inside a model, part by part.

The formulas and constants come from token_carbon. Three things differ on purpose. The estimator uses one average
gap for every expert model (KAPPA_MOE_GPU), while this page uses each model's own H100 readings when we have them.
For one person it reads exactly the experts one token uses. And models in SPARSE read only some
of the notes they store, which the estimator cannot do yet. A total splits into two sides that never interact:
what depends on how many people share the chip, and what depends on context. The page needs one short list for each. scripts/build_notes.py puts them in the page.
"""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

CONTEXTS = tuple(1000 * 2 ** n for n in range(8))  # 1,000 to 128,000 tokens
USERS = tuple(2 ** n for n in range(9))            # 1 to 256 at once
START = {"model": "openai/gpt-oss-120b", "context": 32000, "users": 64}
ANSWER = 500       # tokens written, for the prompt figure
READ_PROMPT = 300  # tokens in the benchmark's prompts, about: its files do not give the length
CACHED = 0.9       # share of the prompt a host already holds, for the prompt figure
# Name, the repeating pattern of layers (F full, W window, L linear), how many layers, and what makes it different.
# Patterns come from each model's config.json. test_inside_model checks the counts against the estimator's cache sizes.
MODELS = {
    "meta-llama/llama-3.1-8b-instruct": ("Llama 3.1 8B", "F", 32, "The plain design. Every layer looks back at everything, and every token uses every weight."),
    "meta-llama/llama-3.1-70b-instruct": ("Llama 3.1 70B", "F", 80, "The plain design, made bigger: more layers, and more weights in each."),
    "google/gemma-3-27b-it": ("Gemma 3 27B", "WWWWWF", 62, "Five layers in six only look back 1,024 tokens. The sixth looks back at everything."),
    "openai/gpt-oss-120b": ("gpt-oss-120b", "WF", 36, "Every second layer only looks back 128 tokens. The weights are split into experts, and each token uses 4 of the 128 in a layer."),
    "qwen/qwen3-30b-a3b": ("Qwen3 30B A3B", "F", 48, "Every layer looks back at everything. The weights are split into experts, and each token uses 8 of the 128 in a layer."),
    "deepseek/deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", "WW" + "ABBBBB" * 3 + "CEEE" + "DEEE" * 4, 40, "Most layers read up to 512 picked notes and skip the rest, and 38 layers share four sets of notes. Each token uses 6 of the 384 experts in a layer."),
    "z-ai/glm-5.3-flash": ("GLM-5.3-Flash", "LLLS", 45, "Three layers in four keep a fixed-size summary. The others pick up to 2,048 notes to read and skip the rest. Each token uses 8 of the 288 experts in almost every layer."),
    "minimax/minimax-m3.1-flash": ("MiniMax-M3.1-Flash", "S", 60, "Every layer stores all the notes, then picks up to 16 blocks of 128 to read. Each token uses 4 of the 128 experts in almost every layer."),
    "moonshotai/kimi-k3.1-pro": ("Kimi K3.1 Pro", "LLLS" * 23 + "S", 93, "The biggest here, at 2.8 trillion weights. Three layers in four keep a fixed-size summary, and the others pick up to 2,048 notes to read. Each token uses 16 of the 896 experts in almost every layer."),
}


class Sparse(NamedTuple):
    """A model that stores all its notes but reads only some. token_carbon has no entry for these yet."""
    total: float         # billions of weights, without lookup tables
    active: float        # billions used per written token
    experts: tuple[int, int]
    size: float          # bytes per weight in the experts
    always: float        # GB outside the experts, from the released files' headers, without the input word table
    bits: int
    note: float          # bytes for one position's notes in one layer
    index: float         # bytes for the short key each search looks through
    pick: int            # positions a layer picks
    how: str
    aside_gb: float = 0  # lookup tables, kept off the chip
    summary_gb: float = 0  # fixed summaries for one person, at 16 bits: linear layers x heads x 128 x 128 x 2 bytes


# From each maker's config.json and card on Hugging Face. DeepSeek's cache is described in its V4.1 Flash report:
# 4-bit notes of 512 numbers plus 32 bytes of scales, 4-bit keys of 128 plus 4, in all the 890 bytes per token it states.
# GLM keeps one key for four tokens. The rest store 16-bit numbers. Kimi: 512 + 64 numbers. MiniMax: 2 x 4 x 128.
SPARSE = {
    "deepseek/deepseek-v4.1-flash": Sparse(552, 16, (384, 6), 0.53, 8.5, 4, 288, 68, 512,
        "Four layers store notes for the rest and search them all. Four more search a shortlist of up to 16,384. The others reuse the last pick. Every layer also keeps the last 128 tokens.", 203),
    "z-ai/glm-5.3-flash": Sparse(320, 18, (288, 8), 1.0, 14.0, 8, 1024, 64, 2048,
        "11 layers search all their notes and read up to 2,048. The other 34 (dotted, not to scale) hold a 71 MB summary (at 16 bits), and we don’t count the energy to read it.", summary_gb=34 * 64 * 128 * 128 * 2 / 1e9),
    "minimax/minimax-m3.1-flash": Sparse(428, 23, (128, 4), 0.5625, 13.5, 4, 2048, 256, 2048,
        "All 60 layers search a short key for every token, then read up to 2,048 full notes."),
    "moonshotai/kimi-k3.1-pro": Sparse(2800, 104, (896, 16), 0.53, 111.5, 4, 1152, 256, 2048,
        "24 layers search all their notes and read up to 2,048. The other 69 (dotted, not to scale) hold a 217 MB summary (at 16 bits), and we don’t count the energy to read it.", summary_gb=69 * 96 * 128 * 128 * 2 / 1e9),
}
SHORTLIST = 16384           # DeepSeek's later searches look at 2,048 blocks of 8 positions
DEEPSEEK_WINDOW = 512 * 128  # every DeepSeek layer also reads the last 128 tokens at 8 bits
# Share of expert weights read, by batch size: Qwen3-30B-A3B on ShareGPT, arXiv:2510.08055 table 1.
COVERAGE = ((1, 6.25), (2, 11.7), (4, 21.3), (8, 29.0), (16, 44.5), (32, 54.7), (64, 69.4), (128, 86.3), (256, 93.4))


def layers(model: str) -> str:
    _, pattern, count, _ = MODELS[model]
    return (pattern * count)[:count]


def coverage(experts: int, used: int, users: int) -> float:
    """Share of a layer's experts read in one step, from the estimator's own expert model."""
    if users == 1:
        return used / experts  # the fitted curve is for groups, and gives 1.44 times too many for one
    # 1 B parameters, all in experts at 1 byte each, makes the GB read equal to the share.
    return tc.moe_weight_gb(1.0, used / experts, experts, used, 1.0, 1.0, batch=users)


def shape(model: str) -> tuple[float, float, tuple[int, int] | None, tuple[float, float], int]:
    """Total and active billions, experts, bytes per weight in and outside the experts, and bits."""
    if model in SPARSE:
        m = SPARSE[model]
        count, used = m.experts
        elsewhere = m.total - (m.total - m.active) * count / (count - used)  # the estimator's own split
        return m.total, m.active, m.experts, (m.size, m.always / elsewhere), m.bits
    bits, routing = native_bits(model), tc.MOE_ROUTING.get(model)
    size = tc.QUANT_TO_BYTES[bits]
    # As in the estimator, a 4-bit model stores only its experts in 4 bits.
    return (*tc.MODELS[model], routing[:2] if routing else None, (size, 2.0 if routing and bits <= 4 else size), bits)


def known_j(model: str, users: float, bits: int) -> float:
    """Joules for weights and maths together, before any gap."""
    total, active, experts, size, _ = shape(model)
    if not experts:
        return tc.dense_decode_j(total, bits, users)
    gb = tc.moe_weight_gb(total, active, *experts, *size, batch=users, mode="uniform" if users == 1 else "skewed")
    return tc.DENSE_A_W_J_PER_GB * gb / users + tc.DENSE_C_J_PER_B_TOK_H100 * active


def bars(model: str, context: float) -> dict[str, tuple[float, float]]:
    """Bytes of notes one layer of each kind stores, and reads for one new token."""
    kinds = layers(model)
    if model not in SPARSE:
        total, active = tc.MODELS[model]
        window_bytes, window = tc.model_kv_local(model)
        full = tc.model_kv_bytes_per_tok(model, total, active) / kinds.count("F") * context
        near = window_bytes / kinds.count("W") * min(context, window) if window else 0.0
        return {k: {"F": (full, full), "W": (near, near)}[k] for k in sorted(set(kinds))}
    m = SPARSE[model]
    if model != "deepseek/deepseek-v4.1-flash":
        found = {"S": (context * (m.note + m.index), min(context, m.pick) * m.note + context * m.index), "L": (0.0, 0.0)}
        return {k: found[k] for k in sorted(set(kinds))}
    near = float(min(context, 128) * DEEPSEEK_WINDOW / 128)
    half, one = context / 2, m.note + m.index  # the first half of the model keeps one note for two tokens
    picked, picked_half = min(context, m.pick) * m.note + near, min(half, m.pick) * m.note + near
    return {"W": (near, near), "A": (half * one + near, half * m.index + picked_half), "B": (near, picked_half),
            "C": (context * one + near, context * m.index + picked), "D": (near, min(context, SHORTLIST) * m.index + picked), "E": (near, picked)}


def notes_gb(model: str, context: float) -> tuple[float, float]:
    """GB of notes stored for one person, and read for one new token."""
    kinds, each = layers(model), bars(model, context)
    stored, read = (sum(each[k][i] for k in kinds) / 1e9 for i in (0, 1))
    return stored, read


def notes_j(model: str, context: float) -> float:
    return tc.KV_BETA_J_PER_GB * notes_gb(model, context)[1]


def native_bits(model: str) -> int:
    return tc.QUANT_TO_BITS[tc.MODEL_NATIVE_QUANT.get(model, "fp16")]


def readings(model: str) -> list[dict[str, float]]:
    """This model's H100 readings from ML.ENERGY with 8 to 256 requests at once, fewest chips first."""
    if model in SPARSE:
        return []
    rows = json.loads((tc.DATA / "mlenergy_v3.json").read_text(encoding="utf-8"))["rows"]
    out = [{"users": r["avg_batch_size"], "context": READ_PROMPT + r["avg_output_len"] / 2, "chips": r["num_gpus"], "j": r["energy_per_token_joules"]}
           for r in rows if r["openrouter_id"] == model and r["gpu_model"] == "H100" and not r["known_artefact"]
           and tc.QUANT_TO_BITS[r["precision"]] == native_bits(model) and 7.5 < r["avg_batch_size"] < 257]
    return sorted(out, key=lambda r: (r["context"] > 2000, r["chips"], r["users"]))


def held_gb(model: str) -> tuple[float, float]:
    """GB of weights every token reads (attention, embeddings, shared layers), and GB of all the weights."""
    total, active, experts, size, _ = shape(model)
    if not experts:
        return total * size[0], total * size[0]
    # A huge batch reads every expert.
    return tc.moe_weight_gb(total, active, *experts, 0.0, size[1]), tc.moe_weight_gb(total, active, *experts, *size, batch=1e9)


def gaps(model: str) -> list[float]:
    """For each reading, how many times what weights and maths explain."""
    # The estimator's fit counts about 500 tokens of notes inside the maths, so only the notes beyond that come off.
    return [(r["j"] - notes_j(model, r["context"]) + notes_j(model, tc.MLENERGY_REF_CONTEXT)) / known_j(model, r["users"], native_bits(model))
            for r in readings(model)]


def other_gaps() -> dict[str, list[float]]:
    """The same for every expert model with H100 readings, at any precision. It says how far to trust the average for a model without any."""
    out: dict[str, list[float]] = {}
    for r in json.loads((tc.DATA / "mlenergy_v3.json").read_text(encoding="utf-8"))["rows"]:
        model = r["openrouter_id"]
        if model not in tc.MOE_ROUTING or r["gpu_model"] != "H100" or r["known_artefact"] or not 7.5 < r["avg_batch_size"] < 257:
            continue
        total, active = tc.MODELS[model]
        grows, (near, window) = tc.model_kv_bytes_per_tok(model, total, active), tc.model_kv_local(model)
        far, start = (tc.KV_BETA_J_PER_GB * tc.kv_attended_bytes(grows, c, 0, near, window) / 1e9 for c in (READ_PROMPT + r["avg_output_len"] / 2, tc.MLENERGY_REF_CONTEXT))
        known = tc.moe_decode_j_raw(total, active, tc.MOE_ROUTING[model], quant_bits=tc.QUANT_TO_BITS[r["precision"]], batch=r["avg_batch_size"])
        out.setdefault(model, []).append((r["energy_per_token_joules"] - far + start) / known)
    return out


def gap(model: str) -> tuple[float, tuple[float, float], bool]:
    """How far readings sit above weights and maths, the range of reading over estimate, and whether it is this model's own."""
    if not shape(model)[2]:
        return 1.0, (tc.DENSE_FIT_RESIDUAL_BAND[0], tc.DENSE_FIT_RESIDUAL_BAND[2]), False
    found, bits = readings(model), shape(model)[4]
    if not found:
        # No readings of its own, so the range is every gap we have seen on an H100. It scales the weights and maths only.
        seen = [g for runs in other_gaps().values() for g in runs]
        return tc.KAPPA_MOE_GPU, (min(seen) / tc.KAPPA_MOE_GPU, max(seen) / tc.KAPPA_MOE_GPU), False
    extra = [notes_j(model, r["context"]) - notes_j(model, tc.MLENERGY_REF_CONTEXT) for r in found]
    own = median(gaps(model))
    ratios = [r["j"] / (own * known_j(model, r["users"], bits) + e) for r, e in zip(found, extra, strict=True)]
    return own, (min(ratios), max(ratios)), True


def prompt_j(model: str, context: int) -> dict[str, list[float]]:
    """Reading a prompt, from scratch and with most of it saved. Only for models that read all their notes."""
    total, active, experts, _, bits = shape(model)
    star, _ = tc.model_context_profile(model, total, active)
    word = tc.PREFILL_WH_PER_B_ACTIVE_BF16 * active * (1.0 if bits >= 16 else 0.5) * 3600
    kept = CACHED * context
    fresh = context - kept
    # Without experts, the energy for writing already includes reading some prompt, as in the estimator.
    inside = 0 if experts else tc.MLENERGY_FOLDED_IN_PER_OUT * ANSWER
    return {"prompt": [word * max(0, context - inside), word * context * context / star],
            "cached": [word * max(0, fresh - inside), word * fresh * (2 * kept + fresh) / star, word * tc.CACHE_READ_FRACTION_BAND[1] * kept]}


def profile(model: str) -> dict[str, Any]:
    """GPU joules per new token on an H100, split by cause."""
    name, _, _, note = MODELS[model]
    _, active, experts, _, bits = shape(model)
    times, band, own = gap(model)
    sparse = SPARSE.get(model)
    # The fitted per-token cost was made on short chats, so it holds the notes for about 500 tokens. Show those as notes.
    fitted = tc.DENSE_C_J_PER_B_TOK_H100 * active
    by_users = []
    for users in USERS:
        both = known_j(model, users, bits)
        by_users.append({"weights": both - fitted, "extra": (times - 1) * both, "share": coverage(*experts, users) if experts else 1.0})
    by_context = []
    for context in CONTEXTS:
        stored, read = notes_gb(model, context)
        by_context.append({"cache": notes_j(model, context), "gb": read, "stored": stored, "bars": {k: list(v) for k, v in bars(model, context).items()},
                           **({} if sparse else prompt_j(model, context))})
    return {"name": name, "note": note, "layers": layers(model), "experts": list(experts) if experts else None,
            "window": 0 if sparse else int(tc.model_kv_local(model)[1]), "how": sparse.how if sparse else "", "aside_gb": sparse.aside_gb if sparse else 0, "summary_gb": sparse.summary_gb if sparse else 0,
            "weights_gb": held_gb(model)[1], "bits": bits, "always_gb": held_gb(model)[0], "maths": fitted - notes_j(model, tc.MLENERGY_REF_CONTEXT),
            "users": by_users, "contexts": by_context,
            "band": list(band), "gap": times, "own": own, "runs": len(readings(model)), "read": read_pairs(model, times, bits)}


def read_pairs(model: str, times: float, bits: int) -> list[dict[str, float]]:
    """One reading for each number of people on the slider, next to what this page would say."""
    out = []
    for users in USERS:
        close = [r for r in readings(model) if abs(r["users"] / users - 1) < 0.05]
        if close:
            r = close[0]
            ours = times * known_j(model, r["users"], bits) + notes_j(model, r["context"]) - notes_j(model, tc.MLENERGY_REF_CONTEXT)
            out.append({"users": users, "chips": r["chips"], "context": r["context"], "j": r["j"], "ours": ours})
    return out


def _short(value: Any) -> Any:
    """Six significant figures, so the page and the table round a total the same way."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items()}
    return [_short(v) for v in value] if isinstance(value, list) else value


def data() -> dict[str, Any]:
    return {"start": START, "contexts": list(CONTEXTS), "users": list(USERS), "answer": ANSWER, "memory": tc.GPU_MEM_GB,
            "models": {m: _short(profile(m)) for m in MODELS}}


def options() -> str:
    def group(label: str, sparse: bool) -> str:
        found = "".join(f'<option value="{m}"{" selected" if m == START["model"] else ""}>{escape(v[0])}</option>' for m, v in MODELS.items() if (m in SPARSE) == sparse)
        return f'<optgroup label="{label}">{found}</optgroup>'
    return group("With GPU readings", False) + group("Newer, no readings yet", True)


def table() -> str:
    """The same numbers without the drawings, for the starting settings."""
    at, share = CONTEXTS.index(START["context"]), USERS.index(START["users"])
    rows = []
    for model in MODELS:
        p = profile(model)
        u, c = p["users"][share], p["contexts"][at]
        total = u["weights"] + p["maths"] + u["extra"] + c["cache"]
        fixed = 0 if p["read"] else c["cache"]  # as in inside.js
        low, high = ((total - fixed) * b + fixed for b in p["band"])
        cells = "".join(f"<td>{v:.3f}</td>" for v in (u["weights"], p["maths"], u["extra"], c["cache"], total)) + f'<td>{low:.2g} to {high:.2g}</td><td>{"yes" if p["read"] else "no"}</td>'
        rows.append(f'<tr><th scope="row">{escape(p["name"])}</th>{cells}</tr>')
    head = "".join(f'<th scope="col">{h}</th>' for h in ("Model", "Weights", "Maths and the rest", "Unexplained", "Notes", "Total", "Range", "GPU readings"))
    return f'<div class="scroll" tabindex="0" role="region" aria-label="Joules per token for each model"><table class="plain"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def coverage_figure() -> str:
    return '<div class="scroll" tabindex="0" role="region" aria-label="Percentage of the experts read, by requests at once"><ol class="columns measured">' + "".join(
        f'<li><b>{share:g}</b><i style="--v:{share / 100:g}"></i><span>{users}</span></li>' for users, share in COVERAGE) + "</ol></div>"
