#!/usr/bin/env python3
"""Generate Gramly's Energy Anatomy Model Gallery (JSON, CSV and docs/gallery.html).

Usage:
    python3 scripts/no_network.py -- python3 scripts/build_energy_gallery.py
    python3 scripts/no_network.py -- python3 scripts/build_energy_gallery.py --check
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
OUT_JSON = DATA_DIR / "energy_gallery.json"
OUT_CSV = DATA_DIR / "energy_gallery.csv"
OUT_HTML = DOCS_DIR / "gallery.html"

REF_IN_TOKENS = 1000
REF_OUT_TOKENS = 1000
CTX_DELTA_TOKENS = 10000

# Canonical open-weight models to include (avoiding trivial alias duplicates in MODELS).
SKIP_OPEN_ALIASES = {
    "deepseek/deepseek-chat",
    "deepseek/deepseek-chat-v3",
    "deepseek/deepseek-chat-v3-0324",
    "deepseek/deepseek-r1-0528",
    "moonshotai/kimi-k2",
    "qwen/qwen3-coder-480b-a35b-instruct-fp8",
    "qwen/qwen3-coder-30b-a3b-instruct",
}

CLOSED_DISPLAY = {
    "gpt-astra": ("GPT-6 Astra", "OpenAI", "openai/gpt-6-astra", "OpenAI"),
    "gpt-sol-5": ("GPT-5.5 / 5.6 Sol", "OpenAI", "openai/gpt-5.6-sol", "OpenAI"),
    "gpt-6-sol": ("GPT-6 Sol", "OpenAI", "openai/gpt-6-sol", "OpenAI"),
    "gpt-terra": ("GPT-5.4 / 5.6 Terra", "OpenAI", "openai/gpt-5.4", "OpenAI"),
    "gpt-5.2": ("GPT-5.2", "OpenAI", "openai/gpt-5.2", "OpenAI"),
    "gpt-luna": ("GPT-5.6 / 6 Luna", "OpenAI", "openai/gpt-6-luna", "OpenAI"),
    "gpt-5.4-mini": ("GPT-5.4 mini", "OpenAI", "openai/gpt-5.4-mini", "OpenAI"),
    "claude-fable": ("Claude Fable / Mythos 5", "Anthropic", "anthropic/claude-fable-5", "Anthropic"),
    "claude-opus-5.5": ("Claude Opus 5.5", "Anthropic", "anthropic/claude-opus-5.5", "Anthropic"),
    "claude-opus-5": ("Claude Opus 5", "Anthropic", "anthropic/claude-opus-5", "Anthropic"),
    "claude-sonnet-5": ("Claude Sonnet 5 / 5.5", "Anthropic", "anthropic/claude-sonnet-5.5", "Anthropic"),
    "claude-haiku": ("Claude Haiku 4.5 / 5.5", "Anthropic", "anthropic/claude-haiku-5.5", "Anthropic"),
    "gemini-4-neon": ("Gemini 4 Neon", "Google", "google/gemini-4-neon", "Google (Gemini)"),
    "gemini-3-pro": ("Gemini 3 / 3.1 Pro", "Google", "google/gemini-3.1-pro", "Google (Gemini)"),
    "gemini-3-flash": ("Gemini 3 Flash", "Google", "google/gemini-3-flash", "Google (Gemini)"),
}

CLOSED_FLOOR_KEYS = {
    "gpt-terra": "openai/gpt-5.4",
    "gpt-5.4-mini": "openai/gpt-5.4-mini",
    "claude-opus-5": "anthropic/claude-opus-4.6",
    "claude-opus-5.5": "anthropic/claude-opus-4.6",
    "claude-sonnet-5": "anthropic/claude-sonnet-4.6",
    "claude-haiku": "anthropic/claude-haiku-4.5",
    "gemini-3-flash": "google/gemini-3-flash",
}

PARETO_MAP = {
    "deepseek/deepseek-v3.1": "deepseek-v3.2",
    "deepseek/deepseek-r1": "deepseek-v3.2-reasoner",
    "z-ai/glm-5": "glm-5",
    "moonshotai/kimi-k2.5": "kimi-k2.5",
    "minimax/minimax-m2.5": "minimax-m2.5",
    "claude-opus-5": "claude-4.5-opus",
    "claude-sonnet-5": "claude-4.5-sonnet",
    "gpt-5.2": "gpt-5.2",
    "gemini-3-flash": "gemini-3-flash",
}

MAKER_DISCLOSURE_KEY = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google (Gemini)",
    "deepseek": "DeepSeek",
    "mistralai": "Mistral",
    "meta-llama": "Meta (Llama)",
    "qwen": "Alibaba (Qwen)",
    "moonshotai": "Moonshot",
    "z-ai": "Zhipu (GLM)",
    "minimax": "MiniMax",
    "microsoft": "Azure",
}

MAKER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "deepseek": "DeepSeek",
    "mistralai": "Mistral",
    "meta-llama": "Meta",
    "qwen": "Alibaba Qwen",
    "moonshotai": "Moonshot AI",
    "z-ai": "Z.ai (GLM)",
    "minimax": "MiniMax",
    "microsoft": "Microsoft",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pretty_open_name(model_id: str) -> str:
    slug = model_id.split("/", 1)[-1]
    replacements = {
        "deepseek-v3.1": "DeepSeek-V3.1",
        "deepseek-r1": "DeepSeek-R1",
        "kimi-k2.5": "Kimi K2.5",
        "glm-5": "GLM-5",
        "glm-4.5": "GLM-4.5",
        "qwen3-coder": "Qwen3-Coder 480B",
        "qwen3.5-397b-a17b": "Qwen3.5 397B-A17B",
        "qwen3-235b-a22b": "Qwen3 235B-A22B",
        "qwen3-30b-a3b": "Qwen3 30B-A3B",
        "qwen3-32b": "Qwen3 32B",
        "qwen3-14b": "Qwen3 14B",
        "qwen3-8b": "Qwen3 8B",
        "qwen-2.5-72b-instruct": "Qwen2.5 72B",
        "qwen-2.5-7b-instruct": "Qwen2.5 7B",
        "llama-4-maverick": "Llama 4 Maverick",
        "llama-4-scout": "Llama 4 Scout",
        "llama-3.1-405b-instruct": "Llama 3.1 405B",
        "llama-3.3-70b-instruct": "Llama 3.3 70B",
        "llama-3.1-70b-instruct": "Llama 3.1 70B",
        "llama-3.1-8b-instruct": "Llama 3.1 8B",
        "mixtral-8x22b-instruct": "Mixtral 8x22B",
        "mixtral-8x7b-instruct": "Mixtral 8x7B",
        "mistral-large-2411": "Mistral Large 2 (123B)",
        "mistral-small-24b-instruct-2501": "Mistral Small 24B",
        "mistral-nemo": "Mistral NeMo 12B",
        "gemma-4-26b-a4b-it": "Gemma 4 26B-A4B",
        "gemma-3-27b-it": "Gemma 3 27B",
        "gemma-3-12b-it": "Gemma 3 12B",
        "gpt-oss-120b": "gpt-oss-120b",
        "gpt-oss-20b": "gpt-oss-20b",
        "minimax-m2.5": "MiniMax M2.5",
        "phi-4": "Phi-4 14B",
        "phi-3.5-mini-instruct": "Phi-3.5 Mini 3.8B",
    }
    return replacements.get(slug, slug.replace("-", " ").title())


def _normalize_mle_key(model_id: str) -> str:
    return model_id.lower().split("/", 1)[-1].replace("-fp8", "").replace("-bf16", "")


def _build_entry_fp(model_id: str, provider: str, total_b: float, active_b: float,
                    t_in: int = REF_IN_TOKENS, t_out: int = REF_OUT_TOKENS,
                    t_cached: int = 0) -> tc.Footprint:
    gen = {
        "model": model_id,
        "provider_name": provider,
        "native_tokens_prompt": t_in,
        "native_tokens_completion": t_out,
        "native_tokens_cached": t_cached,
    }
    return tc.footprint(gen, total_b=total_b, active_b=active_b, offline=True)


def _extract_stack(fp: tc.Footprint) -> dict[str, float]:
    pb = fp.power_breakdown or {}
    shares = pb.get("shares_of_utility") or {}
    active_s = float(shares.get("active_silicon", 0.40))
    host_s = float(shares.get("rack_host", 0.25)) + float(shares.get("vrm_pdn", 0.05))
    idle_s = float(shares.get("fleet_idle", 0.10)) + float(shares.get("cluster_fabric", 0.0))
    fac_s = float(shares.get("facility", 0.20))
    tot = active_s + host_s + idle_s + fac_s
    if tot <= 0:
        return {"active_silicon": 0.40, "host_vrm": 0.30, "fleet_idle": 0.10, "facility_pue": 0.20}
    return {
        "active_silicon": round(active_s / tot, 4),
        "host_vrm": round(host_s / tot, 4),
        "fleet_idle": round(idle_s / tot, 4),
        "facility_pue": round(fac_s / tot, 4),
    }


def _quadrature_band(mid: float, s_lo: float, s_hi: float, z_lo: float, z_hi: float) -> tuple[float, float]:
    """Combine serving band (s_lo, s_hi) and size band (z_lo, z_hi) in log-space quadrature."""
    if mid <= 0:
        return 0.0, 0.0
    d_lo = math.hypot(
        math.log(max(s_lo, 1e-9) / mid),
        math.log(max(z_lo, 1e-9) / mid),
    )
    d_hi = math.hypot(
        math.log(max(s_hi, 1e-9) / mid),
        math.log(max(z_hi, 1e-9) / mid),
    )
    return mid * math.exp(-d_lo), mid * math.exp(d_hi)


def build_gallery_data() -> dict:
    mle = _load_json(DATA_DIR / "mlenergy_v3.json")
    infx = _load_json(DATA_DIR / "inferencex_power.json")
    disc = _load_json(DATA_DIR / "disclosure_index.json")
    pareto = _load_json(DATA_DIR / "pareto_results.json")
    closed = _load_json(DATA_DIR / "closed_model_sizes.json")
    prices = _load_json(DATA_DIR / "list_prices.json").get("models", {})

    mle_slugs = {
        _normalize_mle_key(r["model_id"])
        for r in mle.get("rows", [])
        if isinstance(r, dict) and r.get("model_id")
    }
    # InferenceX metered models (exclude rows marked gpu_tdp_provisioned only)
    infx_metered = set()
    for mid, info in infx.get("models", {}).items():
        rows = info if isinstance(info, list) else info.get("rows", info.get("configs", []))
        if isinstance(rows, list) and any(
            isinstance(r, dict) and r.get("power_source", "") != "gpu_tdp_provisioned"
            for r in rows
        ):
            infx_metered.add(mid.lower())
        elif isinstance(info, dict) and info.get("power_source", "") != "gpu_tdp_provisioned":
            infx_metered.add(mid.lower())
    infx_metered.discard("meta-llama/llama-3.3-70b-instruct")

    disc_by_name = {
        c["name"]: {"tier": c.get("tier", "U"), "share_pct": c.get("share_pct")}
        for c in disc.get("companies", [])
    }
    pareto_models = pareto.get("models", {})
    floors = closed.get("floors", {})

    cards: list[dict] = []

    # 1. Open-weight models from token_carbon.MODELS
    for model_id, (tot_b, act_b) in sorted(tc.MODELS.items()):
        if model_id in SKIP_OPEN_ALIASES:
            continue
        maker_key = model_id.split("/", 1)[0]
        maker = MAKER_LABELS.get(maker_key, maker_key.title())
        is_moe = act_b < 0.99 * tot_b
        slug = _normalize_mle_key(model_id)
        in_mle = slug in mle_slugs
        in_infx = model_id.lower() in infx_metered

        if in_mle and in_infx:
            epistemic = "metered"
            epistemic_label = "Metered (ML.ENERGY + InferenceX)"
        elif in_mle:
            epistemic = "metered"
            epistemic_label = "Metered (ML.ENERGY v3)"
        elif in_infx:
            epistemic = "metered"
            epistemic_label = "Metered (InferenceX)"
        else:
            epistemic = "open_modelled"
            epistemic_label = "Open weights (modelled)"

        fp = _build_entry_fp(model_id, "", float(tot_b), float(act_b))
        fp_ctx = _build_entry_fp(
            model_id, "", float(tot_b), float(act_b),
            t_in=REF_IN_TOKENS + CTX_DELTA_TOKENS,
            t_out=REF_OUT_TOKENS,
            t_cached=CTX_DELTA_TOKENS,
        )
        ctx_delta_wh = max(0.0, fp_ctx.energy_wh - fp.energy_wh)

        disc_key = MAKER_DISCLOSURE_KEY.get(maker_key, "")
        disc_info = disc_by_name.get(disc_key, {"tier": "U", "share_pct": None})

        p_key = PARETO_MAP.get(model_id)
        p_row = pareto_models.get(p_key) if p_key else None
        swe_pjm_g = p_row.get("pjm") if isinstance(p_row, dict) else None
        swe_res = p_row.get("res") if isinstance(p_row, dict) else None

        pr = prices.get(model_id)
        price_in = pr.get("input") if isinstance(pr, dict) else None
        price_out = pr.get("output") if isinstance(pr, dict) else None
        cost_ref = (
            round((REF_IN_TOKENS * float(price_in) + REF_OUT_TOKENS * float(price_out)) / 1e6, 6)
            if (price_in is not None and price_out is not None)
            else None
        )

        cards.append({
            "id": model_id,
            "name": _pretty_open_name(model_id),
            "maker": maker,
            "open_weight": True,
            "architecture": "MoE" if is_moe else "Dense",
            "epistemic": epistemic,
            "epistemic_label": epistemic_label,
            "total_b_low": round(float(tot_b), 1),
            "total_b_mid": round(float(tot_b), 1),
            "total_b_high": round(float(tot_b), 1),
            "active_b_low": round(float(act_b), 1),
            "active_b_mid": round(float(act_b), 1),
            "active_b_high": round(float(act_b), 1),
            "active_ratio_pct": round(100.0 * float(act_b) / float(tot_b), 1),
            "floor_b": None,
            "wh_mid": round(fp.energy_wh, 4),
            "wh_low": round(fp.energy_wh_low, 4),
            "wh_high": round(fp.energy_wh_high, 4),
            "g_mid": round(fp.usage_g_mid, 4),
            "g_low": round(fp.usage_g_low, 4),
            "g_high": round(fp.usage_g_high, 4),
            "embodied_g": round(fp.embodied_g, 4),
            "spread_factor": round(fp.usage_g_high / max(fp.usage_g_low, 1e-9), 2),
            "ctx_10k_wh": round(ctx_delta_wh, 4),
            "stack": _extract_stack(fp),
            "disclosure_tier": disc_info["tier"],
            "disclosure_org": disc_key or maker,
            "swe_bench_g_pjm": round(float(swe_pjm_g), 2) if swe_pjm_g is not None else None,
            "swe_bench_res_pct": round(float(swe_res), 1) if swe_res is not None else None,
            "price_in_m": round(float(price_in), 4) if price_in is not None else None,
            "price_out_m": round(float(price_out), 4) if price_out is not None else None,
            "cost_ref_usd": cost_ref,
            "basis": (
                "Published weights; calibrated against ML.ENERGY v3 / InferenceX power telemetry."
                if epistemic == "metered"
                else "Published weights; physics-modelled from dense/MoE H100 calibration."
            ),
            "label_href": f"./label.html?model={model_id}",
            "arch_gallery_url": "https://sebastianraschka.com/llm-architecture-gallery/",
        })

    # 2. Named closed-model families from data/closed_model_sizes.json
    tiers = closed.get("tiers", {})
    for tier_key, (display_name, maker, slug_id, disc_org) in CLOSED_DISPLAY.items():
        row = tiers.get(tier_key)
        if not row:
            continue
        lo_t, lo_a = row["low"]
        mid_t, mid_a = row["mid"]
        hi_t, hi_a = row["high"]
        floor_key = CLOSED_FLOOR_KEYS.get(tier_key)
        floor_b = floors.get(floor_key) if floor_key else None

        ev = str(row.get("evidence", "weak")).lower()
        if "moderate" in ev or floor_b is not None:
            epistemic = "closed_probed"
            epistemic_label = "Closed (probed / floored)"
        else:
            epistemic = "closed_estimated"
            epistemic_label = "Closed (estimated)"

        fp_lo = _build_entry_fp(slug_id, maker, float(lo_t), float(lo_a))
        fp_mid = _build_entry_fp(slug_id, maker, float(mid_t), float(mid_a))
        fp_hi = _build_entry_fp(slug_id, maker, float(hi_t), float(hi_a))
        fp_ctx = _build_entry_fp(
            slug_id, maker, float(mid_t), float(mid_a),
            t_in=REF_IN_TOKENS + CTX_DELTA_TOKENS,
            t_out=REF_OUT_TOKENS,
            t_cached=CTX_DELTA_TOKENS,
        )
        ctx_delta_wh = max(0.0, fp_ctx.energy_wh - fp_mid.energy_wh)

        wh_lo, wh_hi = _quadrature_band(
            fp_mid.energy_wh, fp_mid.energy_wh_low, fp_mid.energy_wh_high,
            fp_lo.energy_wh, fp_hi.energy_wh,
        )
        g_lo, g_hi = _quadrature_band(
            fp_mid.usage_g_mid, fp_mid.usage_g_low, fp_mid.usage_g_high,
            fp_lo.usage_g_mid, fp_hi.usage_g_mid,
        )

        disc_info = disc_by_name.get(disc_org, {"tier": "U", "share_pct": None})
        p_key = PARETO_MAP.get(tier_key)
        p_row = pareto_models.get(p_key) if p_key else None
        swe_pjm_g = p_row.get("pjm") if isinstance(p_row, dict) else None
        swe_res = p_row.get("res") if isinstance(p_row, dict) else None

        pr = prices.get(slug_id)
        price_in = pr.get("input") if isinstance(pr, dict) else None
        price_out = pr.get("output") if isinstance(pr, dict) else None
        cost_ref = (
            round((REF_IN_TOKENS * float(price_in) + REF_OUT_TOKENS * float(price_out)) / 1e6, 6)
            if (price_in is not None and price_out is not None)
            else None
        )

        cards.append({
            "id": slug_id,
            "name": display_name,
            "maker": maker,
            "open_weight": False,
            "architecture": "MoE (inferred)",
            "epistemic": epistemic,
            "epistemic_label": epistemic_label,
            "total_b_low": round(float(lo_t), 1),
            "total_b_mid": round(float(mid_t), 1),
            "total_b_high": round(float(hi_t), 1),
            "active_b_low": round(float(lo_a), 1),
            "active_b_mid": round(float(mid_a), 1),
            "active_b_high": round(float(hi_a), 1),
            "active_ratio_pct": round(100.0 * float(mid_a) / float(mid_t), 1),
            "floor_b": int(floor_b) if floor_b is not None else None,
            "wh_mid": round(fp_mid.energy_wh, 4),
            "wh_low": round(wh_lo, 4),
            "wh_high": round(wh_hi, 4),
            "g_mid": round(fp_mid.usage_g_mid, 4),
            "g_low": round(g_lo, 4),
            "g_high": round(g_hi, 4),
            "embodied_g": round(fp_mid.embodied_g, 4),
            "spread_factor": round(g_hi / max(g_lo, 1e-9), 2),
            "ctx_10k_wh": round(ctx_delta_wh, 4),
            "stack": _extract_stack(fp_mid),
            "disclosure_tier": disc_info["tier"],
            "disclosure_org": disc_org,
            "swe_bench_g_pjm": round(float(swe_pjm_g), 2) if swe_pjm_g is not None else None,
            "swe_bench_res_pct": round(float(swe_res), 1) if swe_res is not None else None,
            "price_in_m": round(float(price_in), 4) if price_in is not None else None,
            "price_out_m": round(float(price_out), 4) if price_out is not None else None,
            "cost_ref_usd": cost_ref,
            "basis": str(row.get("basis", "Undisclosed parameters; sized by family evidence.")),
            "label_href": "./disclosure-index.html",
            "arch_gallery_url": None,
        })

    cards.sort(key=lambda c: (c["g_mid"], c["name"].lower()))

    open_spreads = sorted(c["spread_factor"] for c in cards if c["open_weight"])
    closed_spreads = sorted(c["spread_factor"] for c in cards if not c["open_weight"])

    return {
        "_meta": {
            "version": "1.0",
            "generator": "scripts/build_energy_gallery.py",
            "reference_request": {
                "tokens_in": REF_IN_TOKENS,
                "tokens_out": REF_OUT_TOKENS,
                "context_delta_cached_tokens": CTX_DELTA_TOKENS,
                "grid_basis": "offline annual grid factors (token_carbon.footprint)",
            },
            "summary": {
                "total_models": len(cards),
                "open_weight_models": sum(1 for c in cards if c["open_weight"]),
                "closed_weight_models": sum(1 for c in cards if not c["open_weight"]),
                "metered_models": sum(1 for c in cards if c["epistemic"] == "metered"),
                "median_open_spread_x": open_spreads[len(open_spreads) // 2] if open_spreads else 0.0,
                "median_closed_spread_x": closed_spreads[len(closed_spreads) // 2] if closed_spreads else 0.0,
            },
        },
        "models": cards,
    }


def _fmt_num(val: float, digits: int = 2) -> str:
    if val >= 100:
        return f"{val:.0f}"
    if val >= 10:
        return f"{val:.1f}"
    if val >= 1:
        return f"{val:.2f}"
    if val >= 0.05:
        return f"{val:.3f}"
    return f"{val:.4f}"


def _fmt_size(c: dict) -> str:
    if c["open_weight"]:
        if c["architecture"] == "Dense":
            return f"{c['total_b_mid']:g}B dense"
        return f"{c['total_b_mid']:g}B / {c['active_b_mid']:g}B ({c['active_ratio_pct']:.1f}%)"
    base = f"{c['total_b_low']:g}-{c['total_b_high']:g}B tot ({c['active_b_low']:g}-{c['active_b_high']:g}B act)"
    if c["floor_b"]:
        return f"{base}; floor >= {c['floor_b']}B"
    return base


def _whisker_svg(c: dict, g_min_log: float, g_max_log: float) -> str:
    """Compact log-scale uncertainty whisker SVG on a shared global axis."""
    w, h = 280, 44
    pad_l, pad_r = 10, 10
    span = w - pad_l - pad_r

    def x_pos(val: float) -> float:
        lv = math.log10(max(val, 1e-4))
        t = (lv - g_min_log) / max(g_max_log - g_min_log, 1e-6)
        return pad_l + max(0.0, min(1.0, t)) * span

    x_lo = x_pos(c["g_low"])
    x_mid = x_pos(c["g_mid"])
    x_hi = x_pos(c["g_high"])
    bar_w = max(2.0, x_hi - x_lo)
    accent = "#08626b" if c["open_weight"] else "#920f39"
    fill = "#9dd1d4" if c["open_weight"] else "#e9b5c4"

    ticks = []
    for v, lbl in ((0.01, "0.01g"), (0.1, "0.1g"), (1.0, "1g"), (10.0, "10g")):
        tx = x_pos(v)
        ticks.append(
            f'<line x1="{tx:.1f}" y1="24" x2="{tx:.1f}" y2="29" stroke="currentColor" stroke-opacity="0.28" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="40" text-anchor="middle" font-size="9" fill="currentColor" fill-opacity="0.62">{lbl}</text>'
        )

    return (
        f'<svg class="whisker-svg" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Estimated {html.escape(_fmt_num(c["g_mid"]))} g CO2e per 1k output tokens '
        f'(range {html.escape(_fmt_num(c["g_low"]))} to {html.escape(_fmt_num(c["g_high"]))} g)">'
        f'<line x1="{pad_l}" y1="16" x2="{w - pad_r}" y2="16" stroke="currentColor" stroke-opacity="0.16" stroke-width="2" stroke-linecap="round"/>'
        f'<rect x="{x_lo:.1f}" y="11" width="{bar_w:.1f}" height="10" rx="3" fill="{fill}" fill-opacity="0.72"/>'
        f'<line x1="{x_lo:.1f}" y1="9" x2="{x_lo:.1f}" y2="23" stroke="{accent}" stroke-width="1.6"/>'
        f'<line x1="{x_hi:.1f}" y1="9" x2="{x_hi:.1f}" y2="23" stroke="{accent}" stroke-width="1.6"/>'
        f'<circle cx="{x_mid:.1f}" cy="16" r="4.2" fill="{accent}"/>'
        + "".join(ticks)
        + "</svg>"
    )


def _stack_svg(c: dict) -> str:
    """Compact horizontal stacked bar of utility electricity anatomy."""
    w, h = 280, 14
    st = c["stack"]
    segs = [
        ("Active silicon", st["active_silicon"], "#08626b"),
        ("Host & VRM", st["host_vrm"], "#4c9aa0"),
        ("Fleet idle", st["fleet_idle"], "#d18f52"),
        ("Facility PUE", st["facility_pue"], "#920f39"),
    ]
    x = 0.0
    parts = []
    for name, share, color in segs:
        sw = max(0.0, share * w)
        if sw > 0.2:
            parts.append(
                f'<rect x="{x:.2f}" y="1" width="{sw:.2f}" height="12" fill="{color}">'
                f"<title>{name}: {share * 100:.1f}%</title></rect>"
            )
        x += sw
    cp_id = "cp-" + re.sub(r"[^a-z0-9]+", "-", c["id"].lower()).strip("-")
    return (
        f'<svg class="stack-svg" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Energy anatomy: active silicon {st["active_silicon"]*100:.0f}%, '
        f'host and VRM {st["host_vrm"]*100:.0f}%, idle {st["fleet_idle"]*100:.0f}%, '
        f'facility PUE {st["facility_pue"]*100:.0f}%">'
        f'<clipPath id="{cp_id}"><rect x="0" y="1" width="{w}" height="12" rx="4"/></clipPath>'
        f'<g clip-path="url(#{cp_id})">{"".join(parts)}</g></svg>'
    )


def _silicon_efficiency_svg() -> str:
    """SVG range chart of MoE J/tok efficiency across curated hardware generations."""
    hw = _load_json(DATA_DIR / "provider_hardware.json").get("hardware", {})
    order = [
        ("h100", "NVIDIA H100 SXM", "#4c9aa0"),
        ("h200", "NVIDIA H200 SXM", "#08626b"),
        ("b200", "NVIDIA B200", "#08626b"),
        ("gb200", "NVIDIA GB200 NVL72", "#08626b"),
        ("gb300", "NVIDIA GB300 NVL72", "#08626b"),
        ("mi300x", "AMD Instinct MI300X", "#8a5a10"),
        ("mi355x", "AMD Instinct MI355X", "#8a5a10"),
        ("tpu_v5p", "Google TPU v5p", "#920f39"),
        ("tpu_v6e", "Google TPU v6e", "#920f39"),
        ("tpu_v7", "Google TPU v7 Ironwood", "#920f39"),
    ]
    rows = [(k, lbl, col, hw[k]["mult_moe"]) for k, lbl, col in order if k in hw]
    w, pad_l, pad_r, row_h, top = 540, 168, 54, 26, 20
    h = top + len(rows) * row_h + 28
    span = w - pad_l - pad_r
    max_x = 1.6

    def xpos(v: float) -> float:
        return pad_l + max(0.0, min(1.0, v / max_x)) * span

    parts = []
    for tick in (0.0, 0.5, 1.0, 1.5):
        tx = xpos(tick)
        dash = ' stroke-dasharray="3 3"' if tick == 1.0 else ""
        op = "0.45" if tick == 1.0 else "0.14"
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" y2="{h - 24}" '
            f'stroke="currentColor" stroke-opacity="{op}" stroke-width="1"{dash}/>'
            f'<text x="{tx:.1f}" y="{h - 8}" text-anchor="middle" font-size="10.5" '
            f'fill="currentColor" fill-opacity="0.65">{tick:.1f}x</text>'
        )
    for i, (_, lbl, col, band) in enumerate(rows):
        y = top + i * row_h + 10
        lo, mid, hi = float(band[0]), float(band[1]), float(band[2])
        xlo, xmid, xhi = xpos(lo), xpos(mid), xpos(hi)
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4}" text-anchor="end" font-size="11.5" '
            f'fill="currentColor">{html.escape(lbl)}</text>'
            f'<rect x="{xlo:.1f}" y="{y - 5}" width="{max(3.0, xhi - xlo):.1f}" height="10" '
            f'rx="3" fill="{col}" fill-opacity="0.28"/>'
            f'<circle cx="{xmid:.1f}" cy="{y}" r="4.5" fill="{col}"/>'
            f'<text x="{w - 4}" y="{y + 4}" text-anchor="end" font-size="11" font-weight="600" '
            f'fill="currentColor">{mid:.2f}x</text>'
        )
    return (
        f'<svg class="tl-svg" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Relative MoE inference energy per output token across GPU and TPU generations compared to H100 SXM">'
        + "".join(parts)
        + "</svg>"
    )


def _transparency_gap_svg(cards: list[dict]) -> tuple[str, str]:
    """SVG comparing median 90% energy (Wh) band width across epistemic evidence tiers."""
    groups = [
        ("metered", "Metered (GPU telemetry)", "#08626b"),
        ("open_modelled", "Open weights (modelled)", "#2c6b8e"),
        ("closed_probed", "Closed (probed bounds)", "#9e5a22"),
        ("closed_estimated", "Closed (estimated)", "#920f39"),
    ]
    stats = []
    for key, lbl, col in groups:
        vals = sorted(
            c["wh_high"] / c["wh_low"]
            for c in cards
            if c["epistemic"] == key and c.get("wh_low", 0) > 0
        )
        if not vals:
            continue
        med = vals[len(vals) // 2]
        stats.append((lbl, col, len(vals), med))

    w, pad_l, pad_r, row_h, top = 540, 178, 72, 36, 18
    h = top + len(stats) * row_h + 24
    span = w - pad_l - pad_r
    max_s = max((s[3] for s in stats), default=10.0) * 1.12
    parts = []
    for i, (lbl, col, cnt, med) in enumerate(stats):
        y = top + i * row_h + 14
        bw = max(4.0, (med / max(max_s, 1e-6)) * span)
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4}" text-anchor="end" font-size="11.5" '
            f'fill="currentColor">{html.escape(lbl)}</text>'
            f'<rect x="{pad_l}" y="{y - 8}" width="{bw:.1f}" height="16" rx="4" fill="{col}" fill-opacity="0.82"/>'
            f'<text x="{pad_l + bw + 6:.1f}" y="{y + 4}" font-size="11.5" font-weight="700" '
            f'fill="currentColor">{med:.1f}x ({cnt})</text>'
        )
    parts.append(
        f'<text x="{pad_l}" y="{h - 6}" font-size="10.5" fill="currentColor" fill-opacity="0.65">'
        f'Median 90% energy band width (Wh high / low, excl. grid spread) and model count</text>'
    )
    svg = (
        f'<svg class="tl-svg" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Median 90 percent energy uncertainty band width by epistemic evidence tier">'
        + "".join(parts)
        + "</svg>"
    )

    disc_idx = _load_json(DATA_DIR / "disclosure_index.json")
    meta = disc_idx.get("_meta", {})
    summary = disc_idx.get("summary", {})
    tiers = summary.get("tier_counts", {})
    tier_txt = ", ".join(f"Tier {k}: {tiers[k]}" for k in ("S", "A", "B", "C", "D", "F") if tiers.get(k))
    hist_note = (
        f"Latest Disclosure Index snapshot ({meta.get('as_of', 'n/a')}, {summary.get('company_count', 0)} companies): "
        f"{tier_txt}."
    )
    return svg, hist_note


def render_csv(data: dict) -> str:
    buf = io.StringIO()
    fields = [
        "id", "name", "maker", "open_weight", "architecture", "epistemic", "epistemic_label",
        "total_b_low", "total_b_mid", "total_b_high",
        "active_b_low", "active_b_mid", "active_b_high", "active_ratio_pct", "floor_b",
        "wh_low", "wh_mid", "wh_high", "g_low", "g_mid", "g_high", "embodied_g",
        "spread_factor", "ctx_10k_wh", "disclosure_tier", "disclosure_org",
        "swe_bench_g_pjm", "swe_bench_res_pct", "price_in_m", "price_out_m", "cost_ref_usd", "basis",
    ]
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for c in data["models"]:
        w.writerow({k: c.get(k) for k in fields})
    return buf.getvalue()


def render_html(data: dict) -> str:
    meta = data["_meta"]
    summ = meta["summary"]
    cards = data["models"]
    g_min_log = math.log10(0.005)
    g_max_log = math.log10(50.0)

    card_blocks = []
    for c in cards:
        ep_cls = {
            "metered": "ep-metered",
            "open_modelled": "ep-open",
            "closed_probed": "ep-probed",
            "closed_estimated": "ep-est",
        }[c["epistemic"]]
        tier = c["disclosure_tier"]
        arch_tag = "moe" if "MoE" in c["architecture"] else "dense"
        swe_cell = (
            f"{c['swe_bench_g_pjm']:.1f} g ({c['swe_bench_res_pct']:.0f}% solve)"
            if c["swe_bench_g_pjm"] is not None
            else "n/a"
        )
        arch_link = (
            f'<a href="{html.escape(c["arch_gallery_url"])}" target="_blank" rel="noopener">Architecture (Raschka)</a>'
            if c["arch_gallery_url"]
            else '<a href="./disclosure-index.html">Disclosure profile</a>'
        )
        card_json = html.escape(json.dumps({
            "id": c["id"],
            "name": c["name"],
            "maker": c["maker"],
            "open_weight": c["open_weight"],
            "architecture": c["architecture"],
            "epistemic_label": c["epistemic_label"],
            "size_text": _fmt_size(c),
            "wh_low": c["wh_low"], "wh_mid": c["wh_mid"], "wh_high": c["wh_high"],
            "g_low": c["g_low"], "g_mid": c["g_mid"], "g_high": c["g_high"],
            "embodied_g": c["embodied_g"],
            "spread_factor": c["spread_factor"],
            "ctx_10k_wh": c["ctx_10k_wh"],
            "stack": c["stack"],
            "disclosure_tier": tier,
            "disclosure_org": c["disclosure_org"],
            "swe_bench": swe_cell,
            "price_in_m": c["price_in_m"],
            "price_out_m": c["price_out_m"],
            "cost_ref_usd": c["cost_ref_usd"],
            "basis": c["basis"],
        }, separators=(",", ":")))

        card_blocks.append(f"""<article class="mcard"
  data-id="{html.escape(c['id'])}"
  data-name="{html.escape(c['name'].lower())}"
  data-maker="{html.escape(c['maker'].lower())}"
  data-open="{'open' if c['open_weight'] else 'closed'}"
  data-epistemic="{html.escape(c['epistemic'])}"
  data-arch="{arch_tag}"
  data-gmid="{c['g_mid']}"
  data-spread="{c['spread_factor']}"
  data-total="{c['total_b_mid']}"
  data-payload="{card_json}">
  <div class="mcard-head">
    <div>
      <div class="mcard-maker">{html.escape(c['maker'])}</div>
      <h3 class="mcard-title">{html.escape(c['name'])}</h3>
    </div>
    <span class="badge t-{html.escape(tier)}" title="Maker impact-weighted disclosure tier ({html.escape(c['disclosure_org'])})">Maker: Tier {html.escape(tier)}</span>
  </div>
  <div class="mcard-badges">
    <span class="badge {ep_cls}">{html.escape(c['epistemic_label'])}</span>
    <span class="badge b-arch">{html.escape(c['architecture'])}</span>
  </div>
  <button type="button" class="viz-btn" aria-label="Inspect enlarged energy anatomy for {html.escape(c['name'])}">
    <div class="headline-num">
      <b>{_fmt_num(c['g_mid'])} g</b> <span>CO2e / 1k out tok</span>
      <span class="spread-pill">{c['spread_factor']:.1f}x band</span>
    </div>
    {_whisker_svg(c, g_min_log, g_max_log)}
    <div class="stack-row">
      <span class="stack-lbl">Utility Wh anatomy</span>
      {_stack_svg(c)}
    </div>
  </button>
  <dl class="facts">
    <div><dt>Size &amp; sparsity</dt><dd>{html.escape(_fmt_size(c))}</dd></div>
    <div><dt>IT electricity</dt><dd>{_fmt_num(c['wh_mid'])} Wh ({_fmt_num(c['wh_low'])}-{_fmt_num(c['wh_high'])})</dd></div>
    <div><dt>Carbon range</dt><dd>{_fmt_num(c['g_low'])}-{_fmt_num(c['g_high'])} g (+{_fmt_num(c['embodied_g'])} g emb.)</dd></div>
    <div><dt>+10k cached ctx</dt><dd>+{_fmt_num(c['ctx_10k_wh'])} Wh</dd></div>
    <div><dt>SWE-bench (PJM)</dt><dd>{html.escape(swe_cell)}</dd></div>
  </dl>
  <div class="mcard-links">
    <a href="{html.escape(c['label_href'])}">Carbon label</a>
    <a href="./datacenter.html">Power map</a>
    {arch_link}
  </div>
  <div class="mcard-cmp">
    <button type="button" class="cmp-btn" data-slot="a" data-model="{html.escape(c['id'])}">Set as A</button>
    <button type="button" class="cmp-btn" data-slot="b" data-model="{html.escape(c['id'])}">Set as B</button>
  </div>
</article>""")

    opt_html = "\n".join(
        f'      <option value="{html.escape(c["id"])}">{html.escape(c["name"])} ({html.escape(c["maker"])})</option>'
        for c in sorted(cards, key=lambda x: (x["maker"].lower(), x["name"].lower()))
    )
    silicon_svg = _silicon_efficiency_svg()
    transp_svg, hist_note = _transparency_gap_svg(cards)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Energy Anatomy Gallery | Gramly</title>
<meta name="description" content="Visual reference gallery of LLM inference energy and carbon anatomy across open-weight and closed models, showing uncertainty bands, power stacks, and disclosure tiers.">
<link rel="icon" type="image/svg+xml" href="./favicon.svg">
<link rel="stylesheet" href="./theme.css">
<style>
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:12px;margin-top:18px}}
.toolbar{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0}}
.toolbar input[type="search"]{{flex:1 1 210px}}
.pills{{display:flex;flex-wrap:wrap;gap:6px}}
.pill{{min-height:40px;padding:6px 12px;border:1px solid var(--rule);border-radius:999px;background:var(--surface);color:var(--ink);font:600 13px/1.2 var(--sans);cursor:pointer}}
.pill[aria-pressed="true"]{{background:var(--accent);color:var(--bg);border-color:transparent}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:13px;color:var(--secondary);margin:8px 0 16px}}
.legend span{{display:inline-flex;align-items:center;gap:6px}}
.sw{{width:12px;height:12px;border-radius:3px;display:inline-block}}
.gallery-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:16px}}
.gallery-grid.compact .facts,.gallery-grid.compact .stack-row,.gallery-grid.compact .mcard-links{{display:none}}
.mcard{{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px;display:flex;flex-direction:column;gap:10px}}
.mcard[hidden]{{display:none}}
.mcard-head{{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}}
.mcard-maker{{font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--secondary)}}
.mcard-title{{font:700 17px/1.2 var(--sans);margin:2px 0 0;color:var(--ink)}}
.mcard-badges{{display:flex;flex-wrap:wrap;gap:6px}}
.badge{{display:inline-block;padding:2px 7px;border-radius:4px;font-size:11.5px;font-weight:700;line-height:1.35}}
.ep-metered{{background:#d4ede8;color:#08555c}}
.ep-open{{background:#e1ecf4;color:#174766}}
.ep-probed{{background:#f4e2d5;color:#6e3a16}}
.ep-est{{background:#f3d8df;color:#7a1333}}
.b-arch{{background:var(--faint);color:var(--ink)}}
.t-S,.t-A{{background:#08626b;color:#fff}}
.t-B{{background:#2e7d7b;color:#fff}}
.t-C{{background:#d8e6e4;color:#1b4547}}
.t-D{{background:#eedbc7;color:#5c3712}}
.t-F{{background:#e8cbc3;color:#6c2414}}
.t-U{{background:#e3e5e4;color:#475452}}
.viz-btn{{all:unset;display:block;width:100%;cursor:pointer;padding:8px 10px;border:1px solid var(--rule);border-radius:6px;background:var(--bg);box-sizing:border-box}}
.viz-btn:hover{{border-color:var(--accent)}}
.viz-btn:focus-visible{{outline:2px solid var(--accent);outline-offset:2px}}
.headline-num{{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px;font-size:13px;color:var(--secondary);margin-bottom:4px}}
.headline-num b{{font:700 19px/1.1 var(--sans);color:var(--ink);font-variant-numeric:tabular-nums}}
.spread-pill{{margin-left:auto;font-size:11.5px;font-weight:700;color:var(--wine)}}
.whisker-svg,.stack-svg{{width:100%;height:auto;display:block;color:var(--ink)}}
.stack-row{{margin-top:6px}}
.stack-lbl{{display:block;font-size:11px;color:var(--secondary);margin-bottom:3px}}
.facts{{margin:0;display:grid;grid-template-columns:1fr;gap:4px;font-size:13px}}
.facts>div{{display:flex;justify-content:space-between;gap:10px;border-bottom:1px dashed var(--rule);padding-bottom:3px}}
.facts dt{{color:var(--secondary);font-weight:500}}
.facts dd{{margin:0;text-align:right;font-variant-numeric:tabular-nums;color:var(--ink)}}
.mcard-links{{display:flex;flex-wrap:wrap;gap:12px;font-size:12.5px;margin-top:auto;padding-top:4px}}
.mcard-cmp{{display:flex;gap:6px;padding-top:4px}}
.cmp-btn{{flex:1;min-height:36px;padding:4px 8px;border:1px solid var(--rule);border-radius:5px;background:var(--bg);color:var(--ink);font:600 12.5px/1.2 var(--sans);cursor:pointer}}
.cmp-btn:hover{{border-color:var(--accent);color:var(--accent)}}
.cmp-btn.active-a{{background:var(--accent);color:var(--bg);border-color:transparent}}
.cmp-btn.active-b{{background:var(--wine);color:var(--bg);border-color:transparent}}
.diff-controls{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:10px;align-items:end;margin:10px 0 14px}}
.diff-controls label{{display:block;font-size:12.5px;font-weight:700;color:var(--secondary);margin-bottom:4px}}
.diff-actions{{display:flex;flex-wrap:wrap;gap:8px}}
.diff-kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:10px;margin:12px 0}}
.diff-kpi{{background:var(--surface);border:1px solid var(--rule);border-top:3px solid var(--accent);border-radius:6px;padding:12px}}
.diff-kpi b{{display:block;font:700 20px/1.2 var(--sans);color:var(--ink);font-variant-numeric:tabular-nums;margin-top:2px}}
.diff-kpi small{{display:block;font-size:12px;color:var(--secondary);margin-top:3px;text-transform:none;letter-spacing:0;font-weight:400}}
.verdict-hi{{color:#08626b}}.verdict-mid{{color:#8a5a10}}.verdict-ov{{color:#920f39}}
.diff-wrap{{overflow-x:auto}}
.diff-tbl{{width:100%;border-collapse:collapse;font-size:13.5px;background:var(--surface);border:1px solid var(--rule)}}
.diff-tbl th,.diff-tbl td{{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;font-variant-numeric:tabular-nums}}
.diff-tbl th{{background:var(--faint);font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--ink)}}
.diff-tbl td:first-child{{font-weight:600;color:var(--secondary)}}
.count-line{{font-size:13.5px;color:var(--secondary);margin:4px 0 12px}}
dialog.anatomy-modal{{max-width:580px;width:92vw;border:1px solid var(--rule);border-radius:10px;background:var(--surface);color:var(--ink);padding:20px}}
dialog.anatomy-modal::backdrop{{background:rgba(20,15,12,.58)}}
.modal-head{{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px}}
.modal-basis{{font-size:13.5px;color:var(--secondary);background:var(--bg);border:1px solid var(--rule);border-radius:6px;padding:10px 12px;margin-top:12px}}
.dl-row{{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}}
.tl-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px;margin-top:12px}}
.tl-card{{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:16px}}
.tl-card h3{{margin:0 0 6px;font-size:17px}}
.tl-svg{{width:100%;height:auto;display:block;color:var(--ink);margin-top:8px}}
</style>
</head>
<body class="tool-page">
<div class="site-bar">
 <a class="brand" href="./index.html" aria-label="Gramly home">Gramly</a>
 <button type="button" hidden aria-expanded="false" aria-controls="site-links">Menu</button>
 <nav id="site-links" aria-label="Site">
  <a href="./index.html#tools">Calculator</a>
  <a href="./gallery.html" aria-current="page">Energy gallery</a>
  <a href="./label.html">Carbon label</a>
  <a href="./datacenter.html">Power map</a>
  <a href="./disclosure-index.html">Disclosure</a>
  <a href="./calibration.html">Calibration</a>
  <a href="./research.html">Research</a>
  <a href="./copilot.html">Copilot study</a>
  <a href="https://github.com/fiacrerougieux/gramly">GitHub</a>
 </nav>
</div>
<script src="./navigation.js"></script>
<main>
<header>
  <div class="eyebrow">Gramly &nbsp; / &nbsp; Energy Anatomy Gallery &nbsp; / &nbsp; Reference Request: 1k in, 1k out</div>
  <h1>LLM Energy Anatomy Gallery</h1>
  <p>A visual reference gallery of estimated inference electricity and carbon footprints across open-weight and closed models. Each card pairs a shared log-scale uncertainty whisker with its utility electricity anatomy and epistemic evidence tier. For transformer block diagrams and layer recipes, open-weight cards link out to <a href="https://sebastianraschka.com/llm-architecture-gallery/" target="_blank" rel="noopener">Sebastian Raschka's LLM Architecture Gallery</a>.</p>
  <div class="dl-row">
    <a class="btn pri" href="../data/energy_gallery.json" download="energy_gallery.json">Download JSON</a>
    <a class="btn" href="../data/energy_gallery.csv" download="energy_gallery.csv">Download CSV</a>
    <a class="btn" href="#timeline">Efficiency &amp; transparency</a>
    <a class="btn" href="./label.html">Generate Carbon Label</a>
  </div>
  <div class="stats">
    <div><b>{summ['total_models']}</b>Models profiled ({summ['open_weight_models']} open, {summ['closed_weight_models']} closed)</div>
    <div><b>{summ['metered_models']}</b>Backed by direct GPU power telemetry</div>
    <div><b>{summ['median_open_spread_x']:.1f}x</b>Median 90% band (open-weight models)</div>
    <div><b>{summ['median_closed_spread_x']:.1f}x</b>Median 90% band (closed models)</div>
  </div>
</header>

<section id="compare" aria-labelledby="sec-diff">
  <h2 id="sec-diff">Compare two models (Footprint Diff)</h2>
  <p class="note">Select any two models below, or click <b>Set as A</b> / <b>Set as B</b> on any model card. The link updates automatically so you can share exact comparisons.</p>
  <div class="diff-controls">
    <div class="field">
      <label for="sel-a">Model A</label>
      <select id="sel-a">
{opt_html}
      </select>
    </div>
    <div class="field">
      <label for="sel-b">Model B</label>
      <select id="sel-b">
{opt_html}
      </select>
    </div>
    <div class="diff-actions">
      <button type="button" class="btn" id="btn-swap">Swap A / B</button>
      <button type="button" class="btn pri" id="btn-share">Copy diff link</button>
      <button type="button" class="btn" id="btn-diff-svg">Export Diff SVG</button>
      <button type="button" class="btn" id="btn-diff-png">Export Diff PNG</button>
    </div>
  </div>
  <p class="note" id="diff-share-msg" aria-live="polite" style="min-height:18px;margin:0 0 8px"></p>
  <div class="diff-kpis" id="diff-kpis" aria-live="polite"></div>
  <div class="diff-wrap">
    <table class="diff-tbl" id="diff-tbl">
      <thead><tr><th>Metric (1k in, 1k out)</th><th id="th-a">Model A</th><th id="th-b">Model B</th><th>Delta / Ratio</th></tr></thead>
      <tbody id="diff-body"></tbody>
    </table>
  </div>
</section>

<section aria-labelledby="sec-gallery">
  <h2 id="sec-gallery">Model cards</h2>
  <div class="toolbar">
    <input type="search" id="g-search" placeholder="Filter by model or maker (e.g. DeepSeek, Opus, Qwen, Gemini)..." aria-label="Filter models">
    <select id="g-sort" aria-label="Sort models">
      <option value="gmid-asc" selected>Sort: Lowest mid g CO2e</option>
      <option value="gmid-desc">Sort: Highest mid g CO2e</option>
      <option value="spread-asc">Sort: Narrowest uncertainty</option>
      <option value="total-desc">Sort: Largest total parameters</option>
      <option value="name-asc">Sort: Name (A-Z)</option>
    </select>
    <button type="button" class="btn" id="g-view" aria-pressed="false">Compact view</button>
  </div>
  <div class="pills" role="group" aria-label="Filter category">
    <button type="button" class="pill" data-filter="all" aria-pressed="true">All ({summ['total_models']})</button>
    <button type="button" class="pill" data-filter="open" aria-pressed="false">Open-weight ({summ['open_weight_models']})</button>
    <button type="button" class="pill" data-filter="closed" aria-pressed="false">Closed ({summ['closed_weight_models']})</button>
    <button type="button" class="pill" data-filter="metered" aria-pressed="false">Metered ({summ['metered_models']})</button>
    <button type="button" class="pill" data-filter="moe" aria-pressed="false">MoE</button>
    <button type="button" class="pill" data-filter="dense" aria-pressed="false">Dense</button>
  </div>
  <div class="legend" aria-label="Energy anatomy legend">
    <span><i class="sw" style="background:#08626b"></i>Active silicon</span>
    <span><i class="sw" style="background:#4c9aa0"></i>Host CPU/DRAM &amp; VRM</span>
    <span><i class="sw" style="background:#d18f52"></i>Fleet idle</span>
    <span><i class="sw" style="background:#920f39"></i>Facility PUE</span>
    <span>Click any card's chart to inspect full breakdown.</span>
  </div>
  <p class="count-line" id="g-count" aria-live="polite">Showing {summ['total_models']} of {summ['total_models']} models.</p>
  <div class="gallery-grid" id="g-grid">
{chr(10).join(card_blocks)}
  </div>
</section>

<section id="timeline" aria-labelledby="sec-timeline" style="margin-top:28px">
  <h2 id="sec-timeline">Efficiency &amp; transparency landscape</h2>
  <p class="note">How accelerator generations shift energy per token (from <code>data/provider_hardware.json</code>) alongside how model transparency shrinks carbon uncertainty across the 49 profiled models.</p>
  <div class="tl-grid">
    <div class="tl-card">
      <h3>Hardware generation efficiency (MoE J/tok vs H100)</h3>
      <p class="note">Dots show mid multipliers; shaded bars show the curated low-to-high range relative to NVIDIA H100 SXM (1.00x dashed line).</p>
      {silicon_svg}
    </div>
    <div class="tl-card">
      <h3>The transparency gap (evidence tier vs energy band width)</h3>
      <p class="note">Direct GPU telemetry narrows the median 90% energy band sharply compared with opaque closed models (excluding grid-location spread).</p>
      {transp_svg}
      <p class="note" style="margin-top:10px">{html.escape(hist_note)} <a href="./disclosure-index.html">Explore full Disclosure Index</a>.</p>
    </div>
  </div>
</section>

<section id="cite" aria-labelledby="sec-cite" style="margin-top:28px">
  <h2 id="sec-cite">Cite this gallery</h2>
  <p class="note">Use this BibTeX entry when referencing Gramly Energy Anatomy cards, uncertainty bands, or the <code>energy_gallery.json</code> dataset in reports, RFCs, or papers.</p>
  <pre id="bibtex-box" style="background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px;overflow-x:auto;font-size:12.5px;line-height:1.5">@misc{{gramly_energy_gallery_2026,
  title        = {{Gramly LLM Energy Anatomy Gallery}},
  author       = {{Rougieux, Fiacre and Gramly Contributors}},
  year         = {{2026}},
  howpublished = {{\\url{{https://fiacrerougieux.github.io/gramly/gallery.html}}}},
  note         = {{Offline-reproducible reference dataset of LLM inference energy, uncertainty bands, and utility electricity anatomy (data/energy_gallery.json)}}
}}</pre>
  <div class="dl-row" style="margin-top:8px">
    <button type="button" class="btn" id="btn-copy-bib">Copy BibTeX</button>
    <span class="note" id="bib-msg" aria-live="polite" style="align-self:center;margin:0"></span>
  </div>
</section>

<footer>
  <p>Generated offline by <code>scripts/build_energy_gallery.py</code> from <code>token_carbon.py</code>, <code>data/closed_model_sizes.json</code>, <code>data/mlenergy_v3.json</code>, <code>data/inferencex_power.json</code>, <code>data/disclosure_index.json</code> and <code>data/pareto_results.json</code>. Reference request: {REF_IN_TOKENS} uncached input tokens + {REF_OUT_TOKENS} output tokens under offline annual grid intensity.</p>
</footer>
</main>

<dialog class="anatomy-modal" id="g-modal" aria-labelledby="m-title">
  <div class="modal-head">
    <div>
      <div class="mcard-maker" id="m-maker"></div>
      <h2 id="m-title" style="margin:4px 0 0;font-size:24px"></h2>
    </div>
    <button type="button" class="btn" id="m-close">Close</button>
  </div>
  <div id="m-body"></div>
</dialog>

<script>
(() => {{
  const grid = document.getElementById('g-grid');
  const cards = [...grid.querySelectorAll('.mcard')];
  const search = document.getElementById('g-search');
  const sortSel = document.getElementById('g-sort');
  const viewBtn = document.getElementById('g-view');
  const pills = [...document.querySelectorAll('.pill')];
  const countEl = document.getElementById('g-count');
  const modal = document.getElementById('g-modal');
  const mTitle = document.getElementById('m-title');
  const mMaker = document.getElementById('m-maker');
  const mBody = document.getElementById('m-body');
  const mClose = document.getElementById('m-close');
  const selA = document.getElementById('sel-a');
  const selB = document.getElementById('sel-b');
  const btnSwap = document.getElementById('btn-swap');
  const btnShare = document.getElementById('btn-share');
  const btnDiffSvg = document.getElementById('btn-diff-svg');
  const btnDiffPng = document.getElementById('btn-diff-png');
  const btnCopyBib = document.getElementById('btn-copy-bib');
  const bibMsg = document.getElementById('bib-msg');
  const bibBox = document.getElementById('bibtex-box');
  const shareMsg = document.getElementById('diff-share-msg');
  const diffKpis = document.getElementById('diff-kpis');
  const diffBody = document.getElementById('diff-body');
  const thA = document.getElementById('th-a');
  const thB = document.getElementById('th-b');
  const byId = new Map(cards.map(c => [c.dataset.id, JSON.parse(c.dataset.payload)]));
  let activeFilter = 'all';

  function escXml(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}

  function slugify(s) {{
    return String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'model';
  }}

  function downloadBlob(blob, filename) {{
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }}

  function downloadSvgText(svgText, filename) {{
    downloadBlob(new Blob([svgText], {{type: 'image/svg+xml;charset=utf-8'}}), filename);
  }}

  function downloadPngFromSvg(svgText, filename, w, h) {{
    const scale = 2;
    const img = new Image();
    const svgBlob = new Blob([svgText], {{type: 'image/svg+xml;charset=utf-8'}});
    const url = URL.createObjectURL(svgBlob);
    img.onload = () => {{
      const canvas = document.createElement('canvas');
      canvas.width = w * scale;
      canvas.height = h * scale;
      const ctx = canvas.getContext('2d');
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob => {{
        if (blob) downloadBlob(blob, filename);
      }}, 'image/png');
    }};
    img.src = url;
  }}

  function whiskerX(val, x0, span) {{
    const gMin = Math.log10(0.005);
    const gMax = Math.log10(50.0);
    const lv = Math.log10(Math.max(val, 1e-4));
    const t = Math.max(0, Math.min(1, (lv - gMin) / (gMax - gMin)));
    return x0 + t * span;
  }}

  function buildCardSvg(d) {{
    const w = 640, h = 420;
    const accent = d.open_weight ? '#08626b' : '#920f39';
    const fill = d.open_weight ? '#9dd1d4' : '#e9b5c4';
    const wx0 = 36, wspan = 568;
    const xLo = whiskerX(d.g_low, wx0, wspan);
    const xMid = whiskerX(d.g_mid, wx0, wspan);
    const xHi = whiskerX(d.g_high, wx0, wspan);
    const st = d.stack;
    const segs = [
      ['Active silicon', st.active_silicon, '#08626b'],
      ['Host & VRM', st.host_vrm, '#4c9aa0'],
      ['Fleet idle', st.fleet_idle, '#d18f52'],
      ['Facility PUE', st.facility_pue, '#920f39'],
    ];
    let sx = 36;
    const stackRects = segs.map(([, share, col]) => {{
      const sw = Math.max(0, share * 568);
      const r = `<rect x="${{sx.toFixed(1)}}" y="206" width="${{sw.toFixed(1)}}" height="16" fill="${{col}}"/>`;
      sx += sw;
      return r;
    }}).join('');
    const ticks = [[0.01, '0.01g'], [0.1, '0.1g'], [1, '1g'], [10, '10g']].map(([v, lbl]) => {{
      const tx = whiskerX(v, wx0, wspan);
      return `<line x1="${{tx.toFixed(1)}}" y1="158" x2="${{tx.toFixed(1)}}" y2="164" stroke="#6b655e" stroke-width="1"/>` +
             `<text x="${{tx.toFixed(1)}}" y="177" text-anchor="middle" font-size="11" fill="#6b655e">${{lbl}}</text>`;
    }}).join('');
    const rows = [
      ['Size & sparsity', d.size_text],
      ['IT electricity (1k in, 1k out)', `${{fmtG(d.wh_mid)}} Wh (${{fmtG(d.wh_low)}}-${{fmtG(d.wh_high)}} Wh)`],
      ['Operational carbon', `${{fmtG(d.g_mid)}} g CO2e (${{fmtG(d.g_low)}}-${{fmtG(d.g_high)}} g, +${{fmtG(d.embodied_g)}} g emb.)`],
      ['+10k cached context', `+${{fmtG(d.ctx_10k_wh)}} Wh`],
      ['List price / SWE-bench (PJM)', `${{fmtCost(d.cost_ref_usd)}} | ${{d.swe_bench}}`],
    ].map(([k, v], i) => {{
      const y = 266 + i * 24;
      return `<text x="36" y="${{y}}" font-size="12.5" fill="#5e5750">${{escXml(k)}}</text>` +
             `<text x="604" y="${{y}}" text-anchor="end" font-size="12.5" font-weight="600" fill="#1b1917">${{escXml(v)}}</text>` +
             `<line x1="36" y1="${{y + 6}}" x2="604" y2="${{y + 6}}" stroke="#e4dfd7" stroke-dasharray="3 3"/>`;
    }}).join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${{w}}" height="${{h}}" viewBox="0 0 ${{w}} ${{h}}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">` +
      `<rect width="${{w}}" height="${{h}}" rx="12" fill="#fcfaf7" stroke="#d8d1c7" stroke-width="1.5"/>` +
      `<rect x="0" y="0" width="${{w}}" height="6" rx="3" fill="${{accent}}"/>` +
      `<text x="36" y="34" font-size="11.5" font-weight="700" fill="#5e5750" letter-spacing="0.8">${{escXml(d.maker.toUpperCase())}} | ${{escXml(d.epistemic_label.toUpperCase())}} | TIER ${{escXml(d.disclosure_tier)}}</text>` +
      `<text x="36" y="64" font-size="24" font-weight="700" fill="#1b1917">${{escXml(d.name)}}</text>` +
      `<text x="604" y="64" text-anchor="end" font-size="22" font-weight="700" fill="${{accent}}">${{escXml(fmtG(d.g_mid))}} g CO2e</text>` +
      `<text x="604" y="82" text-anchor="end" font-size="12" fill="#5e5750">per 1k output tokens (${{d.spread_factor}}x 90% band)</text>` +
      `<text x="36" y="122" font-size="12" font-weight="600" fill="#5e5750">Operational carbon uncertainty (log scale)</text>` +
      `<line x1="${{wx0}}" y1="146" x2="${{wx0 + wspan}}" y2="146" stroke="#ded8cf" stroke-width="3" stroke-linecap="round"/>` +
      `<rect x="${{xLo.toFixed(1)}}" y="139" width="${{Math.max(4, xHi - xLo).toFixed(1)}}" height="14" rx="4" fill="${{fill}}" fill-opacity="0.8"/>` +
      `<line x1="${{xLo.toFixed(1)}}" y1="136" x2="${{xLo.toFixed(1)}}" y2="156" stroke="${{accent}}" stroke-width="2"/>` +
      `<line x1="${{xHi.toFixed(1)}}" y1="136" x2="${{xHi.toFixed(1)}}" y2="156" stroke="${{accent}}" stroke-width="2"/>` +
      `<circle cx="${{xMid.toFixed(1)}}" cy="146" r="5.5" fill="${{accent}}"/>` +
      ticks +
      `<text x="36" y="198" font-size="12" font-weight="600" fill="#5e5750">Utility Wh anatomy: Active ${{(st.active_silicon*100).toFixed(0)}}% | Host/VRM ${{(st.host_vrm*100).toFixed(0)}}% | Idle ${{(st.fleet_idle*100).toFixed(0)}}% | PUE ${{(st.facility_pue*100).toFixed(0)}}%</text>` +
      stackRects +
      rows +
      `<text x="36" y="402" font-size="11" fill="#6b655e">Gramly Energy Anatomy Gallery (fiacrerougieux.github.io/gramly/gallery.html) | Ref: 1k in, 1k out, offline annual grid</text>` +
      `</svg>`;
  }}

  function buildDiffPosterSvg(a, b) {{
    const w = 760, h = 440;
    const pALtB = probALessB(a, b);
    const lower = a.g_mid <= b.g_mid ? a : b;
    const higher = a.g_mid <= b.g_mid ? b : a;
    const pWin = a.g_mid <= b.g_mid ? pALtB : (1 - pALtB);
    const ratio = higher.g_mid / Math.max(lower.g_mid, 1e-9);
    const deltaG = higher.g_mid - lower.g_mid;
    const wx0 = 180, wspan = 540;

    function rowWhisker(m, y, col, fl) {{
      const xLo = whiskerX(m.g_low, wx0, wspan);
      const xMid = whiskerX(m.g_mid, wx0, wspan);
      const xHi = whiskerX(m.g_high, wx0, wspan);
      return `<text x="36" y="${{y + 4}}" font-size="13.5" font-weight="700" fill="#1b1917">${{escXml(m.name.slice(0, 20))}}</text>` +
        `<line x1="${{wx0}}" y1="${{y}}" x2="${{wx0 + wspan}}" y2="${{y}}" stroke="#ded8cf" stroke-width="3" stroke-linecap="round"/>` +
        `<rect x="${{xLo.toFixed(1)}}" y="${{y - 7}}" width="${{Math.max(4, xHi - xLo).toFixed(1)}}" height="14" rx="4" fill="${{fl}}" fill-opacity="0.8"/>` +
        `<circle cx="${{xMid.toFixed(1)}}" cy="${{y}}" r="5.5" fill="${{col}}"/>`;
    }}

    const ticks = [[0.01, '0.01g'], [0.1, '0.1g'], [1, '1g'], [10, '10g']].map(([v, lbl]) => {{
      const tx = whiskerX(v, wx0, wspan);
      return `<line x1="${{tx.toFixed(1)}}" y1="218" x2="${{tx.toFixed(1)}}" y2="224" stroke="#6b655e" stroke-width="1"/>` +
             `<text x="${{tx.toFixed(1)}}" y="238" text-anchor="middle" font-size="11" fill="#6b655e">${{lbl}}</text>`;
    }}).join('');

    const tableRows = [
      ['Epistemic / Disclosure', `${{a.epistemic_label}} (T-${{a.disclosure_tier}})`, `${{b.epistemic_label}} (T-${{b.disclosure_tier}})`],
      ['Size & sparsity', a.size_text, b.size_text],
      ['IT electricity (mid)', `${{fmtG(a.wh_mid)}} Wh (${{fmtG(a.wh_low)}}-${{fmtG(a.wh_high)}})`, `${{fmtG(b.wh_mid)}} Wh (${{fmtG(b.wh_low)}}-${{fmtG(b.wh_high)}})`],
      ['Operational carbon', `${{fmtG(a.g_mid)}} g (${{a.spread_factor}}x band)`, `${{fmtG(b.g_mid)}} g (${{b.spread_factor}}x band)`],
      ['List price (1k in/out)', fmtCost(a.cost_ref_usd), fmtCost(b.cost_ref_usd)],
    ].map(([k, va, vb], i) => {{
      const y = 278 + i * 26;
      return `<text x="36" y="${{y}}" font-size="12.5" fill="#5e5750">${{escXml(k)}}</text>` +
             `<text x="275" y="${{y}}" font-size="12.5" font-weight="600" fill="#08626b">${{escXml(va)}}</text>` +
             `<text x="520" y="${{y}}" font-size="12.5" font-weight="600" fill="#920f39">${{escXml(vb)}}</text>` +
             `<line x1="36" y1="${{y + 7}}" x2="724" y2="${{y + 7}}" stroke="#e4dfd7" stroke-dasharray="3 3"/>`;
    }}).join('');

    return `<svg xmlns="http://www.w3.org/2000/svg" width="${{w}}" height="${{h}}" viewBox="0 0 ${{w}} ${{h}}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">` +
      `<rect width="${{w}}" height="${{h}}" rx="12" fill="#fcfaf7" stroke="#d8d1c7" stroke-width="1.5"/>` +
      `<rect x="0" y="0" width="${{w}}" height="6" rx="3" fill="#08626b"/>` +
      `<text x="36" y="34" font-size="11.5" font-weight="700" fill="#5e5750" letter-spacing="0.8">GRAMLY FOOTPRINT DIFF | 1K IN, 1K OUT</text>` +
      `<text x="36" y="64" font-size="22" font-weight="700" fill="#1b1917">${{escXml(a.name)}} vs ${{escXml(b.name)}}</text>` +
      `<rect x="36" y="82" width="218" height="58" rx="6" fill="#ffffff" stroke="#d8d1c7"/>` +
      `<text x="48" y="100" font-size="11" fill="#5e5750">MID CARBON RATIO</text>` +
      `<text x="48" y="126" font-size="20" font-weight="700" fill="#1b1917">${{ratio.toFixed(2)}}x (${{escXml(fmtG(deltaG))}} g diff)</text>` +
      `<rect x="271" y="82" width="218" height="58" rx="6" fill="#ffffff" stroke="#d8d1c7"/>` +
      `<text x="283" y="100" font-size="11" fill="#5e5750">PROBABILISTIC WIN RATE</text>` +
      `<text x="283" y="126" font-size="20" font-weight="700" fill="${{pWin >= 0.9 ? '#08626b' : (pWin >= 0.75 ? '#8a5a10' : '#920f39')}}">${{(pWin * 100).toFixed(0)}}% lower</text>` +
      `<rect x="506" y="82" width="218" height="58" rx="6" fill="#ffffff" stroke="#d8d1c7"/>` +
      `<text x="518" y="100" font-size="11" fill="#5e5750">LOWER-CARBON MODEL</text>` +
      `<text x="518" y="126" font-size="17" font-weight="700" fill="#1b1917">${{escXml(lower.name.slice(0, 22))}}</text>` +
      rowWhisker(a, 174, '#08626b', '#9dd1d4') +
      rowWhisker(b, 206, '#920f39', '#e9b5c4') +
      ticks +
      tableRows +
      `<text x="36" y="422" font-size="11" fill="#6b655e">Gramly Energy Anatomy Gallery (fiacrerougieux.github.io/gramly/gallery.html) | Offline annual grid</text>` +
      `</svg>`;
  }}

  function normCdf(z) {{
    const t = 1 / (1 + 0.2316419 * Math.abs(z));
    const d = 0.3989422804 * Math.exp(-0.5 * z * z);
    const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return z >= 0 ? 1 - p : p;
  }}

  function probALessB(a, b) {{
    const muA = Math.log(Math.max(a.g_mid, 1e-6));
    const muB = Math.log(Math.max(b.g_mid, 1e-6));
    const sigA = Math.log(Math.max(a.g_high, 1e-6) / Math.max(a.g_low, 1e-6)) / (2 * 1.64485);
    const sigB = Math.log(Math.max(b.g_high, 1e-6) / Math.max(b.g_low, 1e-6)) / (2 * 1.64485);
    const denom = Math.hypot(sigA, sigB);
    return denom > 0 ? normCdf((muB - muA) / denom) : (a.g_mid < b.g_mid ? 1 : 0);
  }}

  function fmtG(v) {{
    if (v >= 10) return v.toFixed(1);
    if (v >= 1) return v.toFixed(2);
    if (v >= 0.05) return v.toFixed(3);
    return v.toFixed(4);
  }}

  function fmtCost(usd) {{
    if (usd === null || usd === undefined) return 'n/a';
    const per1k = usd * 1000;
    return per1k >= 1 ? `$${{per1k.toFixed(2)}} / 1k req` : `$${{per1k.toFixed(3)}} / 1k req`;
  }}

  function updateDiff(pushUrl) {{
    const a = byId.get(selA.value);
    const b = byId.get(selB.value);
    if (!a || !b) return;
    if (pushUrl) {{
      const u = new URL(location.href);
      u.searchParams.set('a', a.id);
      u.searchParams.set('b', b.id);
      history.replaceState(null, '', u);
    }}
    for (const btn of grid.querySelectorAll('.cmp-btn')) {{
      btn.classList.toggle('active-a', btn.dataset.slot === 'a' && btn.dataset.model === a.id);
      btn.classList.toggle('active-b', btn.dataset.slot === 'b' && btn.dataset.model === b.id);
    }}
    thA.textContent = `A: ${{a.name}}`;
    thB.textContent = `B: ${{b.name}}`;
    const pALtB = probALessB(a, b);
    const lower = a.g_mid <= b.g_mid ? a : b;
    const higher = a.g_mid <= b.g_mid ? b : a;
    const pWin = a.g_mid <= b.g_mid ? pALtB : (1 - pALtB);
    const ratio = higher.g_mid / Math.max(lower.g_mid, 1e-9);
    const deltaG = higher.g_mid - lower.g_mid;
    const vCls = pWin >= 0.9 ? 'verdict-hi' : (pWin >= 0.75 ? 'verdict-mid' : 'verdict-ov');
    const vTxt = pWin >= 0.9 ? 'High-confidence lower carbon' : (pWin >= 0.75 ? 'Likely lower carbon' : 'Bands overlap (inconclusive)');

    let abateMain = 'n/a';
    let abateSub = 'List price missing for one or both models';
    if (a.cost_ref_usd !== null && b.cost_ref_usd !== null && deltaG > 1e-6) {{
      const extraCost = lower.cost_ref_usd - higher.cost_ref_usd;
      if (extraCost <= 0) {{
        abateMain = 'Win-win';
        abateSub = `${{lower.name}} saves both carbon and $${{Math.abs(extraCost * 1000).toFixed(2)}} / 1k req`;
      }} else {{
        const usdPerTonne = (extraCost / (deltaG / 1e6));
        abateMain = `$${{Math.round(usdPerTonne).toLocaleString()}} / tCO2e`;
        abateSub = usdPerTonne > 190 ? 'Exceeds $190/tCO2e social cost of carbon' : 'Below $190/tCO2e social cost of carbon';
      }}
    }}

    diffKpis.innerHTML = `
      <div class="diff-kpi">Mid carbon ratio<b>${{ratio.toFixed(2)}}x</b><small>${{lower.name}} is lower by ${{fmtG(deltaG)}} g / 1k out</small></div>
      <div class="diff-kpi">Probabilistic win rate<b class="${{vCls}}">${{(pWin * 100).toFixed(0)}}%</b><small>P(${{lower.name}} &lt; ${{higher.name}}): ${{vTxt}}</small></div>
      <div class="diff-kpi">Implied abatement cost<b>${{abateMain}}</b><small>${{abateSub}}</small></div>
    `;

    const whRatio = (b.wh_mid / Math.max(a.wh_mid, 1e-9)).toFixed(2) + 'x';
    const gRatio = (b.g_mid / Math.max(a.g_mid, 1e-9)).toFixed(2) + 'x';
    const costRatio = (a.cost_ref_usd && b.cost_ref_usd) ? (b.cost_ref_usd / a.cost_ref_usd).toFixed(2) + 'x' : 'n/a';
    diffBody.innerHTML = `
      <tr><td>Epistemic tier</td><td>${{a.epistemic_label}}</td><td>${{b.epistemic_label}}</td><td>Tier ${{a.disclosure_tier}} vs ${{b.disclosure_tier}}</td></tr>
      <tr><td>Size &amp; sparsity</td><td>${{a.size_text}}</td><td>${{b.size_text}}</td><td>${{a.architecture}} vs ${{b.architecture}}</td></tr>
      <tr><td>IT electricity (mid)</td><td>${{fmtG(a.wh_mid)}} Wh (${{fmtG(a.wh_low)}}-${{fmtG(a.wh_high)}})</td><td>${{fmtG(b.wh_mid)}} Wh (${{fmtG(b.wh_low)}}-${{fmtG(b.wh_high)}})</td><td>B/A = ${{whRatio}}</td></tr>
      <tr><td>Operational carbon</td><td><b>${{fmtG(a.g_mid)}} g</b> (${{fmtG(a.g_low)}}-${{fmtG(a.g_high)}} g)</td><td><b>${{fmtG(b.g_mid)}} g</b> (${{fmtG(b.g_low)}}-${{fmtG(b.g_high)}} g)</td><td>B/A = ${{gRatio}}</td></tr>
      <tr><td>Uncertainty band</td><td>${{a.spread_factor}}x</td><td>${{b.spread_factor}}x</td><td>${{(b.spread_factor / Math.max(a.spread_factor, 1e-6)).toFixed(2)}}x width</td></tr>
      <tr><td>+10k cached context</td><td>+${{fmtG(a.ctx_10k_wh)}} Wh</td><td>+${{fmtG(b.ctx_10k_wh)}} Wh</td><td>+${{fmtG(Math.abs(b.ctx_10k_wh - a.ctx_10k_wh))}} Wh diff</td></tr>
      <tr><td>List price (1k in, 1k out)</td><td>${{fmtCost(a.cost_ref_usd)}}</td><td>${{fmtCost(b.cost_ref_usd)}}</td><td>B/A = ${{costRatio}}</td></tr>
      <tr><td>SWE-bench (PJM)</td><td>${{a.swe_bench}}</td><td>${{b.swe_bench}}</td><td>Task-level anchor</td></tr>
    `;
  }}

  const qs = new URLSearchParams(location.search);
  const defA = qs.get('a') && byId.has(qs.get('a')) ? qs.get('a') : (byId.has('deepseek/deepseek-v3.1') ? 'deepseek/deepseek-v3.1' : cards[0].dataset.id);
  const defB = qs.get('b') && byId.has(qs.get('b')) ? qs.get('b') : (byId.has('anthropic/claude-opus-5.5') ? 'anthropic/claude-opus-5.5' : cards[cards.length - 1].dataset.id);
  selA.value = defA;
  selB.value = defB;
  updateDiff(false);

  selA.addEventListener('change', () => updateDiff(true));
  selB.addEventListener('change', () => updateDiff(true));
  btnSwap.addEventListener('click', () => {{
    const tmp = selA.value;
    selA.value = selB.value;
    selB.value = tmp;
    updateDiff(true);
  }});
  btnShare.addEventListener('click', async () => {{
    updateDiff(true);
    try {{
      await navigator.clipboard.writeText(location.href);
      shareMsg.textContent = 'Copied shareable comparison link to clipboard.';
    }} catch {{
      shareMsg.textContent = 'URL updated in address bar: ' + location.href;
    }}
  }});
  btnDiffSvg.addEventListener('click', () => {{
    const a = byId.get(selA.value), b = byId.get(selB.value);
    if (!a || !b) return;
    downloadSvgText(buildDiffPosterSvg(a, b), `gramly-diff-${{slugify(a.id)}}-vs-${{slugify(b.id)}}.svg`);
  }});
  btnDiffPng.addEventListener('click', () => {{
    const a = byId.get(selA.value), b = byId.get(selB.value);
    if (!a || !b) return;
    downloadPngFromSvg(buildDiffPosterSvg(a, b), `gramly-diff-${{slugify(a.id)}}-vs-${{slugify(b.id)}}.png`, 760, 440);
  }});
  btnCopyBib.addEventListener('click', async () => {{
    try {{
      await navigator.clipboard.writeText(bibBox.textContent);
      bibMsg.textContent = 'Copied BibTeX to clipboard.';
    }} catch {{
      bibMsg.textContent = 'Select and copy the BibTeX block above.';
    }}
  }});

  function apply() {{
    const q = search.value.trim().toLowerCase();
    let visible = 0;
    for (const c of cards) {{
      const matchQ = !q || c.dataset.name.includes(q) || c.dataset.maker.includes(q) || c.dataset.id.toLowerCase().includes(q);
      const matchF =
        activeFilter === 'all' ||
        (activeFilter === 'open' && c.dataset.open === 'open') ||
        (activeFilter === 'closed' && c.dataset.open === 'closed') ||
        (activeFilter === 'metered' && c.dataset.epistemic === 'metered') ||
        (activeFilter === 'moe' && c.dataset.arch === 'moe') ||
        (activeFilter === 'dense' && c.dataset.arch === 'dense');
      const show = matchQ && matchF;
      c.hidden = !show;
      if (show) visible++;
    }}
    const mode = sortSel.value;
    const sorted = [...cards].sort((a, b) => {{
      if (mode === 'gmid-asc') return Number(a.dataset.gmid) - Number(b.dataset.gmid);
      if (mode === 'gmid-desc') return Number(b.dataset.gmid) - Number(a.dataset.gmid);
      if (mode === 'spread-asc') return Number(a.dataset.spread) - Number(b.dataset.spread);
      if (mode === 'total-desc') return Number(b.dataset.total) - Number(a.dataset.total);
      return a.dataset.name.localeCompare(b.dataset.name);
    }});
    for (const c of sorted) grid.appendChild(c);
    countEl.textContent = `Showing ${{visible}} of ${{cards.length}} models.`;
  }}

  search.addEventListener('input', apply);
  sortSel.addEventListener('change', apply);
  viewBtn.addEventListener('click', () => {{
    const compact = grid.classList.toggle('compact');
    viewBtn.setAttribute('aria-pressed', String(compact));
    viewBtn.textContent = compact ? 'Detailed view' : 'Compact view';
  }});
  for (const p of pills) {{
    p.addEventListener('click', () => {{
      activeFilter = p.dataset.filter;
      for (const o of pills) o.setAttribute('aria-pressed', String(o === p));
      apply();
    }});
  }}

  grid.addEventListener('click', e => {{
    const cmp = e.target.closest('.cmp-btn');
    if (cmp) {{
      if (cmp.dataset.slot === 'a') selA.value = cmp.dataset.model;
      else selB.value = cmp.dataset.model;
      updateDiff(true);
      document.getElementById('compare').scrollIntoView({{behavior: 'smooth', block: 'start'}});
      return;
    }}
    const btn = e.target.closest('.viz-btn');
    if (!btn) return;
    const card = btn.closest('.mcard');
    const d = JSON.parse(card.dataset.payload);
    mMaker.textContent = `${{d.maker}} | ${{d.epistemic_label}} | Disclosure Tier ${{d.disclosure_tier}} (${{d.disclosure_org}})`;
    mTitle.textContent = d.name;
    const st = d.stack;
    mBody.innerHTML = `
      <dl class="facts" style="margin-top:8px">
        <div><dt>Model ID</dt><dd><code>${{d.id}}</code></dd></div>
        <div><dt>Architecture &amp; size</dt><dd>${{d.architecture}}: ${{d.size_text}}</dd></div>
        <div><dt>IT electricity (1k in / 1k out)</dt><dd><b>${{d.wh_mid}} Wh</b> (range ${{d.wh_low}} to ${{d.wh_high}} Wh)</dd></div>
        <div><dt>Operational carbon</dt><dd><b>${{d.g_mid}} g CO2e</b> (range ${{d.g_low}} to ${{d.g_high}} g; ${{d.spread_factor}}x band)</dd></div>
        <div><dt>Embodied carbon</dt><dd>+${{d.embodied_g}} g CO2e</dd></div>
        <div><dt>+10k cached context delta</dt><dd>+${{d.ctx_10k_wh}} Wh</dd></div>
        <div><dt>Utility Wh split</dt><dd>Active silicon ${{(st.active_silicon*100).toFixed(1)}}% | Host &amp; VRM ${{(st.host_vrm*100).toFixed(1)}}% | Idle ${{(st.fleet_idle*100).toFixed(1)}}% | Facility PUE ${{(st.facility_pue*100).toFixed(1)}}%</dd></div>
        <div><dt>SWE-bench Verified (PJM)</dt><dd>${{d.swe_bench}}</dd></div>
      </dl>
      <div class="modal-basis"><b>Evidence &amp; sizing basis:</b> ${{d.basis}}</div>
      <div class="dl-row" style="margin-top:12px">
        <button type="button" class="btn pri" id="m-dl-svg">Download Card SVG</button>
        <button type="button" class="btn" id="m-dl-png">Download Card PNG</button>
      </div>
    `;
    document.getElementById('m-dl-svg').addEventListener('click', () => {{
      downloadSvgText(buildCardSvg(d), `gramly-card-${{slugify(d.id)}}.svg`);
    }});
    document.getElementById('m-dl-png').addEventListener('click', () => {{
      downloadPngFromSvg(buildCardSvg(d), `gramly-card-${{slugify(d.id)}}.png`, 640, 420);
    }});
    modal.showModal();
  }});
  mClose.addEventListener('click', () => modal.close());
  modal.addEventListener('click', e => {{ if (e.target === modal) modal.close(); }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Gramly Energy Anatomy Gallery.")
    parser.add_argument("--check", action="store_true", help="Verify generated outputs match fresh build.")
    args = parser.parse_args()

    data = build_gallery_data()
    json_text = json.dumps(data, indent=1) + "\n"
    csv_text = render_csv(data)
    html_text = render_html(data)

    assert "\u2014" not in html_text, "Found em-dash in generated docs/gallery.html"
    assert "\u2014" not in json_text, "Found em-dash in generated data/energy_gallery.json"

    if args.check:
        mismatches = []
        for path, expected in ((OUT_JSON, json_text), (OUT_CSV, csv_text), (OUT_HTML, html_text)):
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                mismatches.append(str(path.relative_to(ROOT)))
        if mismatches:
            print("Energy gallery drift detected in:", ", ".join(mismatches), file=sys.stderr)
            return 1
        print(f"Energy gallery OK ({data['_meta']['summary']['total_models']} models).")
        return 0

    OUT_JSON.write_text(json_text, encoding="utf-8")
    OUT_CSV.write_text(csv_text, encoding="utf-8")
    OUT_HTML.write_text(html_text, encoding="utf-8")
    s = data["_meta"]["summary"]
    print(
        f"Wrote {OUT_JSON.relative_to(ROOT)}, {OUT_CSV.relative_to(ROOT)}, {OUT_HTML.relative_to(ROOT)} "
        f"({s['total_models']} models: {s['open_weight_models']} open, {s['closed_weight_models']} closed, "
        f"{s['metered_models']} metered)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
