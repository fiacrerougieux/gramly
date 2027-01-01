"""grams-per-token usage report: what your AI coding cost in carbon and money, with ranges and sources.

    python3 report.py                       # find Claude Code and Codex logs, ask, then write the report
    python3 report.py --openrouter-csv activity.csv --no-claude --no-codex
    python3 report.py --yes --out ~/Desktop/ai-footprint --share

Everything runs on this computer. By default no network request is made: grid intensity comes from
data/annual_intensity.json and the cached cloud-region map (offline mode). Log lines pass through
memory whole, but message text is discarded and never reaches the report. Output: report.html (self-contained, strict Content-Security-Policy) and
report.json (the same numbers).

Method (see the report's "Method and assumptions" section):
    - Each call goes through token_carbon.footprint() unchanged.
    - Open-weight models use their published sizes. Closed models (Claude, GPT, Gemini) are run three
      times, at the low, mid and high (total_b, active_b) pairs of their tier in
      data/closed_model_sizes.json. The size spread (low and high runs against the mid) and the mid
      run's serving band are combined as independent factors on a log scale (combine_bands), so
      the range is narrower than the low run's low to the high run's high, which is kept as env_lo/env_hi.
    - Totals add low, mid and high separately (shared uncertainty; never root-sum-square), per call
      (energy is not linear in tokens, so sessions are never estimated from summed tokens).
    - Embodied carbon has no band and is shown as its own line, not added to the usage range.
    - Cost uses pinned list prices (data/list_prices.json); subscription use is "API-equivalent".
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import disclosure, provenance
    from . import token_carbon as tc
    from . import usage_import as ui, usage_sources
else:  # run from a checkout
    import disclosure
    import provenance
    import token_carbon as tc
    import usage_import as ui, usage_sources

__all__ = [
    "Lever",
    "method_key",
    "is_online_method",
    "online_suffix",
    "list_price",
    "is_published",
    "size_tier",
    "size_class",
    "subagent_row",
    "size_floor",
    "tier_pairs",
    "cost_split",
    "call_cost",
    "speed_table",
    "fill_speeds",
    "speed_key",
    "combine_bands",
    "estimate_call",
    "estimate_response",
    "estimate_all",
    "find_levers",
    "lever_savings",
    "advisor_levers",
    "build_report",
    "build_procurement_export",
    "render_procurement_csv",
    "render_coverage_csv",
    "render_html",
    "render_procurement_review",
    "fmt_g",
    "main",
]

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIZES_FILE = DATA / "closed_model_sizes.json"
PRICES_FILE = DATA / "list_prices.json"
SPEEDS_FILE = DATA / "model_speeds.json"
BOUNDARY_GAPS_FILE = DATA / "boundary_gaps.json"
TEMPLATE_FILE = DATA / "report_template.html"
REPORT_VERSION = "0.1.0"
# Bump when the per-call estimate payload or its rules change; cached estimates under another key are ignored.
ESTIMATE_RULES = "8"

SIZES = json.loads(SIZES_FILE.read_text(encoding="utf-8"))
PRICES = json.loads(PRICES_FILE.read_text(encoding="utf-8"))
SPEEDS = json.loads(SPEEDS_FILE.read_text(encoding="utf-8"))
BOUNDARY_GAPS = (
    json.loads(BOUNDARY_GAPS_FILE.read_text(encoding="utf-8")).get("gaps", [])
    if BOUNDARY_GAPS_FILE.exists()
    else []
)
MIN_TIMED_OUT = 200             # calls with fewer output tokens are too short to time generation

# Lever settings (stated in the report beside each saving).
CONTEXT_CAP = 100_000           # prompt tokens a compacted context is assumed to keep
CACHE_TTL_S = 300               # default prompt-cache lifetime (Anthropic 5-minute cache)
LONG_CACHE_TTL_S = 3600         # the 1-hour cache option
MIN_REBUILD_TOKENS = 10_000


def method_key() -> str:
    """Changes whenever anything that decides an estimate changes, so stale cached estimates are not reused."""
    parts = {"rules": ESTIMATE_RULES, "inputs": provenance.input_hashes(),
             "code": {f: provenance.file_sha256(HERE / f) for f in ("token_carbon.py", "grid.py")},
             "sizes": provenance.file_sha256(SIZES_FILE), "speeds": provenance.file_sha256(SPEEDS_FILE),
             # list prices pick the size tier of a model with no size row, so they decide estimates too
             "prices": provenance.file_sha256(PRICES_FILE)}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


ONLINE_MAX_AGE_DAYS = 7


def is_online_method(method: str) -> bool:
    """True for a method key made with live grid data: the suffix names its refresh period (-online-<n>)."""
    return re.search(r"-online-\d+$", method) is not None


def online_suffix(now: float | None = None) -> str:
    """Cache tag for estimates made from live grid data, which backends revise after the fact.

    Offline estimates depend only on hashed files (method_key); live ones are re-fetched once the
    tag rolls over, every ONLINE_MAX_AGE_DAYS days.
    """
    t = time.time() if now is None else now
    return f"-online-{int(t // (ONLINE_MAX_AGE_DAYS * 86400))}"


# --- model classes -------------------------------------------------------------
# These undated model IDs appear under dated IDs in the public price snapshot.
PRICE_ALIASES = {
    "deepseek/deepseek-r1": "deepseek/deepseek-r1-0528",
    "qwen/qwen3-235b-a22b": "qwen/qwen3-235b-a22b-2507",
}


def listed_model(model: str) -> str:
    """openai/gpt-5-2025-08-07 -> openai/gpt-5, unless the dated ID has its own price or published size."""
    maker, _, body = model.partition("/")
    if not body or "/" in body or model in PRICES["models"] or is_published(model):
        return model
    return ui.model_slug(body, maker)


def list_price(model: str, *, rows: dict | None = None) -> dict | None:
    rows = PRICES["models"] if rows is None else rows
    canonical = tc.resolve_model_id(model)
    return (rows.get(model) or rows.get(canonical) or rows.get(PRICE_ALIASES.get(canonical, canonical))
            or rows.get(listed_model(model)))


def cache_read_price(price: dict) -> float:
    """USD per million cached tokens. The price file specifies the full input rate if missing."""
    return float(price["cache_read"] if price.get("cache_read") is not None else price["input"])


def is_published(model: str) -> bool:
    return tc.resolve_model_id(model) in tc.MODELS


def size_tier(model: str, at: str | None = None) -> str:
    """Size row for a closed model: explicit entry, else a family pattern, else a class from list output price, else 'unknown'.

    A pattern with "before" (an ISO date) applies only to calls made before that date (at: the call's ISO time);
    with no call time it is skipped.
    """
    explicit = SIZES["models"].get(model) or SIZES["models"].get(listed_model(model))
    if explicit:
        return explicit
    model = listed_model(model)
    for fam in SIZES.get("families", []):
        if "before" in fam and not (at and at[:10] < fam["before"]):
            continue
        if re.match(fam["pattern"], model):
            return fam["tier"]
    p = list_price(model)
    if p and p.get("output") is not None:
        rule = SIZES["price_rule"]
        if p["output"] >= rule["flagship_at_or_above"]:
            return "flagship"
        if p["output"] >= rule["mid_at_or_above"]:
            return "mid"
        return "small"
    return "unknown"


def size_class(model: str, at: str | None = None) -> str:
    """flagship, mid, small or unknown: the class of the model's size row."""
    tier = size_tier(model, at)
    return SIZES["tiers"][tier].get("class", tier)


# Row a flagship model's subagent calls would move to: the same maker's mid-class row, else the generic mid class.
SUBAGENT_ROW = {"anthropic/": "claude-sonnet-5", "openai/": "gpt-6-sol", "google/": "gemini-3-flash"}


def subagent_row(model: str) -> str:
    return next((row for prefix, row in SUBAGENT_ROW.items() if model.startswith(prefix)), "mid")


def size_floor(model: str | None) -> float | None:
    """Published lower bound on a model's total parameters (billions), if any."""
    if not model:
        return None
    floors = SIZES.get("floors", {})
    return floors.get(model) or floors.get(tc.resolve_model_id(model))


def tier_pairs(tier: str, model: str | None = None) -> dict[str, tuple[float, float]]:
    """(total_b, active_b) at low, mid and high; totals below the model's published floor are raised to it."""
    t = SIZES["tiers"][tier]
    floor = size_floor(model) or 0
    return {k: (max(t[k][0], floor), t[k][1]) for k in ("low", "mid", "high")}


# Token types for the "what you paid for" split, same order for carbon and cost: fresh input, cache writes,
# cache reads, output (reasoning included). Carbon comes from footprint()'s mid split by token type; a cache
# write is processed like fresh input, so footprint()'s uncached share is divided between the two by tokens.
SPLIT_KEYS = ("input_uncached", "input_cached", "output", "reasoning")
SPLIT_TYPES = ("fresh", "cache_write", "cache_read", "output")


def cost_split(c: ui.Call) -> list[float] | None:
    """List-price USD by token type: fresh input, cache write, cache read, output (reasoning is billed as output)."""
    p = list_price(c.model)
    if not p:
        return None
    uncached = max(0, c.tokens_prompt - c.tokens_cached - c.tokens_cache_write)
    cr = cache_read_price(p)
    cw = p["cache_write"] if p.get("cache_write") is not None else p["input"]
    return [uncached * p["input"] / 1e6, c.tokens_cache_write * cw / 1e6, c.tokens_cached * cr / 1e6,
            c.tokens_out * p["output"] / 1e6]


def call_cost(c: ui.Call) -> tuple[float | None, str]:
    """(USD, basis): the logged cost when the source has one, else a list-price estimate."""
    if c.logged_cost_usd is not None:
        return c.logged_cost_usd, "billed"
    split = cost_split(c)
    if split is None:
        return None, "unpriced"
    return sum(split), "list"


# --- generation speed -----------------------------------------------------------
def speed_table(calls: list[ui.Call]) -> dict[str, dict]:
    """Seconds per output token for each model: the median of its timed calls in these logs, else a public figure."""
    per: dict[str, list[float]] = defaultdict(list)
    for c in calls:
        if c.generation_time_ms and c.tokens_out >= MIN_TIMED_OUT:
            per[c.model].append(c.generation_time_ms / 1000 / c.tokens_out)
    out: dict[str, dict] = {}
    for m in {c.model for c in calls}:
        if len(per[m]) >= 5:
            spt = statistics.median(per[m])
            out[m] = {"s_per_tok": spt, "tps": round(1 / spt), "source": "your timed calls", "n": len(per[m])}
        elif (pub := SPEEDS["models"].get(m) or SPEEDS["models"].get(tc.resolve_model_id(m))):
            out[m] = {"s_per_tok": 1 / pub["tps"], "tps": pub["tps"], "source": pub["source"], "n": 0}
    return out


def fill_speeds(calls: list[ui.Call], table: dict[str, dict]) -> tuple[list[ui.Call], dict[str, int]]:
    """Give untimed calls a duration from their model's speed; returns the calls and how each was timed."""
    out: list[ui.Call] = []
    how: defaultdict[str, int] = defaultdict(int)
    for c in calls:
        if c.generation_time_ms:
            how["timed"] += 1
            out.append(c)
        elif c.model in table and c.tokens_out > 0:
            how["model speed"] += 1
            out.append(replace(c, generation_time_ms=round(c.tokens_out * table[c.model]["s_per_tok"] * 1000, 1)))
        else:
            how["estimator default"] += 1
            out.append(c)
    return out, dict(how)


def speed_key(table: dict[str, dict]) -> str:
    """Part of the cache key: estimates change when a model's speed changes by more than about 5%."""
    snap = {m: round(math.log(v["s_per_tok"]) / math.log(1.05)) for m, v in sorted(table.items())}
    return hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()[:8]


# --- estimation ------------------------------------------------------------------
def _gen(c: ui.Call, v: dict) -> tuple[dict, dict]:
    prompt = v.get("prompt", c.tokens_prompt)
    cached = min(v.get("cached", c.tokens_cached), prompt)
    write = min(v.get("cache_write", c.tokens_cache_write), max(0, prompt - cached))
    gen = {"model": c.model, "provider_name": c.provider, "created_at": c.created_at,
           "native_tokens_prompt": prompt, "native_tokens_cached": cached,
           "native_tokens_completion": v.get("output", c.tokens_out), "native_tokens_reasoning": c.tokens_reasoning}
    if c.generation_time_ms and "prompt" not in v and "output" not in v:
        gen["generation_time"] = c.generation_time_ms
        if c.latency_ms:
            gen["latency"] = c.latency_ms
        gen["streamed"] = c.streamed
    if c.quantization:
        gen["quantization"] = c.quantization
    if c.workload:
        gen["workload"] = c.workload
    if c.endpoint_region:
        gen["endpoint_region"] = c.endpoint_region
    if c.data_region:
        gen["data_region"] = c.data_region
    return gen, {"prompt_tokens_details": {"cache_write_tokens": write}}


def _usage_frac(f: tc.Footprint) -> float:
    tot = f.usage_g_mid + f.embodied_g
    return f.usage_g_mid / tot if tot > 0 else 0.0


def combine_bands(size_lo: float, serve_lo: float, mid: float, serve_hi: float, size_hi: float) -> tuple[float, float]:
    """Low and high for one call when model size and serving conditions vary independently.

    Each band is a factor around the mid. Taking the low of one and the low of the other assumes both
    unknowns land at their extremes together; for independent unknowns the factors add in quadrature
    on a log scale, as their spreads would in a Monte Carlo of the product.
    """
    if mid <= 0:
        return serve_lo, serve_hi
    def width(x: float) -> float:
        return abs(math.log(x / mid)) if x > 0 else 0.0
    down = math.hypot(width(size_lo), width(serve_lo))
    up = math.hypot(width(size_hi), width(serve_hi))
    return mid * math.exp(-down), mid * math.exp(up)


def combine_size_runs(runs: dict[str, tc.Footprint]) -> tc.Footprint:
    """Combine conditional scenario estimates once across all footprint consumers."""
    low, m, high = runs["low"], runs["mid"], runs["high"]
    lo, hi = combine_bands(low.usage_g_mid, m.usage_g_low, m.usage_g_mid, m.usage_g_high, high.usage_g_mid)
    wh_lo, wh_hi = combine_bands(low.energy_wh, m.energy_wh_low, m.energy_wh, m.energy_wh_high, high.energy_wh)
    emb_lo, emb_hi = combine_bands(low.embodied_g, m.embodied_g_low, m.embodied_g, m.embodied_g_high, high.embodied_g)
    per_lo, per_hi = m.g_per_out_token_low, m.g_per_out_token_high
    if (low.g_per_out_token_mid is not None and high.g_per_out_token_mid is not None
            and m.g_per_out_token_mid is not None and per_lo is not None and per_hi is not None):
        per_lo, per_hi = combine_bands(low.g_per_out_token_mid, per_lo, m.g_per_out_token_mid,
                                       per_hi, high.g_per_out_token_mid)
    return replace(m, usage_g_low=lo, usage_g_high=hi, energy_wh_low=wh_lo, energy_wh_high=wh_hi,
                   embodied_g_low=emb_lo, embodied_g_high=emb_hi,
                   g_per_out_token_low=per_lo, g_per_out_token_high=per_hi)


def estimate_call(c: ui.Call, variant: dict | None = None, *, offline: bool = True) -> dict:
    """Low/mid/high usage gCO2e and Wh for one call (or a what-if variant of it)."""
    v = variant or {}
    gen, usage = _gen(c, v)
    try:
        if is_published(c.model) and "tier" not in v:
            f = tc.footprint(gen, usage=usage, hardware=c.hardware, endpoint_tag=c.endpoint_tag,
                             offline=offline)
            runs = {"low": f, "mid": f, "high": f}
            kind, tier, pairs = "published", None, None
        else:
            tier = v.get("tier") or size_tier(c.model, c.created_at)
            pairs = tier_pairs(tier, None if "tier" in v else c.model)   # a what-if row is another model: no floor
            runs = {k: tc.footprint(gen, total_b=p[0], active_b=p[1], size_scenario=True, usage=usage, hardware=c.hardware,
                                    endpoint_tag=c.endpoint_tag, offline=offline)
                    for k, p in pairs.items()}
            kind = "estimated"
    except (ValueError, RuntimeError, KeyError) as e:
        return {"err": f"{type(e).__name__}: {e}"[:200]}
    m = combine_size_runs(runs) if kind == "estimated" else runs["mid"]
    out = {"lo": m.usage_g_low, "mid": m.usage_g_mid, "hi": m.usage_g_high,
           "wh_lo": m.energy_wh_low, "wh_mid": m.energy_wh, "wh_hi": m.energy_wh_high,
           # the old envelope: smallest model at the best serving case, largest at the worst
           "env_lo": runs["low"].usage_g_low, "env_hi": runs["high"].usage_g_high,
           # midpoint CO2e and Wh if you pick the low or high size pair (equals mid for published models)
           "size_lo": runs["low"].usage_g_mid, "size_hi": runs["high"].usage_g_mid,
           "size_wh_lo": runs["low"].energy_wh, "size_wh_hi": runs["high"].energy_wh,
           "energy_method": m.provenance["energy_method"], "energy_source": m.provenance["energy_source"],
           "power_share": m.provenance.get("implied_gpu_power_share"),
           "emb": m.embodied_g, "emb_lo": m.embodied_g_low, "emb_hi": m.embodied_g_high, "kind": kind, "tier": tier,
           # footprint()'s split shares usage + embodied grams; keep only the usage part
           "split": [m.token_split_g.get(k, 0.0) * _usage_frac(m) for k in SPLIT_KEYS]}
    if kind == "estimated" and tier in SIZES["tiers"] and pairs is not None:
        trow = SIZES["tiers"][tier]
        out["size_evidence"] = trow.get("evidence") or ("price class" if tier in ("flagship", "mid", "small") else "unclassified")
        out["size_class"] = trow.get("class", tier)
        out["size_pairs"] = {k: list(p) for k, p in pairs.items()}
        out["size_basis"] = trow.get("basis", "")
        out["size_floor"] = size_floor(None if "tier" in v else c.model)
    if not v:
        out["grid_accounting"] = m.provenance["grid_accounting"]
        out["hardware_class"] = m.provenance["hardware_class"]
        out["zones"] = sorted({z["zone"]: z for z in m.zones if z.get("carbonIntensity") is not None})
        out["grid"] = {z["zone"]: [round(z["carbonIntensity"], 1), z.get("source")] for z in m.zones
                       if z.get("carbonIntensity") is not None}
        out["loc"] = m.location_confidence
        out["pue"] = [round(x, 3) for x in m.pue_band]
        out["dq"] = m.data_quality
        out["hw"] = m.provenance.get("hardware_class")
        out["grid_weighting"] = m.provenance.get("grid_weighting", "equal")
        out["located"] = bool(c.agent == "openrouter" and c.provider)
    return out


def estimate_response(response, *, provider: str | None = None, model: str | None = None,
                      created_at: str | int | float | None = None, offline: bool = True) -> dict:
    """Estimate gCO2e, Wh and list-price cost directly from an OpenAI, Anthropic, Gemini or OpenRouter response.

    Uses published sizes for open-weight models and the closed_model_sizes.json tier band for closed models
    (Claude, GPT, Gemini), matching report.py and the Gramly dashboard.
    """
    gen, extra_usage = tc.normalize_response(response, provider=provider, model=model, created_at=created_at)
    p_det = extra_usage.get("prompt_tokens_details") if isinstance(extra_usage, dict) else {}
    call = ui.Call(
        call_id="sdk-response",
        agent="sdk",
        model_raw=str(model or gen["model"]),
        model=str(gen["model"]),
        provider=gen.get("provider_name"), endpoint_region=gen.get("endpoint_region"),
        data_region=gen.get("data_region"), endpoint_tag=gen.get("endpoint_tag"),
        created_at=gen.get("created_at"),
        tokens_prompt=int(gen.get("native_tokens_prompt") or 0),
        tokens_cached=int(gen.get("native_tokens_cached") or 0),
        tokens_cache_write=int((p_det or {}).get("cache_write_tokens") or 0),
        tokens_out=int(gen.get("native_tokens_completion") or 0),
        tokens_reasoning=int(gen.get("native_tokens_reasoning") or 0),
    )
    est = estimate_call(call, offline=offline)
    cost, basis = call_cost(call)
    est["model"] = call.model
    est["provider"] = call.provider
    est["cost_usd"] = cost
    est["cost_basis"] = basis
    return est


def estimate_all(store: ui.UsageStore, calls: list[ui.Call], variants: dict[str, dict] | None = None,
                 *, method: str, offline: bool = True, progress=None) -> dict[str, dict]:
    """Estimate every call (variants: call_id -> variant dict), reusing cached results."""
    by_sig: dict[str, list[ui.Call]] = defaultdict(list)
    for c in calls:
        v = (variants or {}).get(c.call_id, {}) if variants is not None else {}
        by_sig[json.dumps(v, sort_keys=True)].append(c)
    out: dict[str, dict] = {}
    done = 0
    for sig, group in by_sig.items():
        v = json.loads(sig)
        hashes = {c.call_id: ui.call_hash(c) for c in group}
        have = store.get_estimates(method, sig, hashes)
        new: dict[str, tuple[str, dict]] = {}
        for c in group:
            if c.call_id in have:
                out[c.call_id] = have[c.call_id]
                continue
            out[c.call_id] = estimate_call(c, v, offline=offline)
            new[c.call_id] = (hashes[c.call_id], out[c.call_id])
            done += 1
            if progress and done % 2000 == 0:
                progress(done)
            if len(new) >= 5000:
                store.put_estimates(method, sig, new)
                new = {}
        if new:
            store.put_estimates(method, sig, new)
    return out


# --- levers ---------------------------------------------------------------------
@dataclass
class Lever:
    key: str
    title: str
    recommendation: str
    caveat: str
    variants: dict[str, dict]


def find_levers(calls: list[ui.Call], *, output_multiplier: float = 1.0) -> list[Lever]:
    """Apply an output-length scenario to model switches and compacted prompts."""
    if not math.isfinite(output_multiplier) or output_multiplier <= 0:
        raise ValueError("Output multiplier must be finite and positive")
    levers: list[Lever] = []
    sub = {c.call_id: {"tier": subagent_row(c.model)} for c in calls
           if c.subagent and not is_published(c.model) and size_class(c.model, c.created_at) == "flagship"}
    if sub:
        levers.append(Lever(
            "subagent_mid_tier", "Run subagents on a mid-tier model",
            f"{len(sub):,} subagent calls ran on a flagship-tier model. Search, file reading and summarising "
            "subagents rarely need it; set the subagent model to a mid-tier one (for example Sonnet instead of Opus).",
            "Assumes the same task completion rate and unchanged prompt length.", sub))
    big = {}
    for c in calls:
        if c.tokens_prompt > CONTEXT_CAP:
            r = CONTEXT_CAP / c.tokens_prompt
            big[c.call_id] = {"prompt": CONTEXT_CAP, "cached": int(c.tokens_cached * r),
                              "cache_write": int(c.tokens_cache_write * r)}
    if big:
        levers.append(Lever(
            "compact_context", f"Compact contexts above {CONTEXT_CAP // 1000}k tokens",
            f"{len(big):,} calls sent more than {CONTEXT_CAP:,} prompt tokens. Every turn re-reads the whole "
            "context; compacting or starting a fresh session at a natural break keeps it shorter.",
            f"Saving assumes compaction keeps {CONTEXT_CAP:,} tokens with the same cached share; "
            "summary generation is excluded.", big))
    warm = {}
    by_sess: dict[tuple[str, str], list[tuple[str, ui.Call]]] = defaultdict(list)
    for c in calls:
        if c.created_at and c.session_hash:
            by_sess[(c.agent, c.session_hash)].append((c.created_at, c))
    for seq in by_sess.values():
        seq.sort(key=lambda item: item[0])
        for (prev_at, _), (at, c) in zip(seq, seq[1:]):
            gap = (datetime.fromisoformat(at) - datetime.fromisoformat(prev_at)).total_seconds()
            if (CACHE_TTL_S < gap <= LONG_CACHE_TTL_S and c.tokens_cache_write >= MIN_REBUILD_TOKENS
                    and c.tokens_cache_write >= 0.5 * c.tokens_prompt):
                warm[c.call_id] = {"cached": min(c.tokens_prompt, c.tokens_cached + c.tokens_cache_write),
                                   "cache_write": 0}
    if warm:
        levers.append(Lever(
            "warm_cache", "Keep the prompt cache through short breaks",
            f"{len(warm):,} calls rebuilt a cache that expired during a 5 to 60 minute pause. The 1-hour cache "
            "option, or compacting before a break, avoids re-processing the whole context.",
            "Saving assumes the rebuilt tokens would have been cache reads; the 1-hour cache costs more to write.",
            warm))
    for lever in levers:
        if lever.key == "warm_cache":
            continue
        lever.caveat += f" Assumes {output_multiplier:g}x output tokens, including reasoning."
        if output_multiplier != 1:
            for c in calls:
                if c.call_id in lever.variants:
                    lever.variants[c.call_id]["output"] = round(c.tokens_out * output_multiplier)
    return levers


def lever_savings(lever: Lever, base: dict[str, dict], alt: dict[str, dict], total_mid: float,
                  *, retry_rate: float = 0.0, cache_overhead: float = 0.0) -> dict:
    """A retry repeats one alternative call. Retention overhead scales warm-call emissions."""
    cache = lever.key == "warm_cache"
    extra = cache_overhead if cache else retry_rate
    if not math.isfinite(extra) or extra < 0 or (not cache and extra > 1):
        raise ValueError("Invalid counterfactual overhead")
    assumption = (f"Retention adds {extra:.1%} of warm-call emissions." if cache else
                  f"One extra attempt on {extra:.1%} of changed calls.")
    lo = mid = hi = alt_mid = 0.0
    n = 0
    for cid in lever.variants:
        b, a = base.get(cid), alt.get(cid)
        if not b or not a or "err" in b or "err" in a:
            continue
        n += 1
        alt_mid += a["mid"]
        lo += b["lo"] - a["lo"] * (1 + extra)
        mid += b["mid"] - a["mid"] * (1 + extra)
        hi += b["hi"] - a["hi"] * (1 + extra)
    if alt_mid and mid + alt_mid * extra > 0:
        assumption += f" Savings disappear at {(mid / alt_mid + extra):.1%} extra emissions over the alternative."
    lo, hi = min(lo, mid, hi), max(lo, mid, hi)
    return {"key": lever.key, "title": lever.title, "recommendation": lever.recommendation,
            "caveat": f"{lever.caveat} {assumption}", "calls": n, "saved_g": [lo, mid, hi],
            "saved_pct": round(100 * mid / total_mid, 1) if total_mid else 0.0, "source": "report"}


def advisor_levers(calls: list[ui.Call]) -> tuple[list[dict], list[str]]:
    """Reduction Advisor levers for open-weight OpenRouter calls (the advisor skips closed models)."""
    if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
        from . import advisor
    else:  # run from a checkout
        import advisor
    # The same record the standalone advisor reads: a value the source did not give stays missing.
    recs = [{"model": c.model, "provider_name": c.provider, "native_tokens_prompt": c.tokens_prompt,
             "native_tokens_cached": c.tokens_cached if c.cache_observed else None,
             "native_tokens_completion": c.tokens_out,
             "native_tokens_reasoning": c.tokens_reasoning, "created_at": c.created_at,
             "generation_time": c.generation_time_ms, "latency": c.latency_ms, "streamed": c.streamed,
             "session_id": c.session_hash or None, "quantization": c.quantization,
             "endpoint_tag": c.endpoint_tag, "data_region": c.data_region, "endpoint_region": c.endpoint_region,
             "workload": c.workload}
            for c in calls if c.agent == "openrouter" and is_published(c.model)]
    if not recs:
        return [], []
    rep = advisor.analyze_logs(recs, task="coding")
    out = []
    for lv in rep.levers:
        if lv.kind != "physical" or lv.saved_g_mid <= 0:
            continue
        out.append({"key": f"advisor:{lv.lever}", "title": lv.title, "recommendation": lv.recommendation,
                    "caveat": lv.summary, "calls": lv.affected_calls,
                    "saved_g": [lv.saved_g_low, lv.saved_g_mid, lv.saved_g_high],
                    "saved_pct": None, "source": "advisor (open-weight OpenRouter calls only)"})
    return out, rep.notes


# --- aggregation ----------------------------------------------------------------
def _local_day(iso: str | None) -> date | None:
    if not iso:
        return None
    return datetime.fromisoformat(iso).astimezone().date()


def _week(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _blank() -> dict:
    return {"calls": 0, "lo": 0.0, "mid": 0.0, "hi": 0.0, "env_lo": 0.0, "env_hi": 0.0, "emb": 0.0, "emb_lo": 0.0, "emb_hi": 0.0,
            "wh_lo": 0.0, "wh_mid": 0.0, "wh_hi": 0.0,
            "usd": 0.0, "usd_calls": 0, "prompt": 0, "cached": 0, "write": 0, "out": 0, "reasoning": 0,
            "g_split": [0.0] * len(SPLIT_TYPES), "usd_split": [0.0] * len(SPLIT_TYPES)}


def _add(acc: dict, c: ui.Call, e: dict, usd: float | None, usd_split: list[float] | None = None) -> None:
    acc["calls"] += 1
    for k in ("lo", "mid", "hi", "emb", "emb_lo", "emb_hi", "wh_lo", "wh_mid", "wh_hi"):
        acc[k] += e[k]
    acc["env_lo"] += e.get("env_lo", e["lo"])
    acc["env_hi"] += e.get("env_hi", e["hi"])
    sp = e.get("split")
    if sp:
        uncached = max(0, c.tokens_prompt - c.tokens_cached - c.tokens_cache_write)
        w = c.tokens_cache_write / (uncached + c.tokens_cache_write) if c.tokens_cache_write else 0.0
        for i, v in enumerate((sp[0] * (1 - w), sp[0] * w, sp[1], sp[2] + sp[3])):
            acc["g_split"][i] += v
    if usd is not None:
        acc["usd"] += usd
        acc["usd_calls"] += 1
    for i, v in enumerate(usd_split or ()):
        acc["usd_split"][i] += v
    acc["prompt"] += c.tokens_prompt
    acc["cached"] += c.tokens_cached
    acc["write"] += c.tokens_cache_write
    acc["out"] += c.tokens_out
    acc["reasoning"] += c.tokens_reasoning


def _g(g: float) -> str:
    """Grams as a short human figure: 42 kg, 1.2 t."""
    for div, unit in ((1e6, "t"), (1e3, "kg"), (1, "g")):
        if g >= div:
            v = g / div
            return f"{v:.2g} {unit}" if v < 10 else f"{v:,.0f} {unit}"
    return f"{g:.2g} g"


def _round(obj):
    if isinstance(obj, float):
        return float(f"{obj:.6g}")
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def build_report(calls: list[ui.Call], est: dict[str, dict], levers: list[dict], *, sources: list[dict],
                 skipped: dict, names: dict[str, str] | None, share: bool, notes: list[str],
                 method: str, speeds: dict[str, dict] | None = None, timing: dict[str, int] | None = None) -> dict:
    total = _blank()
    by_day: dict[date, dict] = defaultdict(_blank)
    by_week: dict[date, dict] = defaultdict(_blank)
    by_model: dict[str, dict] = defaultdict(_blank)
    by_project: dict[str, dict] = defaultdict(_blank)
    by_agent: dict[str, dict] = defaultdict(_blank)
    sessions: dict[tuple[str, str], dict] = defaultdict(_blank)
    sess_meta: dict[tuple[str, str], dict] = {}
    model_meta: dict[str, dict] = {}
    errors: dict[str, int] = defaultdict(int)
    cost_basis: dict[str, int] = defaultdict(int)
    notes = list(notes)
    accounting: set[str] = set()
    by_size = {"published": _blank(), "estimated": _blank()}
    over_power: dict[str, float] = {}
    first = last = None
    for c in calls:
        e = est.get(c.call_id)
        if not e or "err" in e:
            errors[(e or {}).get("err", "not estimated").split(":")[0]] += 1
            continue
        usd, basis = call_cost(c)
        cost_basis[basis] += 1
        us = cost_split(c) if basis == "list" else None
        d = _local_day(c.created_at)
        accounting.update(e.get("grid_accounting", []))
        _add(total, c, e, usd, us)
        if d:
            first = min(first or d, d)
            last = max(last or d, d)
            _add(by_day[d], c, e, usd, us)
            _add(by_week[_week(d)], c, e, usd, us)
        _add(by_model[c.model], c, e, usd, us)
        _add(by_project[c.project_hash], c, e, usd, us)
        _add(by_agent[c.agent], c, e, usd, us)
        if c.session_hash:   # a call with no session ID counts in every total but is not one session
            sk = (c.agent, c.session_hash)
            _add(sessions[sk], c, e, usd, us)
            sm = sess_meta.setdefault(sk, {"start": c.created_at, "project": c.project_hash,
                                           "models": defaultdict(int)})
            if c.created_at and (not sm["start"] or c.created_at < sm["start"]):
                sm["start"] = c.created_at
            sm["models"][c.model] += 1
        _add(by_size[e["kind"]], c, e, usd, us)
        if (e.get("power_share") or 0) > 1:
            over_power[c.model] = max(over_power.get(c.model, 0.0), e["power_share"])
        mm = model_meta.setdefault(c.model, {"kind": e["kind"], "tiers": defaultdict(int), "providers": defaultdict(int),
                                             "by_provider": defaultdict(_blank),
                                             "zones": {}, "loc": set(), "dq": defaultdict(list),
                                             "located": 0, "pue": set(), "hw": set(), "methods": defaultdict(int)})
        if e.get("tier"):
            mm["tiers"][e["tier"]] += 1
        mm["providers"][c.provider or "unknown"] += 1
        provider = mm["by_provider"][c.provider or "unknown"]
        _add(provider, c, e, usd)
        provider["missing_cache"] = provider.get("missing_cache", 0) + int(not c.cache_observed)
        mm["zones"].update(e.get("grid") or {})
        mm["loc"].add(e.get("loc") or "")
        mm["pue"].add(tuple(e.get("pue") or ()))
        mm["methods"][e.get("energy_method", "Unknown")] += 1
        mm["hw"].add(e.get("hw") or "")
        mm["located"] += 1 if e.get("located") else 0
        for k, val in (e.get("dq") or {}).items():
            mm["dq"][k].append(val)

    # Labels: hashed by default, folder names only when asked, letters in a shared export.
    order = sorted(by_project, key=lambda k: -by_project[k]["mid"])
    if share:
        plabel = {k: f"Project {_letters(i)}" for i, k in enumerate(order)}
    elif names:
        plabel = {k: names.get(k, f"project {k[:6]}") for k in order}
    else:
        plabel = {k: f"project {k[:6]}" for k in order}

    def when(iso: str | None) -> str:
        d = _local_day(iso)
        if not d:
            return "undated"
        return f"week of {_week(d).isoformat()}" if share else d.isoformat()

    models_out = []
    for m, acc in sorted(by_model.items(), key=lambda kv: -kv[1]["mid"]):
        mm = model_meta[m]
        tiers = sorted(mm["tiers"], key=lambda t: -mm["tiers"][t])   # a dated name rule can give one model two rows
        row = {"model": m, **acc, "kind": mm["kind"], "tier": tiers[0] if tiers else None,
               "other_tiers": {t: mm["tiers"][t] for t in tiers[1:]},
               "providers": dict(mm["providers"]),
               "provider_totals": {p: {k: v[k] for k in ("calls", "usd", "lo", "mid", "hi", "emb", "emb_lo", "emb_hi",
                                                         "prompt", "cached", "write", "out", "missing_cache")}
                                   for p, v in mm["by_provider"].items()},
               "zones": {z: v for z, v in sorted(mm["zones"].items())},
               "location": sorted(x for x in mm["loc"] if x),
               "pue": [list(p) for p in sorted(mm["pue"]) if p],
               "energy_methods": dict(mm["methods"]),
               "hardware": sorted(x for x in mm["hw"] if x),
               "located_calls": mm["located"],
               "data_quality": {k: round(statistics.median(v)) for k, v in mm["dq"].items()},
               "price": list_price(m),
               "speed": {k: v for k, v in (speeds or {}).get(m, {}).items() if k != "s_per_tok"} or None}
        if mm["kind"] == "estimated":
            row["sizes"] = {k: list(v) for k, v in tier_pairs(row["tier"], m).items()}
            row["size_floor_b"] = size_floor(m)
        models_out.append(row)

    sess_out = []
    for sk, acc in sorted(sessions.items(), key=lambda kv: -kv[1]["mid"])[:10]:
        sm = sess_meta[sk]
        top_model = max(sm["models"].items(), key=lambda kv: kv[1])[0]
        sess_out.append({"agent": ui.AGENT_LABEL[sk[0]], "when": when(sm["start"]),
                         "project": plabel.get(sm["project"], "?"), "model": top_model, **acc})

    if share:
        series = {"week": [{"start": k.isoformat(), **v} for k, v in sorted(by_week.items())]}
    else:
        series = {"day": [{"start": k.isoformat(), **v} for k, v in sorted(by_day.items())],
                  "week": [{"start": k.isoformat(), **v} for k, v in sorted(by_week.items())]}

    used_tiers = sorted({t for r in models_out for t in ([r["tier"]] if r["tier"] else []) + list(r["other_tiers"])})
    if {"production", "consumption"}.issubset(accounting):
        notes.append("This report mixes production and consumption grid accounting.")
    if over_power:
        notes.append("Check these models: " + ", ".join(f"{m} ({share:.0%})" for m, share in sorted(over_power.items()))
                     + ". Their modelled energy and speed imply more than 100% of the GPUs' power limit, which a server "
                       "cannot sustain, so their energy is probably too high.")
    rep = {
        "grid_accounting": sorted(accounting),
        "title": "Your AI usage footprint",
        "generated": datetime.now(timezone.utc).date().isoformat() if share else ui.now_iso(),
        "version": {"report": REPORT_VERSION, "estimator": provenance.record().get("estimator_version"), "method_key": method,
                    "sizes": SIZES["_meta"]["version"], "prices_as_of": PRICES["_meta"]["as_of"],
                    "annual_grid_fetched": tc._ANNUAL_DB["_meta"]["fetched"]},
        "share": share,
        "split_types": list(SPLIT_TYPES),
        "timing": timing or {},
        "serving_regime": "single_node",
        "serving_regime_label": "single-node B=16-256 (default B=64)",
        "load_scenarios": tc.load_scenarios(total["mid"], total["wh_mid"]),
        "load_scenario_note": tc.LOAD_SCENARIO_NOTE,
        "basis": [
            "Location-based: each provider region's grid average "
            + ("for the hour of the call where a live backend answers, else for the year"
               if is_online_method(method) else "for the year")
            + f" (annual averages from data/annual_intensity.json, fetched {tc._ANNUAL_DB['_meta']['fetched']})"
            + "; renewable-energy claims are not subtracted.",
            "Serving regime: assumes single-node shared API concurrency (B=16-256, default B=64). "
            f"Uncalibrated against whole-server AC wall power: {tc.WALL_CHECK}.",
            "Attributional: a call's share of server energy is set by its own tokens; servers' idle and spare "
            "capacity is spread over calls through a fixed overhead band.",
            "Range: model size and serving conditions (load, hardware, data-centre overhead, grid) are treated "
            "as independent unknowns, so their spreads combine rather than both landing at their extremes; "
            f"with every extreme at once the range would be {_g(total['env_lo'])} to {_g(total['env_hi'])}.",
            "Embodied hardware and model training are not in the range.",
            f"Method key {method}.",
        ],
        "range": {"first": (str(_week(first)) if share else str(first)) if first else None,
                  "last": (str(_week(last)) if share else str(last)) if last else None},
        "sources": sources,
        "skipped": skipped,
        "total": total,
        "estimated_share": round(by_size["estimated"]["mid"] / total["mid"], 3) if total["mid"] else 0.0,
        # Closed models rest on guessed sizes, so keep them apart from the published ones.
        "by_size_basis": {k: {f: v[f] for f in ("calls", "lo", "mid", "hi", "emb_lo", "emb", "emb_hi", "wh_mid")} for k, v in by_size.items()},
        "cost_basis": dict(cost_basis),
        "errors": dict(errors),
        "coverage": list(tc.RANGE_COVERAGE),
        "coverage_outside": tc.OUTSIDE_RANGE_COVERAGE,
        "by_agent": [{"agent": ui.AGENT_LABEL[a], **v} for a, v in sorted(by_agent.items(), key=lambda kv: -kv[1]["mid"])],
        "models": models_out,
        "projects": [{"project": plabel[k], **by_project[k]} for k in order],
        "sessions": sess_out,
        "series": series,
        "advice": levers[:3],
        "advice_other": levers[3:],
        "levers_settings": {"context_cap": CONTEXT_CAP, "cache_ttl_s": CACHE_TTL_S,
                            "long_cache_ttl_s": LONG_CACHE_TTL_S},
        "size_table": {"meta": {k: SIZES["_meta"][k] for k in ("status", "caveat", "how_a_model_gets_a_tier",
                                                                "open_weight_anchors", "other_reference_points")},
                       "price_rule": SIZES["price_rule"],
                       "families": SIZES.get("families", []),
                       "floors_source": SIZES["_meta"].get("floors_source"),
                       "tiers": {t: SIZES["tiers"][t] for t in used_tiers}},
        "excluded": ["model training (amortised training is a separate line in grams-per-token, not added here)",
                     "cooling water", "network transfer", "your own computer and screen",
                     "provider renewable-energy claims (location-based grid figures only)",
                     "local models (Ollama, LM Studio): planned as a separate 'your own electricity' line"],
        "boundary_gaps": BOUNDARY_GAPS,
        "notes": notes,
        "disclaimer": ("Experimental estimates only. Every figure is a range-based model estimate, not metered "
                       "data or audited carbon accounting. Closed models publish no parameter counts or serving "
                       "hardware, so their figures rest on assumed sizes. Do not cite these figures as official "
                       "footprints or use them for formal greenhouse-gas reporting."),
    }
    return _round(rep)


def _letters(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _provider_disclosure_lookup() -> dict[str, dict[str, object]]:
    disc_path = DATA / "disclosure.json"
    if not disc_path.exists():
        return {}
    return disclosure.provider_scores(json.loads(disc_path.read_text(encoding="utf-8")))


_ACTIVITY_FIELDS = {"prompt_tokens": "prompt", "cached_tokens": "cached", "cache_write_tokens": "write",
                    "output_tokens": "out", "calls_missing_cache": "missing_cache"}


def build_procurement_export(rep: dict, *, org: str | None = None) -> dict:
    """Build a Scope 3 Category 1 / ISO 14064-1 procurement rollup from a built report dict.

    Figures remain explicitly labelled as modelled scenarios (not metered or assured GHG
    inventories) so sustainability and procurement teams can use them for supplier screening,
    RFP comparisons, and internal reduction prioritisation with full provenance.
    """
    t = rep["total"]
    disc_map = _provider_disclosure_lookup()
    prov_agg: dict[str, dict] = {}
    models_out = []

    for m in rep.get("models", []):
        m_calls = int(m.get("calls") or 0)
        models_out.append({
            "model": m["model"],
            "size_basis": m.get("kind"),
            "closed_tier": m.get("tier"),
            "calls": m_calls,
            "prompt_tokens": int(m["prompt"]),
            "cached_tokens": int(m.get("cached") or 0),
            "output_tokens": int(m.get("out") or 0),
            "estimated_spend_usd": round(float(m.get("usd") or 0.0), 4),
            "usage_co2e_kg_low": round(float(m.get("lo") or 0.0) / 1000.0, 6),
            "usage_co2e_kg_mid": round(float(m.get("mid") or 0.0) / 1000.0, 6),
            "usage_co2e_kg_high": round(float(m.get("hi") or 0.0) / 1000.0, 6),
            "embodied_co2e_kg_low": round(float(m["emb_lo"]) / 1000.0, 6),
            "embodied_co2e_kg": round(float(m.get("emb") or 0.0) / 1000.0, 6),
            "embodied_co2e_kg_high": round(float(m["emb_hi"]) / 1000.0, 6),
            "data_quality": m.get("data_quality") or {},
            "providers": dict(m["providers"]),
        })
        # Each provider keeps the sum of its own calls: grids, prices and request sizes all differ.
        for pname, pt in m["provider_totals"].items():
            p_entry = tc.PROVIDER_ZONES.get(pname, {})
            raw_proc = p_entry.get("procurement")
            proc_info: dict = raw_proc if isinstance(raw_proc, dict) else {}
            d_info = disc_map.get(pname.lower(), {})
            acc = prov_agg.setdefault(pname, {
                "provider": pname,
                "disclosure_company": d_info.get("company"),
                "disclosure_tier": d_info.get("tier") or "ungraded",
                "location_confidence": str(p_entry.get("confidence", "unknown")),
                "pue_published": p_entry.get("pue"),
                "procurement_matching": proc_info.get("matching"),
                "calls": 0,
                "estimated_spend_usd": 0.0,
                "usage_co2e_kg_low": 0.0,
                "usage_co2e_kg_mid": 0.0,
                "usage_co2e_kg_high": 0.0,
                "embodied_co2e_kg_low": 0.0,
                "embodied_co2e_kg": 0.0,
                "embodied_co2e_kg_high": 0.0,
                "models": set(),
            })
            acc["calls"] += pt["calls"]
            # Older reports had no provider-level token split. A missing input makes
            # the whole provider count unknown, even if another model has the field.
            for name, key in _ACTIVITY_FIELDS.items():
                previous = acc.get(name, 0)
                acc[name] = None if previous is None or pt.get(key) is None else previous + pt[key]
            acc["estimated_spend_usd"] += pt["usd"]
            acc["usage_co2e_kg_low"] += pt["lo"] / 1000.0
            acc["usage_co2e_kg_mid"] += pt["mid"] / 1000.0
            acc["usage_co2e_kg_high"] += pt["hi"] / 1000.0
            acc["embodied_co2e_kg_low"] += pt["emb_lo"] / 1000.0
            acc["embodied_co2e_kg"] += pt["emb"] / 1000.0
            acc["embodied_co2e_kg_high"] += pt["emb_hi"] / 1000.0
            acc["models"].add(m["model"])

    by_provider = []
    for acc in sorted(prov_agg.values(), key=lambda x: -x["usage_co2e_kg_mid"]):
        u_mid = round(acc["usage_co2e_kg_mid"], 6)
        emb = round(acc["embodied_co2e_kg"], 6)
        by_provider.append({
            "provider": acc["provider"],
            "disclosure_company": acc["disclosure_company"],
            "disclosure_tier": acc["disclosure_tier"],
            "location_confidence": acc["location_confidence"],
            "pue_published": acc["pue_published"],
            "procurement_matching": acc["procurement_matching"],
            "calls": acc["calls"],
            **{name: acc[name] for name in _ACTIVITY_FIELDS},
            "estimated_spend_usd": round(acc["estimated_spend_usd"], 4),
            "usage_co2e_kg_low": round(acc["usage_co2e_kg_low"], 6),
            "usage_co2e_kg_mid": u_mid,
            "usage_co2e_kg_high": round(acc["usage_co2e_kg_high"], 6),
            "embodied_co2e_kg_low": round(acc["embodied_co2e_kg_low"], 6),
            "embodied_co2e_kg": emb,
            "embodied_co2e_kg_high": round(acc["embodied_co2e_kg_high"], 6),
            "total_co2e_kg_low": round(acc["usage_co2e_kg_low"] + acc["embodied_co2e_kg_low"], 6),
            "total_co2e_kg_mid": round(u_mid + emb, 6),
            "total_co2e_kg_high": round(acc["usage_co2e_kg_high"] + acc["embodied_co2e_kg_high"], 6),
            "models": sorted(acc["models"]),
        })

    prompt_toks = int(t["prompt"])
    cached_toks = int(t.get("cached") or 0)
    write_toks = int(t["write"])
    cache_pct = round(100.0 * cached_toks / prompt_toks, 1) if prompt_toks > 0 else 0.0
    emb_kg = round(float(t.get("emb") or 0.0) / 1000.0, 6)
    emb_lo_kg = round(float(t["emb_lo"]) / 1000.0, 6)
    emb_hi_kg = round(float(t["emb_hi"]) / 1000.0, 6)
    u_lo_kg = round(float(t.get("lo") or 0.0) / 1000.0, 6)
    u_mid_kg = round(float(t.get("mid") or 0.0) / 1000.0, 6)
    u_hi_kg = round(float(t.get("hi") or 0.0) / 1000.0, 6)

    levers = []
    for lv in rep.get("advice", []) + rep.get("advice_other", []):
        sg = lv.get("saved_g") or [0.0, 0.0, 0.0]
        levers.append({
            "title": lv.get("title") or lv.get("name") or "",
            "saved_co2e_kg_low": round(float(sg[0]) / 1000.0, 6),
            "saved_co2e_kg_mid": round(float(sg[1]) / 1000.0, 6),
            "saved_co2e_kg_high": round(float(sg[2]) / 1000.0, 6),
            "saved_pct": lv.get("saved_pct"),
        })

    return {
        "schema_version": "1.4.0",
        "usage_coverage": {
            "sources": rep.get("sources", []),
            "estimated_calls": t["calls"],
            **rep.get("usage_coverage", {}),
            "estimation_failures": sum(rep.get("errors", {}).values()),
            "invoice_coverage": "unknown",
        },
        "is_modelled": True,
        "certification_status": (
            "Modelled scenario only; NOT a formal GHG Protocol / ISO 14064-1 assured inventory. "
            "Use for supplier disclosure engagement, RFP comparison, and internal reduction screening."
        ),
        "organization": org or "unspecified",
        "reporting_period": {
            "first": rep.get("range", {}).get("first"),
            "last": rep.get("range", {}).get("last"),
            "generated": rep.get("generated"),
        },
        "standards_mapping": {
            "ghg_protocol": "Scope 3 Category 1 (Purchased Goods and Services) screening estimate, location-based grid electricity",
            "iso_14064_1": "Category 4 Indirect emissions from products used by organization (unassured modelled scenario)",
            "gsf_sci_iso_21031": "Operational energy x location-based grid intensity + amortised cradle-to-gate embodied hardware",
            "exclusions": rep.get("excluded", []),
        },
        "totals": {
            "calls": int(t.get("calls") or 0),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "uncached_tokens": max(0, prompt_toks - cached_toks - write_toks),
            "cache_write_tokens": write_toks,
            "output_tokens": int(t.get("out") or 0),
            "cache_hit_rate_pct": cache_pct,
            "estimated_spend_usd": round(float(t.get("usd") or 0.0), 4),
            "usage_co2e_kg_low": u_lo_kg,
            "usage_co2e_kg_mid": u_mid_kg,
            "usage_co2e_kg_high": u_hi_kg,
            "embodied_co2e_kg_low": emb_lo_kg,
            "embodied_co2e_kg": emb_kg,
            "embodied_co2e_kg_high": emb_hi_kg,
            "total_co2e_kg_low": round(u_lo_kg + emb_lo_kg, 6),
            "total_co2e_kg_mid": round(u_mid_kg + emb_kg, 6),
            "total_co2e_kg_high": round(u_hi_kg + emb_hi_kg, 6),
            "closed_model_estimated_share": rep.get("estimated_share", 0.0),
            "by_size_basis": {k: {"calls": v["calls"], "usage_co2e_kg_low": round(v["lo"] / 1000.0, 6),
                                  "usage_co2e_kg_mid": round(v["mid"] / 1000.0, 6),
                                  "usage_co2e_kg_high": round(v["hi"] / 1000.0, 6)}
                              for k, v in rep["by_size_basis"].items()},
        },
        "load_scenarios": rep.get("load_scenarios", []),
        "by_provider": by_provider,
        "by_model": models_out,
        "reduction_levers": levers[:5],
        "provenance": {
            "version": rep.get("version"),
            "basis": rep.get("basis"),
            "sources": rep.get("sources"),
        },
    }


def _worksheet_csv(cols: list[str], rows: list[dict]) -> str:
    """Keep the header and values aligned. Treat imported text as data in spreadsheets."""
    def cell(v):
        if isinstance(v, str):
            v = v.replace("\r", "\n")
            if v.lstrip().startswith(("=", "+", "-", "@")) or v.startswith(("\t", "\n")):
                return "'" + v
        return v

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(cols)
    for row in rows:
        writer.writerow(cell(row.get(col)) for col in cols)
    return buf.getvalue()


def render_procurement_csv(proc: dict) -> str:
    """Render the provider-level procurement rollup as CSV for RFPs and spreadsheets."""
    cols = [
        "organization",
        "period_first",
        "period_last",
        "provider",
        "disclosure_tier",
        "location_confidence",
        "calls",
        "estimated_spend_usd",
        "usage_co2e_kg_low",
        "usage_co2e_kg_mid",
        "usage_co2e_kg_high",
        "embodied_co2e_kg_low",
        "embodied_co2e_kg",
        "embodied_co2e_kg_high",
        "total_co2e_kg_low",
        "total_co2e_kg_mid",
        "total_co2e_kg_high",
        "pue_published",
        "procurement_matching",
        "models",
        *_ACTIVITY_FIELDS,
        "invoice_coverage",
        "is_modelled",
    ]
    period = proc.get("reporting_period") or {}
    return _worksheet_csv(cols, [
        {**row, "organization": proc.get("organization", "unspecified"),
         "period_first": period.get("first"), "period_last": period.get("last"),
         "models": ";".join(row["models"]), "invoice_coverage": "unknown", "is_modelled": True}
        for row in proc.get("by_provider", [])
    ])


def render_coverage_csv(proc: dict) -> str:
    """Keep parse counts at source level, even when there are no estimated calls."""
    coverage = proc["usage_coverage"]
    cols = ["scope", "agent", "files", "first", "last", "calls", "complete", "missing_cache",
            "excluded_tokens", "aggregate_tokens", "duplicate_records", "skipped_records",
            "cross_file_duplicates", "estimated_calls", "estimation_failures", "undated_calls",
            "date_precision", "invoice_coverage"]
    return _worksheet_csv(cols, [
        {**coverage, "scope": "report"},
        *({**src, "scope": "source"} for src in coverage["sources"]),
    ])


# --- rendering ------------------------------------------------------------------
def _json_for_html(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (s.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _standalone_html(rep: dict, template: Path, element_id: str) -> str:
    tpl = template.read_text(encoding="utf-8")
    head, rest = tpl.split("<script>", 1)
    script, tail = rest.split("</script>", 1)
    sha = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    csp = (f"default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'sha256-{sha}'; "
           "base-uri 'none'; form-action 'none'")
    head = head.replace("__CSP__", csp)
    data = f'<script type="application/json" id="{element_id}">{_json_for_html(rep)}</script>\n'
    return head + data + "<script>" + script + "</script>" + tail


def render_html(rep: dict) -> str:
    return _standalone_html(rep, TEMPLATE_FILE, "report-data")


def render_procurement_review(proc: dict) -> str:
    """Bundle the private, editable worksheet without any network dependency."""
    return _standalone_html(proc, DATA / "review_template.html", "procurement-data")


# --- command ---------------------------------------------------------------------
def _ask(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="grams-report", description=__doc__.split("\n\n")[0])
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    usage_sources.arguments(ap)
    ap.add_argument("--claude-dir", action="append", default=[], help="Claude Code projects folder (repeatable)")
    ap.add_argument("--codex-dir", action="append", default=[], help="Codex sessions folder (repeatable)")
    ap.add_argument("--openrouter-csv", action="append", default=[],
                    help="OpenRouter Activity CSV or generation JSON/JSONL export (repeatable)")
    ap.add_argument("--no-claude", action="store_true", help="skip Claude Code logs")
    ap.add_argument("--no-codex", action="store_true", help="skip Codex logs")
    ap.add_argument("--gemini-dir", action="append", default=[], help="Gemini CLI tmp folder (repeatable)")
    ap.add_argument("--antigravity-dir", action="append", default=[],
                    help="Antigravity CLI brain folder (repeatable)")
    ap.add_argument("--pi-dir", action="append", default=[], help="pi sessions folder (repeatable)")
    ap.add_argument("--opencode-dir", action="append", default=[], help="OpenCode data folder (repeatable)")
    ap.add_argument("--no-gemini", action="store_true", help="skip Gemini CLI logs")
    ap.add_argument("--no-antigravity", action="store_true", help="skip Antigravity CLI logs")
    ap.add_argument("--no-pi", action="store_true", help="skip pi logs")
    ap.add_argument("--no-opencode", action="store_true", help="skip OpenCode logs")
    ap.add_argument("--claude-provider", default="Anthropic",
                    help="who served your Claude Code calls, as named in data/provider_zones.json "
                         "(for example 'Amazon Bedrock' or 'Google'); default Anthropic")
    ap.add_argument("--since", help="first day to include (YYYY-MM-DD, local time)")
    ap.add_argument("--until", help="last day to include (YYYY-MM-DD, local time)")
    ap.add_argument("--out", default="grams-per-token-report", help="output folder (default ./grams-per-token-report)")
    ap.add_argument("--project-names", action="store_true",
                    help="show project folder names (default: short hashes); never with --share")
    ap.add_argument("--share", action="store_true",
                    help="shareable export: projects as letters, dates to week level, no session ids")
    ap.add_argument("--output-multiplier", type=float, default=1.0,
                    help="Output length factor for subagent switches and compaction (default 1)")
    ap.add_argument("--retry-rate", type=float, default=0.0,
                    help="Fraction of switched or compacted calls repeated once (0 to 1)")
    ap.add_argument("--cache-overhead", type=float, default=0.0,
                    help="Extra retention emissions as a fraction of warm-call emissions (default 0)")
    ap.add_argument("--online", action="store_true",
                    help="allow live and historical grid lookups (network; keys from env or keychain)")
    ap.add_argument("--cache", help="SQLite cache path (default ~/.cache/grams-per-token/usage_report.sqlite)")
    ap.add_argument("--no-cache", action="store_true", help="keep nothing between runs")
    ap.add_argument("--json", action="store_true", help="print report JSON to stdout (status lines move to stderr)")
    ap.add_argument("--procurement", action="store_true",
                    help="also write the supplier summary, provider and coverage CSVs and offline review worksheet")
    ap.add_argument("--org", help="optional team or organisation name for --procurement export")
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress non-error progress and summary output")
    ap.add_argument("--yes", "-y", action="store_true", help="import without asking")
    a = ap.parse_args(argv)
    if not (0 < a.output_multiplier < math.inf and 0 <= a.retry_rate <= 1 and 0 <= a.cache_overhead < math.inf):
        ap.error("Use a positive finite output multiplier, retry rate in [0,1] and nonnegative finite cache overhead")
    if a.share and a.project_names:
        ap.error("--share hides project names; drop --project-names")
    for flag, raw_d in (("--since", a.since), ("--until", a.until)):
        if raw_d:
            try:
                date.fromisoformat(raw_d)
            except ValueError:
                ap.error(f"{flag} expects YYYY-MM-DD, got {raw_d!r}")

    # Explicit exports and adapter roots must not silently mix in unrelated local usage.
    if a.cursor_csv or a.otel_file or any(getattr(a, key + "_dir", None) for key in usage_sources.SOURCES):
        a.no_discovery = True
    found: dict[str, list[Path]] = {}
    summaries = []
    if not a.no_claude and (a.claude_dir or not a.no_discovery):
        dirs = [Path(d).expanduser() for d in a.claude_dir] or ui.claude_dirs()
        found["claude-code"] = ui.session_files(dirs)
        summaries.append(ui.summarise("claude-code", dirs, found["claude-code"]))
    if not a.no_codex and (a.codex_dir or not a.no_discovery):
        dirs = [Path(d).expanduser() for d in a.codex_dir] or ui.codex_dirs()
        found["codex"] = ui.session_files(dirs)
        summaries.append(ui.summarise("codex", dirs, found["codex"]))
    for agent, flag, given, default in (("pi", a.no_pi, a.pi_dir, ui.pi_dirs),
                                        ("opencode", a.no_opencode, a.opencode_dir, ui.opencode_dirs),
                                        ("gemini-cli", a.no_gemini, a.gemini_dir, ui.gemini_dirs),
                                        ("antigravity", a.no_antigravity, a.antigravity_dir, ui.antigravity_dirs)):
        if flag or (a.no_discovery and not given):
            continue
        dirs = [Path(d).expanduser() for d in given] or default()
        files = ui.session_files(dirs, agent)
        if files or given:
            found[agent] = files
            summaries.append(ui.summarise(agent, dirs, files))
    if a.openrouter_csv:
        found["openrouter"] = [Path(p).expanduser() for p in a.openrouter_csv]
        summaries.append(ui.summarise("openrouter", [p.parent for p in found["openrouter"]], found["openrouter"]))
    extra = list(usage_sources.discover(a))
    summaries.extend(extra)
    if not any(s.files for s in summaries):
        print("No usage logs found. Point at them with --claude-dir, --codex-dir or --openrouter-csv.",
              file=sys.stderr)
        return 1

    status_stream = sys.stderr if a.json else sys.stdout
    if not a.quiet:
        print("Found:", file=status_stream)
        for s in summaries:
            print("  " + s.describe(), file=status_stream)
        print("Log lines are read whole in memory; only model names, token counts, timestamps and hashed project "
              "and session ids are kept, and message text is discarded. Nothing leaves this computer"
              + (" except grid lookups (--online)." if a.online else "."), file=status_stream)
    if not a.yes:
        if not sys.stdin.isatty():
            print("Run again with --yes to import without a prompt.", file=sys.stderr)
            return 2
        if not _ask("Import these and write the report? [y/N] "):
            if not a.quiet:
                print("Nothing imported.", file=status_stream)
            return 0

    show_tty_prog = (not a.quiet) and sys.stderr.isatty()
    store = ui.UsageStore(None if a.no_cache else (a.cache or ui.default_cache_path()))
    t0 = time.time()
    read_prog = (lambda n: print(f"\r  read {n} files", end="", file=sys.stderr)) if show_tty_prog else None
    res = ui.import_files(store, found, claude_provider=a.claude_provider, want_names=a.project_names,
                          progress=read_prog)
    if not a.quiet:
        prefix = "\r" if show_tty_prog else ""
        print(f"{prefix}Read {res.files_read} new or changed file(s); {res.files_cached} unchanged from the cache.",
              file=sys.stderr)
    records = usage_sources.read({s.agent: s.files for s in extra}, res.stats, res.calls)
    calls = res.calls + [item["call"] for item in records if "call" in item]
    excluded = [item for item in records if "excluded" in item]
    if a.since or a.until:
        excluded = [item for item in excluded if (day := _local_day(item["at"]))
                    and (not a.since or day >= date.fromisoformat(a.since))
                    and (not a.until or day <= date.fromisoformat(a.until))]
    if a.since:
        calls = [c for c in calls if (d := _local_day(c.created_at)) and d >= date.fromisoformat(a.since)]
    if a.until:
        calls = [c for c in calls if (d := _local_day(c.created_at)) and d <= date.fromisoformat(a.until)]
    if not calls and not excluded:
        store.close()
        print("No model calls in the selected logs and dates.", file=sys.stderr)
        return 1

    speeds = speed_table(calls)
    calls, timing = fill_speeds(calls, speeds)
    method = method_key() + "-" + speed_key(speeds) + (online_suffix() if a.online else "")
    prog = (lambda n: print(f"\r  estimated {n:,} calls", end="", file=sys.stderr)) if show_tty_prog else None
    base = estimate_all(store, calls, method=method, offline=not a.online, progress=prog)
    total_mid = sum(e["mid"] for e in base.values() if "err" not in e)
    advice = []
    for lv in find_levers(calls, output_multiplier=a.output_multiplier):
        sub = [c for c in calls if c.call_id in lv.variants]
        alt = estimate_all(store, sub, lv.variants, method=method, offline=not a.online, progress=prog)
        advice.append(lever_savings(lv, base, alt, total_mid, retry_rate=a.retry_rate, cache_overhead=a.cache_overhead))
    notes = [f"{item['title']} would save no emissions under these assumptions. {item['caveat']}"
             for item in advice if item["calls"] and item["saved_g"][1] <= 0]
    adv, adv_notes = advisor_levers(calls)
    advice += adv
    notes += adv_notes
    advice = [x for x in advice if x["saved_g"][1] > 0]
    advice.sort(key=lambda x: -x["saved_g"][1])
    if not a.quiet:
        prefix = "\r" if show_tty_prog else ""
        pad = "            " if show_tty_prog else ""
        print(f"{prefix}Estimated {len(calls):,} calls in {time.time() - t0:.0f} s.{pad}", file=sys.stderr)

    sources = []
    for summary in summaries:
        agent = summary.agent
        rows = [c for c in calls if c.agent == agent]
        stats = res.stats[agent]
        omitted = [x for x in excluded if x["agent"] == agent]
        dates = [d for c in rows if (d := _local_day(c.created_at))]
        dates.extend(d for x in omitted if (d := _local_day(x["at"])))
        if a.share:
            dates = [_week(d) for d in dates]
        sources.append(dict(agent=ui.AGENT_LABEL[agent], files=len(summary.files),
            calls=len(rows), sessions=len({c.session_hash for c in rows if c.session_hash}),
            first=str(min(dates)) if dates else None, last=str(max(dates)) if dates else None,
            complete=sum(c.cache_observed for c in rows), missing_cache=sum(not c.cache_observed for c in rows),
            grades={"A": sum(c.cache_observed for c in rows), "B": sum(not c.cache_observed for c in rows),
                    "C": sum(x["grade"] == "C" for x in omitted), "D": sum(x["grade"] == "D" for x in omitted)},
            excluded_tokens=sum(x["excluded"] for x in omitted),
            aggregate_tokens=sum(x["excluded"] for x in omitted if x["grade"] == "C"),
            duplicate_records=stats.duplicates, skipped_records=stats.skipped))
    if sum(bool(s["calls"]) for s in sources) > 1 and (a.otel_file or a.openrouter_csv or a.cursor_csv):
        notes.append("Exports can overlap native logs. Only matching identities are reconciled. Use --no-discovery to isolate exports.")
    skipped = {ui.AGENT_LABEL[k]: {"lines": v.skipped, "reasons": v.skipped_reasons, "duplicate_lines": v.duplicates,
                                   "totals_checked": v.totals_checked, "totals_off": v.totals_off}
               for k, v in res.stats.items()}
    if res.cross_file_duplicates:
        notes.append(f"{res.cross_file_duplicates} calls appeared in more than one log file and were counted once.")
    if not a.online:
        notes.append("Offline: grid intensity is each zone's annual average (data/annual_intensity.json), "
                     "not the hour of the call; cloud regions resolve from the cached region map only.")
    if "antigravity" in found:
        notes.append("Antigravity CLI logs no thinking-token count. Shown thinking appears to be counted in its "
                     "output tokens; whether hidden thinking is counted cannot be checked from the logs.")
    if "codex" in found:
        notes.append("Codex replies are timed from what triggered them to their usage record, so client-side "
                     "delays count as generation time; older Codex files are untimed.")
    if "claude-code" in found and a.claude_provider == "Anthropic":
        notes.append("Claude Code calls are assumed to be served by Anthropic's own API "
                     "(use --claude-provider for Bedrock or Vertex).")
    rep = build_report(calls, base, advice, sources=sources, skipped=skipped,
                       names=res.project_names if a.project_names else None, share=a.share, notes=notes,
                       method=method, speeds=speeds, timing=timing)
    rep["levers_settings"].update(output_multiplier=a.output_multiplier, retry_rate=a.retry_rate,
                                   cache_overhead=a.cache_overhead)
    rep["usage_coverage"] = {"sources": sources, "estimated_calls": rep["total"]["calls"],
                             "excluded_tokens": sum(x["excluded"] for x in excluded),
                             "cross_file_duplicates": res.cross_file_duplicates,
                             "undated_calls": sum(not c.created_at for c in calls),
                             "date_precision": "week" if a.share else "day"}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.html").write_text(render_html(rep), encoding="utf-8")
    proc = None
    if a.procurement:
        proc = build_procurement_export(rep, org=a.org)
        (out / "procurement_summary.json").write_text(
            json.dumps(proc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "procurement_providers.csv").write_text(render_procurement_csv(proc), encoding="utf-8")
        (out / "procurement_coverage.csv").write_text(render_coverage_csv(proc), encoding="utf-8")
        (out / "procurement_review.html").write_text(render_procurement_review(proc), encoding="utf-8")
    store.close()
    if a.json:
        payload = {**rep, "procurement": proc} if proc is not None else rep
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif not calls and not a.quiet:
        print(f"Only excluded usage recorded. No carbon estimate. Report in {out}")
    elif not a.quiet:
        t = rep["total"]
        print("\nElectricity CO2e, location-based. It depends on how busy the servers were, which providers do not publish. At our middle grid and cooling figures:")
        for case in rep["load_scenarios"]:
            print(f"  {case['label']:<26} {fmt_g(case['usage_g_low'])} to {fmt_g(case['usage_g_high'])}")
        print(f"Default scenario: {fmt_g(t['lo'])} to {fmt_g(t['hi'])} (middle {fmt_g(t['mid'])}). "
              f"Embodied hardware adds {fmt_g(t['emb_lo'])} to {fmt_g(t['emb_hi'])}.")
        sizes = rep["by_size_basis"]
        if sizes["estimated"]["calls"]:
            print(f"Published model sizes: {fmt_g(sizes['published']['mid'])}. "
                  f"Guessed sizes (closed models): {fmt_g(sizes['estimated']['mid'])}.")
        print(f"Report: {out / 'report.html'}")
        if proc is not None:
            print(f"Procurement export in {out}: procurement_summary.json, procurement_providers.csv, "
                  "procurement_coverage.csv, procurement_review.html")
    return 0


def fmt_g(g: float) -> str:
    if abs(g) >= 1e6:
        unit, v = "t", g / 1e6
    elif abs(g) >= 1e3:
        unit, v = "kg", g / 1e3
    else:
        unit, v = "g", float(g)
    return f"{v:.2g} {unit}" if v < 10 else f"{v:,.0f} {unit}"


if __name__ == "__main__":
    raise SystemExit(main())
