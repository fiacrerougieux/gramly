"""router: carbon-aware endpoint selection for OpenRouter models.

Fetches the live endpoints for an OpenRouter model (requires network access to
openrouter.ai; no API key required for the public catalogue), maps each
endpoint's provider + regional tag to grid zones and hardware fleet, estimates
full per-request attributed operational CO2e (IT energy x PUE x grid intensity)
via token_carbon.py, and ranks them alongside price, grid-only, and speed
baselines.

Accounting & abstention note: rankings use location-based average grid intensity
(including upstream emissions for lifecycle factors, with no established abatement). When the
top-ranked endpoint's paired uncertainty band overlaps alternatives (score P < 0.85),
the router flags an abstention tie-set rather than claiming a confident winner. It also abstains
when placement or moderate server load could reverse the pick, load evidence is missing, or an endpoint has
no energy estimate, because comparing grids alone does not show which one emits less.

P here is a model-based decision score: it scales the larger log distance from the midpoint
by 1.645, a nominal 90% normal reference, retaining both sides of asymmetric scenarios. The bands are not calibrated probabilities
(validation coverage and bias vary by hardware and model class), so P >= 0.85 means "clear of
the overlap under the model's assumptions", not an 85% chance of picking the cleaner provider.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import grid
    from . import provenance
    from . import token_carbon as tc
else:  # run from a checkout
    import grid
    import provenance
    import token_carbon as tc

__all__ = [
    "EndpointScore",
    "ModelRouteScore",
    "fetch_endpoints",
    "score_endpoint",
    "endpoint_capacity_violations",
    "rank_endpoints",
    "paired_prob_lower",
    "confidence_tie_set",
    "compare_policies",
    "rank_model",
    "format_table",
    "fetch_openrouter_benchmarks",
    "cascade_estimate",
    "rank_models_by_quality",
    "format_quality_table",
    "log_decision",
    "execution_from_openrouter",
    "attach_execution",
    "dispatch_decision",
    "settle_decisions",
    "format_settlement",
    "main",
]

CONFIDENCE_RANK = {
    "official": 4,
    "declared": 3,
    "reported": 2,
    "inferred": 1,
    "unknown": 0,
}

HOST_DATA_REGION = {
    "eu.openrouter.ai": "europe",
    "us.openrouter.ai": "us",
}

DEFAULT_PROMPT_TOKENS = 1500
DEFAULT_OUTPUT_TOKENS = 500
VALID_RANK_BY = {"auto", "carbon", "grid", "price", "throughput", "latency"}

# Unshared provider serving-load uncertainty bands (read as 90% ranges per endpoint) retained even when
# two independent providers run the exact same model, GPU class, and quantization.
# Grounded in 2026 concurrency sweeps (arXiv:2608.06188: 32x B=1->saturated; ML.ENERGY v3: 3-5x).
UNSHARED_LOAD_BAND_DEFAULT = (0.65, 1.00, 1.60)       # unobserved throughput (~2.46x per-provider span)
UNSHARED_LOAD_BAND_MATCHED_TPS = (0.75, 1.00, 1.35)   # both report comparable tok/s (ratio <= 1.5x)
UNSHARED_LOAD_BAND_DIVERGENT_TPS = (0.60, 1.00, 1.80) # diverging tok/s (ratio > 2.0x) signals different load


@dataclass
class EndpointScore:
    provider_name: str
    tag: str
    quantization: str | None
    zones: list[dict] = field(default_factory=list)
    intensity_low: float = 0.0
    intensity_mid: float = 0.0
    intensity_high: float = 0.0
    confidence: str = "unknown"
    confidence_base: str = "unknown"
    pinned: bool = False
    live_zones: int = 0
    total_zones: int = 0
    missing_zones: int = 0       # unresolved locations (widen range and block recommendation)
    prompt_price: float | None = None
    completion_price: float | None = None
    pue: float = tc.DEFAULT_PUE
    pue_low: float = tc.DEFAULT_PUE_BAND[0]
    pue_high: float = tc.DEFAULT_PUE_BAND[2]
    pue_source: str = "default_band"
    live_share: float = 0.0
    btm_power: bool = False
    btm_blended: bool = False
    # Full task footprint fields (populated when model parameters are known)
    model: str | None = None
    hardware_class: str | None = None
    hardware_source: str | None = None
    energy_tier: int | None = None
    energy_source: str | None = None
    energy_method: str | None = None
    it_wh_low: float | None = None
    it_wh_mid: float | None = None
    it_wh_high: float | None = None
    energy_wh_low: float | None = None
    energy_wh_mid: float | None = None
    energy_wh_high: float | None = None
    carbon_g_low: float | None = None
    carbon_g_mid: float | None = None
    carbon_g_high: float | None = None
    embodied_g: float | None = None
    # OpenRouter cost & performance baseline fields
    cache_read_price: float | None = None
    task_cost_usd: float | None = None
    latency_p50_ms: float | None = None
    throughput_p50_tps: float | None = None
    uptime_30m: float | None = None
    # Phase 4/5: session cache stickiness, workload concurrency, time sensitivity & feasibility gates
    serving_regime: str = "single_node"
    batch: int = tc.BATCH
    # What scoring was asked for, so a ledger can replay it: the requested batch (None for the regime
    # default), the speculative decoding mode and any user-supplied model size.
    batch_requested: int | None = None
    speculative: str | None = None
    total_b: float | None = None
    active_b: float | None = None
    cache_warm: bool = True
    cache_switch_penalty_g: float | None = None
    cache_switch_penalty_usd: float | None = None
    cache_breakeven_grid_ratio: float | None = None
    token_energy_time_j: float | None = None
    feasible: bool = True
    feasibility_violations: list[str] = field(default_factory=list)

    # Billing variants such as :free must survive canonicalisation for energy lookup.
    requested_model: str | None = None
    grid_accounting: list[str] = field(default_factory=list)
    includes_embodied: bool = False
    power_limit_exceeded: bool = False

    def provider_preference(self, allow_fallbacks: bool = False) -> dict:
        """OpenRouter `provider` request dict pinning this endpoint."""
        return {"only": [self.tag], "allow_fallbacks": allow_fallbacks}


def fetch_endpoints(model: str, host: str = "https://openrouter.ai", timeout: int = 30) -> list[dict]:
    """Fetch public endpoint list for a model from OpenRouter."""
    host = host.rstrip("/")
    # Keep the requested variant (e.g. ':free'): its endpoints and prices differ from the base model.
    # Normalisation to the base ID is only for the local energy lookup.
    requested = (model or "").strip()
    url = f"{host}/api/v1/models/{requested}/endpoints"
    req = urllib.request.Request(url, headers={"User-Agent": "grams-per-token/0.3"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data.get("data", {}).get("endpoints", [])


def _base_confidence(conf: str) -> str:
    head = conf.split()[0].strip()
    return head if head in CONFIDENCE_RANK else "unknown"


def _parse_price(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_stat_p50(val) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, dict):
        for k in ("p50", "median", "mean", "avg"):
            if val.get(k) is not None:
                try:
                    return float(val[k])
                except (TypeError, ValueError):
                    return None
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _matches_incumbent(ep: dict, current_provider: str | None) -> bool:
    """Return True if an OpenRouter endpoint matches the user's current warm-cache provider/tag."""
    if not current_provider:
        return False
    needle = current_provider.strip().lower()
    if not needle:
        return False
    prov = (ep.get("provider_name") or "").strip().lower()
    tag = (ep.get("tag") or prov.replace(" ", "-")).strip().lower()
    if "/" in needle:
        return tag == needle or tag.startswith(needle + "/")
    return prov == needle or tag == needle or tag.startswith(needle + "/")


def _evaluate_feasibility(s: EndpointScore, *,
                          max_latency_ms: float | None = None,
                          min_tps: float | None = None,
                          min_uptime: float | None = None) -> tuple[bool, list[str], float]:
    """Check latency, throughput, and uptime SLO gates; return (feasible, violations, penalty_score)."""
    violations: list[str] = []
    penalty = 0.0
    if max_latency_ms is not None:
        if s.latency_p50_ms is None:
            violations.append("latency_unreported")
            penalty += 100.0
        elif s.latency_p50_ms > max_latency_ms:
            violations.append(f"latency {s.latency_p50_ms:.0f}ms > {max_latency_ms:.0f}ms")
            penalty += (s.latency_p50_ms - max_latency_ms) / max(float(max_latency_ms), 1.0)
    if min_tps is not None:
        if s.throughput_p50_tps is None:
            violations.append("throughput_unreported")
            penalty += 100.0
        elif s.throughput_p50_tps < min_tps:
            violations.append(f"throughput {s.throughput_p50_tps:.1f} < {min_tps:.1f} tok/s")
            penalty += (min_tps - s.throughput_p50_tps) / max(float(min_tps), 1e-6)
    if min_uptime is not None:
        # OpenRouter reports uptime_last_30m on 0-100 scale; accept fractional 0-1 inputs too.
        req_up = min_uptime * 100.0 if (0.0 < min_uptime <= 1.0) else float(min_uptime)
        if s.uptime_30m is None:
            violations.append("uptime_unreported")
            penalty += 100.0
        else:
            # Upstream observations are always on OpenRouter's 0-100 scale (0.9 means 0.9%, not 90%).
            obs_up = float(s.uptime_30m)
            if obs_up < req_up:
                violations.append(f"uptime {obs_up:.1f}% < {req_up:.1f}%")
                penalty += (req_up - obs_up) / max(req_up, 1.0)
    return (len(violations) == 0, violations, penalty)


def _model_it_estimate(resolved_model: str | None, provider: str, ep_q: str | None, tag_q: str | None,
                       u_tok: int, c_tok: int, o_tok: int, *,
                       total_b: float | None = None, active_b: float | None = None,
                       serving_regime: str = "single_node", batch: int | None = None,
                       speculative: str | None = None, streamed_tps: float | None = None) -> dict | None:
    """IT energy for one call of a model on a provider, or None when the model size is unknown.

    Shared by dispatch scoring and settlement, so a settled re-estimate with the same tokens
    reproduces the dispatch figure exactly.
    """
    m_tot, m_act = total_b, active_b
    user_sized = (total_b is not None) or (active_b is not None)
    is_unlisted = bool(resolved_model and resolved_model not in tc.MODELS)
    if m_tot is None and resolved_model in tc.MODELS:
        m_tot, def_act = tc.MODELS[resolved_model]
        m_act = m_act or def_act
    if m_tot is None or not (u_tok > 0 or c_tok > 0 or o_tok > 0):
        return None
    m_act_f = m_act if m_act is not None else m_tot
    nat_q = tc.MODEL_NATIVE_QUANT.get(resolved_model or "")
    if ep_q:
        q_str, quant_source = ep_q, "openrouter"
    elif tag_q:
        q_str, quant_source = tag_q, "endpoint_tag"
    elif nat_q:
        q_str, quant_source = nat_q, "model_native"
    else:
        q_str, quant_source = None, "default_16bit"
    q_bits = tc.QUANT_TO_BITS.get((q_str or "").lower(), tc.QUANT_BITS)
    widen_quant = quant_source == "model_native" and q_bits < tc.QUANT_BITS
    l_star, _ = tc.model_context_profile(resolved_model or "", m_tot, m_act_f)
    gen_s = tc._pred_duration_s(m_act_f, o_tok, u_tok, c_tok, q_bits, l_star)
    est = tc.estimate_it_energy(
        resolved_model or "", provider, m_tot, m_act_f, o_tok, u_tok, c_tok, gen_s,
        q_bits, quant_source, widen_quant, user_sized=user_sized,
        streamed_tps=streamed_tps, is_unlisted_model=is_unlisted,
        serving_regime=serving_regime, batch=batch, speculative=speculative,
    )
    return {"m_tot": m_tot, "m_act": m_act_f, "q_bits": q_bits, "quant_source": quant_source,
            "widen_quant": widen_quant, "l_star": l_star, "user_sized": user_sized,
            "is_unlisted": is_unlisted, "est": est}


def score_endpoint(ep: dict, at_iso: str | None = None,
                   data_region: str | None = None, *,
                   model: str | None = None,
                   prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
                   output_tokens: int = DEFAULT_OUTPUT_TOKENS,
                   cached_tokens: int = 0,
                   total_b: float | None = None,
                   active_b: float | None = None,
                   include_embodied: bool = False,
                   serving_regime: str = "single_node",
                   batch: int | None = None,
                   cache_warm: bool = True,
                   speculative: str | None = None) -> EndpointScore | None:
    """Resolve an OpenRouter endpoint object into a scored carbon candidate."""
    provider = tc.provider_key(ep.get("provider_name")) or ""
    tc.require_text(model or ep.get("model_id") or "", provider, ep.get("workload"))
    tag = ep.get("tag") or provider.lower().replace(" ", "-")
    raw_q = ep.get("quantization")
    ep_q = tc.known_precision(raw_q)
    tag_q = tc._quant_from_tag(tag)
    quant = ep_q or tag_q

    raw_model = model or ep.get("model_id")
    resolved_model = tc.resolve_model_id(raw_model) if raw_model else None

    cand_zones, conf = tc.candidate_zones(provider, tag, data_region or ep.get("data_region"), at_iso,
                                           endpoint_region=ep.get("endpoint_region"))
    conf = conf or "unknown"

    grid_vals = [tc.grid_intensity(z, at_iso) for z in cand_zones]
    valid = [g for g in grid_vals if g["carbonIntensity"] is not None]
    if not valid:
        return None

    btm_spec = tc.provider_btm_spec(provider)
    btm_zones_set = set((btm_spec or {}).get("zones") or [])
    blended_lows: list[float] = []
    blended_mids: list[float] = []
    blended_highs: list[float] = []
    btm_blended = False
    seen_resolved: set[str] = set()
    unique_valid: list[dict] = []
    for g in valid:
        if g["zone"] in seen_resolved:
            continue
        seen_resolved.add(g["zone"])
        unique_valid.append(g)
        z_lo, z_mid, z_hi = tc.blend_zone_intensity(g, btm_spec, at_iso)
        blended_lows.append(z_lo)
        blended_mids.append(z_mid)
        blended_highs.append(z_hi)
        if g["zone"] in btm_zones_set:
            btm_blended = True

    # Pinned only if every candidate resolves to one zone *and* has data; otherwise a
    # multi-region provider with gaps would masquerade as a single verified location.
    # Coverage counts unique attempted zones: aliases resolving to one zone count once, and zones
    # without data stay in the denominator.
    all_zones = {g["zone"] for g in grid_vals}
    entry = tc.PROVIDER_ZONES.get(provider, {})
    missing_n = len(all_zones - seen_resolved) + int(bool(entry.get("unresolved_region")))
    live_n = sum(1 for g in unique_valid if not g["source"].startswith("fallback"))
    pricing = ep.get("pricing") or {}
    prompt_price = _parse_price(pricing.get("prompt"))
    completion_price = _parse_price(pricing.get("completion"))
    cache_read_price = _parse_price(pricing.get("input_cache_read"))
    (pue_lo, pue_mid, pue_hi), pue_src = tc.provider_pue_band(provider, zones=cand_zones)

    i_lo = min(blended_lows)
    zw = tc.zone_weights(list(all_zones), provider)
    i_mid, _ = tc.weighted_zone_mean([g["zone"] for g in unique_valid], blended_mids, zw)
    i_hi = max(blended_highs)
    if missing_n or entry.get("annual_span"):
        # A candidate zone with no figure could be anywhere in the observed range (as in tc.footprint).
        span = [a["intensity"] for a in tc.ANNUAL_INTENSITY.values()] or [i_lo, i_hi]
        i_lo, i_hi = min(i_lo, min(span)), max(i_hi, max(span))

    req_cached = max(0, min(int(cached_tokens), int(prompt_tokens)))
    c_tok = req_cached if cache_warm else 0
    u_tok = max(0, int(prompt_tokens) - c_tok)
    o_tok = max(0, int(output_tokens))

    task_cost_usd: float | None = None
    cache_switch_penalty_usd: float | None = None
    if prompt_price is not None and completion_price is not None:
        eff_cache_price = cache_read_price if cache_read_price is not None else prompt_price
        task_cost_usd = u_tok * prompt_price + c_tok * eff_cache_price + o_tok * completion_price
        if req_cached > 0 and not cache_warm:
            warm_u = max(0, int(prompt_tokens) - req_cached)
            warm_cost = warm_u * prompt_price + req_cached * eff_cache_price + o_tok * completion_price
            cache_switch_penalty_usd = max(0.0, task_cost_usd - warm_cost)

    # Full task IT energy & carbon when model parameters are known
    hw_class = hw_src = e_src = None
    e_tier = None
    it_lo = it_mid = it_hi = None
    en_lo = en_mid = en_hi = None
    cg_lo = cg_mid = cg_hi = None
    emb_mid = None
    used_batch = batch if batch is not None else tc.SERVING_REGIME_BATCH.get(serving_regime, (tc.BATCH, (16, 256)))[0]
    cache_switch_penalty_g: float | None = None
    cache_breakeven_grid_ratio: float | None = None
    tps_p50 = _parse_stat_p50(ep.get("throughput_last_30m"))
    te_time_j: float | None = None

    core = _model_it_estimate(
        resolved_model, provider, ep_q, tag_q, u_tok, c_tok, o_tok,
        total_b=total_b, active_b=active_b, serving_regime=serving_regime, batch=batch,
        speculative=speculative, streamed_tps=tps_p50,
    )
    if core is not None:
        m_tot, m_act = core["m_tot"], core["m_act"]
        q_bits, quant_source, widen_quant = core["q_bits"], core["quant_source"], core["widen_quant"]
        l_star, user_sized, is_unlisted = core["l_star"], core["user_sized"], core["is_unlisted"]
        est = core["est"]
        hw_class = est["hardware_class"]
        hw_src = est["hardware_source"]
        e_tier = est["energy_tier"]
        e_src = est["energy_source"]
        used_batch = est["batch"]
        te_time_j = est["token_energy_time_j"]
        it_lo, it_mid, it_hi = est["it_wh_low"], est["it_wh_mid"], est["it_wh_high"]

        en_lo, en_mid, en_hi, cg_lo, cg_mid, cg_hi = tc._meter_bands(
            (it_lo, it_mid, it_hi), (pue_lo, pue_mid, pue_hi), (i_lo, i_mid, i_hi), entry.get("pue_alternative"))
        emb_mid = est["embodied_g_mid"]
        if include_embodied:
            cg_lo += est["embodied_g_low"]
            cg_mid += est["embodied_g_mid"]
            cg_hi += est["embodied_g_high"]

        # Cache-recomputation penalty & CarbonRouter break-even grid ratio (E_hit / E_miss)
        if req_cached > 0:
            if not cache_warm:
                warm_u = max(0, int(prompt_tokens) - req_cached)
                warm_gen_s = tc._pred_duration_s(m_act, o_tok, warm_u, req_cached, q_bits, l_star)
                est_warm = tc.estimate_it_energy(
                    resolved_model or "", provider, m_tot, m_act, o_tok, warm_u, req_cached, warm_gen_s,
                    q_bits, quant_source, widen_quant, user_sized=user_sized,
                    is_unlisted_model=is_unlisted, serving_regime=serving_regime, batch=batch,
                    speculative=speculative,
                )
                warm_cg_mid = i_mid * (pue_mid * est_warm["it_wh_mid"]) / 1000.0
                cache_switch_penalty_g = max(0.0, (i_mid * en_mid / 1000.0) - warm_cg_mid)
                if it_mid > 0:
                    cache_breakeven_grid_ratio = round(est_warm["it_wh_mid"] / it_mid, 4)
            else:
                cold_gen_s = tc._pred_duration_s(m_act, o_tok, int(prompt_tokens), 0, q_bits, l_star)
                est_cold = tc.estimate_it_energy(
                    resolved_model or "", provider, m_tot, m_act, o_tok, int(prompt_tokens), 0, cold_gen_s,
                    q_bits, quant_source, widen_quant, user_sized=user_sized,
                    is_unlisted_model=is_unlisted, serving_regime=serving_regime, batch=batch,
                    speculative=speculative,
                )
                if est_cold["it_wh_mid"] > 0:
                    cache_breakeven_grid_ratio = round(it_mid / est_cold["it_wh_mid"], 4)

    return EndpointScore(
        provider_name=provider,
        tag=tag,
        quantization=quant,
        zones=unique_valid,
        intensity_low=i_lo,
        intensity_mid=i_mid,
        intensity_high=i_hi,
        confidence=conf,
        confidence_base=_base_confidence(conf),
        pinned=len(all_zones) == 1 and missing_n == 0,
        missing_zones=missing_n,
        live_zones=live_n,
        total_zones=len(all_zones),
        prompt_price=prompt_price,
        completion_price=completion_price,
        pue=pue_mid,
        pue_low=pue_lo,
        pue_high=pue_hi,
        pue_source=pue_src,
        live_share=round(live_n / len(all_zones), 3),
        btm_power=tc.provider_btm(provider),
        btm_blended=btm_blended,
        model=resolved_model,
        requested_model=raw_model,
        hardware_class=hw_class,
        hardware_source=hw_src,
        energy_tier=e_tier,
        energy_source=e_src,
        energy_method=core["est"]["energy_method"] if core else None,
        includes_embodied=include_embodied,
        power_limit_exceeded=bool(core and (core["est"].get("implied_gpu_power_share") or 0) > 1),
        grid_accounting=sorted({g["accounting"] for g in unique_valid if g.get("accounting")}),
        it_wh_low=it_lo,
        it_wh_mid=it_mid,
        it_wh_high=it_hi,
        energy_wh_low=en_lo,
        energy_wh_mid=en_mid,
        energy_wh_high=en_hi,
        carbon_g_low=cg_lo,
        carbon_g_mid=cg_mid,
        carbon_g_high=cg_hi,
        embodied_g=emb_mid,
        cache_read_price=cache_read_price,
        task_cost_usd=task_cost_usd,
        latency_p50_ms=_parse_stat_p50(ep.get("latency_last_30m")),
        throughput_p50_tps=tps_p50,
        uptime_30m=_parse_price(ep.get("uptime_last_30m")),
        serving_regime=serving_regime,
        batch=used_batch,
        batch_requested=batch,
        speculative=speculative,
        total_b=total_b,
        active_b=active_b,
        cache_warm=cache_warm,
        cache_switch_penalty_g=cache_switch_penalty_g,
        cache_switch_penalty_usd=cache_switch_penalty_usd,
        cache_breakeven_grid_ratio=cache_breakeven_grid_ratio,
        token_energy_time_j=te_time_j,
    )


def _sort_key_for(mode: str, strategy: str):
    if mode == "carbon":
        def key(s: EndpointScore):
            primary = {
                "high": s.carbon_g_high,
                "mid": s.carbon_g_mid,
                "low": s.carbon_g_low,
            }[strategy]
            return (
                primary is None,
                round(primary, 9) if primary is not None else float("inf"),
                s.missing_zones > 0,
                round(s.carbon_g_mid, 9) if s.carbon_g_mid is not None else float("inf"),
                s.btm_power,
                s.total_zones,
                -CONFIDENCE_RANK[s.confidence_base],
                s.task_cost_usd is None,
                s.task_cost_usd if s.task_cost_usd is not None else float("inf"),
                s.tag,
            )
        return key
    if mode == "grid":
        def key(s: EndpointScore):
            primary = {
                "high": s.intensity_high * s.pue_high,
                "mid": s.intensity_mid * s.pue,
                "low": s.intensity_low * s.pue_low,
            }[strategy]
            return (
                round(primary, 9),
                s.missing_zones > 0,
                round(s.intensity_mid * s.pue, 9),
                s.btm_power,
                s.total_zones,
                -CONFIDENCE_RANK[s.confidence_base],
                s.task_cost_usd is None,
                s.task_cost_usd if s.task_cost_usd is not None else float("inf"),
                s.tag,
            )
        return key
    if mode == "price":
        def key(s: EndpointScore):
            c_tie = s.carbon_g_mid if s.carbon_g_mid is not None else (s.intensity_mid * s.pue)
            return (
                s.task_cost_usd is None,
                s.task_cost_usd if s.task_cost_usd is not None else float("inf"),
                c_tie,
                s.tag,
            )
        return key
    if mode == "throughput":
        def key(s: EndpointScore):
            return (
                s.throughput_p50_tps is None,
                -(s.throughput_p50_tps or 0.0),
                s.tag,
            )
        return key
    if mode == "latency":
        def key(s: EndpointScore):
            return (
                s.latency_p50_ms is None,
                s.latency_p50_ms if s.latency_p50_ms is not None else float("inf"),
                s.tag,
            )
        return key
    raise ValueError(f"Unknown rank_by {mode!r}; expected one of {sorted(VALID_RANK_BY)}")


def _positive_int(v) -> int | None:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def endpoint_capacity_violations(ep: dict, *, prompt_tokens: int, output_tokens: int) -> list[str]:
    """Hard capacity limits published by OpenRouter for an endpoint.

    An endpoint whose max_completion_tokens, max_prompt_tokens, or context_length cannot hold the
    request cannot complete it, so it must never be ranked (nor re-admitted by a soft-gate fallback).
    Limits are read from the endpoint dict and from nested top_provider/limits blocks when present.
    """
    def _lim(key: str) -> int | None:
        for src in (ep, ep.get("top_provider") or {}, ep.get("limits") or {}):
            if isinstance(src, dict):
                v = _positive_int(src.get(key))
                if v is not None:
                    return v
        return None

    viols: list[str] = []
    p_tok = max(int(prompt_tokens or 0), 0)
    o_tok = max(int(output_tokens or 0), 0)
    max_out = _lim("max_completion_tokens")
    max_in = _lim("max_prompt_tokens")
    ctx = _lim("context_length")
    if max_out is not None and o_tok > max_out:
        viols.append(f"output {o_tok} > max_completion_tokens {max_out}")
    if max_in is not None and p_tok > max_in:
        viols.append(f"prompt {p_tok} > max_prompt_tokens {max_in}")
    if ctx is not None and p_tok + o_tok > ctx:
        viols.append(f"prompt+output {p_tok + o_tok} > context_length {ctx}")
    return viols


def rank_endpoints(endpoints: list[dict], *, at_iso: str | None = None,
                   data_region: str | None = None, strategy: str = "high",
                   pinned_only: bool = False, min_confidence: str | None = None,
                   model: str | None = None,
                   prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
                   output_tokens: int = DEFAULT_OUTPUT_TOKENS,
                   cached_tokens: int = 0,
                   total_b: float | None = None,
                   active_b: float | None = None,
                   include_embodied: bool = False,
                   rank_by: str = "auto",
                   serving_regime: str = "single_node",
                   batch: int | None = None,
                   current_provider: str | None = None,
                   max_latency_ms: float | None = None,
                   min_tps: float | None = None,
                   min_uptime: float | None = None,
                   speculative: str | None = None,
                   capacity_excluded: list | None = None) -> list[EndpointScore]:
    """Score and rank endpoints by full task carbon (default when model known) or another policy.

    strategy (applies to 'carbon' and 'grid'):
      - 'high' (default): conservative upper bound; rewards pinned low-carbon, efficient deployments.
      - 'mid': midpoint estimate.
      - 'low': optimistic lower bound.

    rank_by:
      - 'auto' (default): full task carbon ('carbon') if model energy is available, else 'grid'.
      - 'carbon': full operational (or +embodied) gCO2e per task.
      - 'grid': PUE-adjusted grid intensity (gCO2e / IT kWh) only.
      - 'price': task USD cost (OpenRouter :floor baseline).
      - 'throughput': highest 30m median tok/s (OpenRouter :nitro baseline).
      - 'latency': lowest 30m median latency ms.

    Session cache stickiness: when current_provider is given and cached_tokens > 0, only matching
    incumbent endpoint(s) receive warm cache hits; all other candidates are charged cold prefill
    recomputation (CarbonRouter mechanism, arXiv:2610.35230).

    Feasibility gates: max_latency_ms, min_tps, min_uptime filter candidates before ranking, with a
    GAR-style minimum-violation fallback if no candidate satisfies every constraint.

    Capacity limits (max_completion_tokens, max_prompt_tokens, context_length) are hard: endpoints
    that cannot hold the request are dropped before scoring and never re-enter via the fallback.
    Pass a list as capacity_excluded to receive {"tag", "provider", "violations"} records.
    """
    if strategy not in {"high", "mid", "low"}:
        raise ValueError(f"Unknown strategy {strategy!r}; expected 'high', 'mid', or 'low'")
    if rank_by not in VALID_RANK_BY:
        raise ValueError(f"Unknown rank_by {rank_by!r}; expected one of {sorted(VALID_RANK_BY)}")
    min_rank = CONFIDENCE_RANK.get(min_confidence or "", -1)
    has_gates = (max_latency_ms is not None) or (min_tps is not None) or (min_uptime is not None)
    stickiness_active = bool(current_provider and cached_tokens > 0)

    scored: list[EndpointScore] = []
    penalties: dict[int, float] = {}
    for ep in endpoints:
        # Skip explicitly offline/error endpoints when OpenRouter reports status != 0.
        if ep.get("status") not in (None, 0):
            continue
        cap_viols = endpoint_capacity_violations(ep, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
        if cap_viols:
            if capacity_excluded is not None:
                capacity_excluded.append({
                    "tag": ep.get("tag") or ep.get("provider_name"),
                    "provider": ep.get("provider_name"),
                    "violations": cap_viols,
                })
            continue
        is_warm = _matches_incumbent(ep, current_provider) if stickiness_active else True
        s = score_endpoint(
            ep, at_iso=at_iso, data_region=data_region, model=model,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            cached_tokens=cached_tokens, total_b=total_b, active_b=active_b,
            include_embodied=include_embodied, serving_regime=serving_regime,
            batch=batch, cache_warm=is_warm, speculative=speculative,
        )
        if s is None:
            continue
        if pinned_only and not s.pinned:
            continue
        if CONFIDENCE_RANK[s.confidence_base] < min_rank:
            continue
        if has_gates:
            ok, viols, pen = _evaluate_feasibility(
                s, max_latency_ms=max_latency_ms, min_tps=min_tps, min_uptime=min_uptime,
            )
            s.feasible = ok
            s.feasibility_violations = viols
            penalties[id(s)] = pen
        scored.append(s)

    if not scored:
        return scored

    eff_mode = rank_by
    if eff_mode == "auto":
        eff_mode = "carbon" if all(s.carbon_g_mid is not None for s in scored) else "grid"
    base_key = _sort_key_for(eff_mode, strategy)

    if has_gates:
        feasible_only = [s for s in scored if s.feasible]
        if feasible_only:
            feasible_only.sort(key=base_key)
            return feasible_only
        # Minimum-violation fallback (GAR-style): sort by smallest relative violation, then ranking policy.
        scored.sort(key=lambda s: (round(penalties.get(id(s), 0.0), 6), base_key(s)))
        return scored

    scored.sort(key=base_key)
    return scored


def _unshared_load_sigma_pair(a: EndpointScore, b: EndpointScore) -> float:
    """Combined log-sigma for unobserved provider serving-load divergence between two endpoints.

    Even when two providers run the same model, GPU class, and quantization, their serving batch
    and utilisation are independent and unobserved (arXiv:2608.06188). Cancelling shared model/HW
    uncertainty must retain this unshared load term so abstention remains honest.
    """
    if a.tag == b.tag:
        return 0.0
    if a.throughput_p50_tps and b.throughput_p50_tps and a.throughput_p50_tps > 0 and b.throughput_p50_tps > 0:
        ratio = max(a.throughput_p50_tps, b.throughput_p50_tps) / min(a.throughput_p50_tps, b.throughput_p50_tps)
        if ratio <= 1.5:
            lo, _, hi = UNSHARED_LOAD_BAND_MATCHED_TPS
        elif ratio > 2.0:
            lo, _, hi = UNSHARED_LOAD_BAND_DIVERGENT_TPS
        else:
            lo, _, hi = UNSHARED_LOAD_BAND_DEFAULT
    else:
        lo, _, hi = UNSHARED_LOAD_BAND_DEFAULT
    sig_one = math.log(hi / lo) / (2.0 * 1.645)
    return math.hypot(sig_one, sig_one)


def _paired_log_sigma(a: EndpointScore, b: EndpointScore, use_carbon: bool) -> tuple[float, float, float]:
    """Return (mid_a, mid_b, combined_log_sigma), cancelling shared model/HW terms but keeping unshared load."""
    same_it = (
        use_carbon
        and not (a.includes_embodied or b.includes_embodied)
        and a.model == b.model
        and a.it_wh_mid is not None
        and a.batch == b.batch
        and a.serving_regime == b.serving_regime
        and a.hardware_class == b.hardware_class
        and a.energy_tier == b.energy_tier
        and a.quantization == b.quantization
        and a.cache_warm == b.cache_warm
        and b.it_wh_mid is not None
        and math.isclose(a.it_wh_mid, b.it_wh_mid, rel_tol=1e-12)
        and all(x is not None and y is not None and math.isclose(x, y, rel_tol=1e-12)
                for x, y in ((a.it_wh_low, b.it_wh_low), (a.it_wh_high, b.it_wh_high)))
    )
    if use_carbon and not same_it:
        lo_a, mid_a, hi_a = a.carbon_g_low, a.carbon_g_mid, a.carbon_g_high
        lo_b, mid_b, hi_b = b.carbon_g_low, b.carbon_g_mid, b.carbon_g_high
        sig_load = 0.0  # full IT energy bands already carry each provider's batch/load spread
    else:
        # Grid-only mode or identical IT energy path: compare PUE x grid intensity directly.
        lo_a, mid_a, hi_a = a.intensity_low * a.pue_low, a.intensity_mid * a.pue, a.intensity_high * a.pue_high
        lo_b, mid_b, hi_b = b.intensity_low * b.pue_low, b.intensity_mid * b.pue, b.intensity_high * b.pue_high
        # In carbon mode, cancelling shared model/HW error must still retain unshared serving-load uncertainty.
        sig_load = _unshared_load_sigma_pair(a, b) if (use_carbon and same_it) else 0.0

    def spread(lo, mid, hi):
        # An open or nonpositive bound cannot support a log-scale comparison.
        if lo is None or mid is None or hi is None or not 0 < lo <= mid <= hi < math.inf:
            return math.inf
        return max(math.log(mid) - math.log(lo), math.log(hi) - math.log(mid)) / 1.645

    return float(mid_a or 0.0), float(mid_b or 0.0), math.hypot(spread(lo_a, mid_a, hi_a), spread(lo_b, mid_b, hi_b), sig_load)


def paired_prob_lower(a: EndpointScore, b: EndpointScore) -> float:
    """Uncalibrated comparison score under a lognormal approximation to scenario ranges."""
    use_carbon = a.carbon_g_mid is not None and b.carbon_g_mid is not None
    if (a.carbon_g_mid is None) != (b.carbon_g_mid is None):
        return 0.5
    if use_carbon and any(s.carbon_g_low is None or s.carbon_g_high is None
                          or not 0 < s.carbon_g_low <= (s.carbon_g_mid or 0) <= s.carbon_g_high < math.inf
                          for s in (a, b)):
        return 0.5
    mid_a, mid_b, sigma = _paired_log_sigma(a, b, use_carbon)
    if not math.isfinite(sigma) or mid_a <= 0 or mid_b <= 0:
        return 0.5
    diff = math.log(mid_b) - math.log(mid_a)
    if sigma < 1e-9:
        return 1.0 if diff > 1e-9 else (0.0 if diff < -1e-9 else 0.5)
    return 0.5 * (1.0 + math.erf(diff / (sigma * math.sqrt(2.0))))


def _load_known(a: EndpointScore, b: EndpointScore) -> bool:
    """Our load readings cover GPU servers with no fixed serving regime."""
    return all(s.carbon_g_mid is not None and tc.on_gpus(s.hardware_class)
               and s.serving_regime == "single_node" and s.batch == tc.DENSE_DEFAULT_BATCH for s in (a, b))


def _comparison_limits(a: EndpointScore, b: EndpointScore) -> list[str]:
    """Reasons a large model score alone cannot establish a robust ordering."""
    reasons = []
    if not _load_known(a, b):
        reasons.append("unsupported load")
    if a.power_limit_exceeded or b.power_limit_exceeded:
        reasons.append("reference power exceeds limit")
    if a.missing_zones or b.missing_zones:
        reasons.append("missing grid data")
    bases = {str(zone["basis"]).split()[0] for score in (a, b) for zone in score.zones if zone.get("basis")}
    if len(bases) > 1:
        reasons.append("mixed grid factor boundaries")
    if len(set(a.grid_accounting + b.grid_accounting)) > 1:
        reasons.append("mixed grid accounting")
    if a.includes_embodied != b.includes_embodied:
        reasons.append("different carbon boundaries")
    if a.quantization != b.quantization:
        reasons.append("different precision")
    if a.energy_wh_mid is not None and b.energy_wh_mid is not None and (a.intensity_high > a.intensity_low or b.intensity_high > b.intensity_low):
        worst = a.energy_wh_mid * a.intensity_high / 1000
        best = b.energy_wh_mid * b.intensity_low / 1000
        if a.includes_embodied:
            worst += a.embodied_g or 0
        if b.includes_embodied:
            best += b.embodied_g or 0
        if worst >= best:
            reasons.append("placement can erase lead")
    return reasons


def same_listing(a: EndpointScore, b: EndpointScore) -> bool:
    """Two listings of one host with the same estimate, such as price tiers. Choosing between them changes nothing here."""
    return a.provider_name == b.provider_name and (
        a.carbon_g_low, a.carbon_g_mid, a.carbon_g_high, a.intensity_low, a.intensity_mid, a.intensity_high, a.pue_low, a.pue, a.pue_high,
    ) == (b.carbon_g_low, b.carbon_g_mid, b.carbon_g_high, b.intensity_low, b.intensity_mid, b.intensity_high, b.pue_low, b.pue, b.pue_high)


def confidence_tie_set(scores: list[EndpointScore], *, threshold: float = 0.85) -> dict:
    """Assess whether scores[0] is clearly lower-carbon than all alternatives under the model.

    P values are model-based decision scores, not calibrated probabilities (see the module note).

    Returns a dict with:
      - abstain: True when at least one alternative has P(best < alt) < threshold, when moderate server load
        alone could reverse scores[0] and an alternative, or when the energy per request is unknown
      - threshold: decision-score cutoff (default 0.85)
      - best_tag: scores[0].tag
      - min_prob_lower: lowest P(best < alt) across alternatives (1.0 if single endpoint)
      - tie_tags: list of tags in the indistinguishable tie-set (always includes best_tag); an
        alternative is a tie only when 1 - threshold < P(best < alt) < threshold (two-sided)
      - defeated_by: alternatives lower than scores[0] that pass every check scores[0] would have to pass
      - single_candidate: True when only one endpoint survived (no comparison was made;
        min_prob_lower is then None)
      - one_host: True when every alternative is another listing of the same host with the same estimate
      - interval_overlaps_all: True if scores[0]'s full [low, high] band overlaps every alternative
      - load_check: how much load alone would have to differ to reverse scores[0] and its closest alternative
        (see token_carbon.load_check). None without carbon
        estimates, with non-GPU hardware, or when scores[0] does not have the lowest midpoint.
      - load_ties: alternatives that clear the score but that moderate load could reverse. Also in tie_tags. Pairs
        without applicable load evidence cannot pass. comparison_limits records additional vetoes by tag.
    """
    if not scores:
        return {"abstain": False, "threshold": threshold, "best_tag": None,
                "min_prob_lower": None, "tie_tags": [], "defeated_by": [],
                "single_candidate": False, "one_host": False, "interval_overlaps_all": False, "load_check": None, "load_ties": [], "comparison_limits": {}}
    best = scores[0]
    if len(scores) == 1:
        return {"abstain": False, "threshold": threshold, "best_tag": best.tag,
                "min_prob_lower": None, "tie_tags": [best.tag], "defeated_by": [],
                "single_candidate": True, "one_host": False, "interval_overlaps_all": False, "load_check": None, "load_ties": [], "comparison_limits": {}}
    use_carbon = all(s.carbon_g_mid is not None for s in scores)
    tie_tags = [best.tag]
    defeated_by: list[str] = []
    load_ties: list[str] = []
    limits: dict[str, list[str]] = {}
    min_p = 1.0
    overlaps_all = True
    for alt in scores[1:]:
        p = paired_prob_lower(best, alt)
        if p < min_p:
            min_p = p
        lower, higher = (best, alt) if p >= 0.5 else (alt, best)      # the same checks apply whichever one leads
        if 1.0 - threshold < p < threshold:
            tie_tags.append(alt.tag)
        elif not use_carbon:
            limits[alt.tag] = ["energy unknown, so only the grids were compared"]
            tie_tags.append(alt.tag)
        elif reasons := _comparison_limits(lower, higher):
            limits[alt.tag] = reasons
            tie_tags.append(alt.tag)
        elif (c := tc.load_check(lower.carbon_g_mid or 0.0, higher.carbon_g_mid or 0.0)) and not c["holds_at_moderate_load"]:
            tie_tags.append(alt.tag)
            load_ties.append(alt.tag)
        elif lower is alt:
            defeated_by.append(alt.tag)
        if (use_carbon and best.carbon_g_high is not None and best.carbon_g_low is not None
                and alt.carbon_g_high is not None and alt.carbon_g_low is not None):
            ov = (best.carbon_g_high >= alt.carbon_g_low) and (alt.carbon_g_high >= best.carbon_g_low)
        else:
            ov = ((best.intensity_high * best.pue_high) >= (alt.intensity_low * alt.pue_low)
                  and (alt.intensity_high * alt.pue_high) >= (best.intensity_low * best.pue_low))
        if not ov:
            overlaps_all = False
    load = None
    if all(_load_known(best, alt) for alt in scores[1:]):
        closest = min(float(s.carbon_g_mid or 0.0) for s in scores[1:])
        if closest >= float(best.carbon_g_mid or 0.0):
            load = tc.load_check(float(best.carbon_g_mid or 0.0), closest)
    return {
        "abstain": len(tie_tags) > 1 or bool(defeated_by),
        "threshold": threshold,
        "best_tag": best.tag,
        "min_prob_lower": round(min_p, 3),
        "tie_tags": tie_tags,
        "defeated_by": defeated_by,
        "single_candidate": False,
        "one_host": all(same_listing(best, alt) for alt in scores[1:]),
        "interval_overlaps_all": overlaps_all,
        "load_check": load,
        "load_ties": load_ties,
        "comparison_limits": limits,
    }


def compare_policies(scores: list[EndpointScore], *, strategy: str = "high") -> dict:
    """Compare the winning endpoint under full-carbon, grid-only, price, and speed baselines.

    Differences use the selected grid factors, which may include upstream emissions. No physical abatement is inferred.
    """
    if not scores:
        return {}
    has_carbon = all(s.carbon_g_mid is not None for s in scores)
    fc_ranked = sorted(scores, key=_sort_key_for("carbon" if has_carbon else "grid", strategy))
    fc_win = fc_ranked[0]
    fc_mid_win = min(scores, key=_sort_key_for("carbon" if has_carbon else "grid", "mid"))
    grid_win = min(scores, key=_sort_key_for("grid", strategy))

    priced = [s for s in scores if s.task_cost_usd is not None]
    cheap_win = min(priced, key=_sort_key_for("price", strategy)) if priced else None

    with_tps = [s for s in scores if s.throughput_p50_tps is not None]
    fast_win = min(with_tps, key=_sort_key_for("throughput", strategy)) if with_tps else None

    with_lat = [s for s in scores if s.latency_p50_ms is not None]
    lat_win = min(with_lat, key=_sort_key_for("latency", strategy)) if with_lat else None

    def _entry(ep: EndpointScore | None, ref: EndpointScore) -> dict | None:
        if ep is None:
            return None
        out = {
            "tag": ep.tag,
            "provider_name": ep.provider_name,
            "requested_model": ep.requested_model,
        "hardware_class": ep.hardware_class,
            "quantization": ep.quantization,
            "pinned": ep.pinned,
            "disagrees_with_carbon": ep.tag != ref.tag,
            "carbon_g_mid": ep.carbon_g_mid,
            "carbon_g_high": ep.carbon_g_high,
            "it_wh_mid": ep.it_wh_mid,
            "grid_pue_high": ep.intensity_high * ep.pue_high,
            "grid_pue_mid": ep.intensity_mid * ep.pue,
            "task_cost_usd": ep.task_cost_usd,
            "throughput_p50_tps": ep.throughput_p50_tps,
            "latency_p50_ms": ep.latency_p50_ms,
        }
        if has_carbon and ep.carbon_g_mid and ref.carbon_g_mid:
            # Positive value means the full-carbon pick has lower attributed CO2e than this baseline.
            out["attributed_carbon_mid_diff_pct"] = round((ep.carbon_g_mid - ref.carbon_g_mid) / ep.carbon_g_mid * 100.0, 2)
            if ep.carbon_g_high and ref.carbon_g_high is not None:
                out["attributed_carbon_high_diff_pct"] = round((ep.carbon_g_high - ref.carbon_g_high) / ep.carbon_g_high * 100.0, 2)
        if ep.task_cost_usd is not None and ref.task_cost_usd is not None and ep.task_cost_usd > 0:
            out["cost_delta_pct"] = round((ref.task_cost_usd - ep.task_cost_usd) / ep.task_cost_usd * 100.0, 2)
        return out

    # Carbon-blind default baseline: equal-weight average and median across all active endpoints
    # (approximates OpenRouter default load balancing when no carbon preference is supplied).
    blind_entry: dict | None = None
    median_ep: EndpointScore | None = None
    if has_carbon:
        mids = [s.carbon_g_mid for s in scores if s.carbon_g_mid is not None]
        highs = [s.carbon_g_high for s in scores if s.carbon_g_high is not None]
        costs = [s.task_cost_usd for s in scores if s.task_cost_usd is not None]
        if mids and highs and fc_win.carbon_g_mid and fc_win.carbon_g_high:
            mean_mid = statistics.mean(mids)
            mean_hi = statistics.mean(highs)
            mean_cost = statistics.mean(costs) if costs else None
            blind_entry = {
                "tag": "carbon_blind_equal_weight",
                "n_endpoints": len(scores),
                # Evidence, not a count: a uniform carbon-blind pick disagrees only when its expected
                # carbon exceeds the carbon pick's by more than 1%; identical endpoints agree.
                "disagrees_with_carbon": mean_mid > fc_win.carbon_g_mid * 1.01,
                "selection_prob_carbon_equivalent": round(
                    sum(1 for m in mids if m <= fc_win.carbon_g_mid * 1.01) / len(mids), 3),
                "carbon_g_mid": mean_mid,
                "carbon_g_high": mean_hi,
                "task_cost_usd": mean_cost,
                "attributed_carbon_mid_diff_pct": round((mean_mid - fc_win.carbon_g_mid) / mean_mid * 100.0, 2),
                "attributed_carbon_high_diff_pct": round((mean_hi - fc_win.carbon_g_high) / mean_hi * 100.0, 2),
            }
            if mean_cost is not None and fc_win.task_cost_usd is not None and mean_cost > 0:
                blind_entry["cost_delta_pct"] = round((fc_win.task_cost_usd - mean_cost) / mean_cost * 100.0, 2)
        by_mid = sorted(scores, key=lambda s: (s.carbon_g_mid is None, s.carbon_g_mid or float("inf"), s.tag))
        median_ep = by_mid[len(by_mid) // 2]

    return {
        "strategy": strategy,
        "n_endpoints": len(scores),
        "has_carbon": has_carbon,
        "abstention": confidence_tie_set(fc_ranked),
        "full_carbon": _entry(fc_win, fc_win),
        "full_carbon_mid": _entry(fc_mid_win, fc_win),
        "grid_only": _entry(grid_win, fc_win),
        "carbon_blind_mean": blind_entry,
        "median_endpoint": _entry(median_ep, fc_win),
        "cheapest": _entry(cheap_win, fc_win),
        "fastest": _entry(fast_win, fc_win),
        "lowest_latency": _entry(lat_win, fc_win),
    }


def rank_model(model: str, *, host: str = "https://openrouter.ai", at_iso: str | None = None,
               strategy: str = "high", pinned_only: bool = False,
               min_confidence: str | None = None,
               prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
               output_tokens: int = DEFAULT_OUTPUT_TOKENS,
               cached_tokens: int = 0,
               total_b: float | None = None,
               active_b: float | None = None,
               include_embodied: bool = False,
               rank_by: str = "auto",
               serving_regime: str = "single_node",
               batch: int | None = None,
               current_provider: str | None = None,
               max_latency_ms: float | None = None,
               min_tps: float | None = None,
               min_uptime: float | None = None,
               speculative: str | None = None,
               capacity_excluded: list | None = None) -> list[EndpointScore]:
    """Fetch a model's live endpoints from OpenRouter and rank them."""
    hostname = urllib.parse.urlparse(host).hostname or ""
    data_region = HOST_DATA_REGION.get(hostname)
    eps = fetch_endpoints(model, host=host)
    return rank_endpoints(
        eps, at_iso=at_iso, data_region=data_region, strategy=strategy,
        pinned_only=pinned_only, min_confidence=min_confidence, model=model,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        cached_tokens=cached_tokens, total_b=total_b, active_b=active_b,
        include_embodied=include_embodied, rank_by=rank_by,
        serving_regime=serving_regime, batch=batch,
        current_provider=current_provider, max_latency_ms=max_latency_ms,
        min_tps=min_tps, min_uptime=min_uptime, speculative=speculative,
        capacity_excluded=capacity_excluded,
    )


def format_table(scores: list[EndpointScore], *, show_baselines: bool = True,
                 strategy: str = "high") -> str:
    if not scores:
        return "No matching endpoints."
    has_carbon = all(s.carbon_g_mid is not None for s in scores)
    if has_carbon:
        lines = [
            f"{'TAG':28s} {'mgCO2e (lo–hi, mid)':24s} {'IT mWh':8s} {'GRID':12s} {'PUE':9s} {'HW':16s} {'$/1k':8s} {'PIN':3s} {'Q'}",
            "-" * 124,
        ]
        for s in scores:
            c_lo = s.carbon_g_low if s.carbon_g_low is not None else 0.0
            c_hi = s.carbon_g_high if s.carbon_g_high is not None else 0.0
            c_mid = s.carbon_g_mid if s.carbon_g_mid is not None else 0.0
            it_mid = s.it_wh_mid if s.it_wh_mid is not None else 0.0
            c_rng = f"{c_lo*1000:.1f}–{c_hi*1000:.1f} ({c_mid*1000:.1f})"
            g_s = (f"{s.intensity_mid:.0f}" if (s.pinned and abs(s.intensity_high - s.intensity_low) < 0.5)
                   else f"{s.intensity_low:.0f}–{s.intensity_high:.0f}")
            pue_s = f"{s.pue:.2f}" if s.pue_low == s.pue_high else f"{s.pue_low:.2f}–{s.pue_high:.2f}"
            hw_s = f"{(s.hardware_class or '-')[:12]} T{s.energy_tier or '?'}"
            cost_s = f"${s.task_cost_usd*1000:.3f}" if s.task_cost_usd is not None else "-"
            btm = " [BTM!]" if s.btm_blended else (" [BTM-site]" if s.btm_power else "")
            gap = f" [{s.missing_zones} gap]" if s.missing_zones else ""
            c_tag = " [cold-cache]" if (not s.cache_warm and s.cache_switch_penalty_g is not None) else ""
            f_tag = " [SLO-fallback]" if not s.feasible else ""
            lines.append(
                f"{s.tag:28s} {c_rng:24s} {it_mid*1000:7.1f}  {g_s:12s} {pue_s:9s} {hw_s:16s} "
                f"{cost_s:8s} {'yes' if s.pinned else 'no':3s} {s.quantization or '-'}{btm}{gap}{c_tag}{f_tag}"
            )
    else:
        lines = [
            f"{'TAG':30s} {'gCO2e/kWh (lo–hi, mid)':24s} {'PUE':10s} {'ZONES':5s} {'LIVE':5s} {'CONF':10s} {'PIN':4s} {'QUANT'}",
            "-" * 103,
        ]
        for s in scores:
            rng = (f"{s.intensity_mid:.0f}" if (s.pinned and abs(s.intensity_high - s.intensity_low) < 0.5)
                   else f"{s.intensity_low:.0f}–{s.intensity_high:.0f} (mid {s.intensity_mid:.0f})")
            pue_s = f"{s.pue:.2f}" if s.pue_low == s.pue_high else f"{s.pue_low:.2f}–{s.pue_high:.2f}"
            btm = " [BTM!]" if s.btm_blended else (" [BTM-site]" if s.btm_power else "")
            gap = f" [{s.missing_zones} zone(s) no data]" if s.missing_zones else ""
            lines.append(
                f"{s.tag:30s} {rng:24s} {pue_s:10s} {s.total_zones:<5d} {s.live_zones}/{s.total_zones:<3d} "
                f"{s.confidence_base:10s} {'yes' if s.pinned else 'no':4s} {s.quantization or '-'}{btm}{gap}"
            )

    if {"production", "consumption"}.issubset({basis for score in scores for basis in score.grid_accounting}):
        lines.append("Warning: endpoints mix production and consumption grid accounting.")
    methods = sorted({f"T{s.energy_tier} {s.energy_method}" for s in scores if s.energy_method})
    if has_carbon and methods:
        lines.append("Without whole-server telemetry, energy uses " + ", ".join(methods) + ".")
    tot_z = sum(s.total_zones for s in scores)
    live_z = sum(s.live_zones for s in scores)
    pct = round(live_z / tot_z * 100) if tot_z else 0
    pub_pue = sum(1 for s in scores if s.pue_source == "published")
    cls_pue = sum(1 for s in scores if s.pue_source.startswith("class:"))
    best = scores[0]
    lines.append("")
    lines.append(
        f"Provenance: {live_z}/{tot_z} candidate zone lookups live ({pct}%); "
        f"{pub_pue}/{len(scores)} published PUE, {cls_pue}/{len(scores)} facility-class PUE band; "
        f"regime {best.serving_regime} (B={best.batch})."
    )
    if any(not s.feasible for s in scores):
        v0 = ", ".join(best.feasibility_violations)
        lines.append(
            f"Feasibility fallback: no endpoint met all requested SLO gates; showing minimum-violation ranking (top: {v0})."
        )
    warm_inc = [s for s in scores if s.cache_warm and s.cache_breakeven_grid_ratio is not None]
    cold_penalties = [s.cache_switch_penalty_g for s in scores
                      if (not s.cache_warm) and s.cache_switch_penalty_g is not None]
    if warm_inc and cold_penalties:
        inc = warm_inc[0]
        med_pen_mg = statistics.median([p * 1000.0 for p in cold_penalties])
        lines.append(
            f"Cache stickiness: incumbent {inc.tag} holds warm prompt cache "
            f"(switching forfeits cache: median +{med_pen_mg:.1f} mgCO2e cold prefill; "
            f"break-even grid ratio {inc.cache_breakeven_grid_ratio:.2f}x)."
        )
    if show_baselines and has_carbon and len(scores) > 1:
        cmp = compare_policies(scores, strategy=strategy)
        b_parts: list[str] = []
        g = cmp.get("grid_only")
        if g:
            if g["disagrees_with_carbon"]:
                b_parts.append(f"grid-only={g['tag']} ({g.get('attributed_carbon_mid_diff_pct', 0):+.0f}% attributed mid CO2e diff)")
            else:
                b_parts.append(f"grid-only={g['tag']} (agrees)")
        ch = cmp.get("cheapest")
        if ch:
            if ch["disagrees_with_carbon"]:
                cd = ch.get("cost_delta_pct")
                cd_s = f", {cd:+.0f}% cost" if cd is not None else ""
                b_parts.append(f"cheapest={ch['tag']} ({ch.get('attributed_carbon_mid_diff_pct', 0):+.0f}% attributed mid CO2e diff{cd_s})")
            else:
                b_parts.append(f"cheapest={ch['tag']} (agrees)")
        fa = cmp.get("fastest")
        if fa:
            b_parts.append(f"fastest={fa['tag']} ({fa['throughput_p50_tps']:.0f} tok/s)")
        if b_parts:
            lines.append("Baselines (location-based attribution, not guaranteed abatement): " + " | ".join(b_parts))
    tie = confidence_tie_set(scores)
    if tie["single_candidate"]:
        lines.append(f"Only one candidate survived the filters; no comparison was made. Provider filter: {json.dumps(best.provider_preference())}")
    elif tie["one_host"]:
        same = "with the same estimate" if best.carbon_g_mid is not None else "on the same grid. We can't estimate their energy"
        lines.append(f"Only one host serves this model here ({best.provider_name}, {len(scores)} listings {same}), "
                     f"so there is nothing to choose on carbon. Provider filter: {json.dumps(best.provider_preference())}")
    elif tie["defeated_by"]:
        lines.append(
            f"First-listed endpoint is not the carbon winner under this sort: {', '.join(tie['defeated_by'][:4])} "
            f"is lower at model score P>={tie['threshold']:.2f}. Re-rank by carbon for a carbon recommendation."
        )
    elif tie["abstain"]:
        by_score = len(tie["tie_tags"]) - len(tie["load_ties"]) - len(tie["comparison_limits"])
        for tag, reasons in tie["comparison_limits"].items():
            lines.append(f"Cannot establish a lead over {tag}: {', '.join(reasons)}.")
        by_load = f" Moderate server load could reverse {len(tie['load_ties'])} more." if tie["load_ties"] else ""
        shown = ", ".join(tie["tie_tags"][:4]) + (f", +{len(tie['tie_tags']) - 4} more" if len(tie["tie_tags"]) > 4 else "")
        lines.append(
            f"Abstention: no confident carbon winner under current provider disclosure "
            f"({by_score}/{len(scores)} endpoints overlap at model score P>={tie['threshold']:.2f}; "
            f"min P={tie['min_prob_lower']:.2f}; tie-set: {shown}).{by_load} P is a model-based score, not a calibrated probability."
        )
        tie_pref = {"order": tie["tie_tags"], "allow_fallbacks": True}
        lines.append(f"Tie-set OpenRouter provider filter (note: allow_fallbacks=True may route outside tie-set on error): {json.dumps(tie_pref)}")
        highs = [s.carbon_g_high for s in scores if s.carbon_g_high is not None]
        # Only the lowest upper bound earns this label. Sorting by price or speed can list another endpoint first.
        label = ("Conservative upper-bound pick only" if highs and best.carbon_g_high == min(highs)
                 else "First-listed endpoint under this sort, not a carbon pick")
        lines.append(f"{label} (allow_fallbacks=False preserves strict attribution): {json.dumps(best.provider_preference())}")
    else:
        lines.append(f"Recommended OpenRouter provider filter (model score P>={tie['threshold']:.2f} lower attributed CO2e, "
                     f"not a calibrated probability; allow_fallbacks=False): {json.dumps(best.provider_preference())}")
    if check := tie["load_check"]:
        lines.append(f"Load check: {best.tag} loses its lead if its server uses more than {check['flip_ratio']:.2f}x the energy per token "
                     f"of the closest alternative because it is quieter. Our readings vary {check['moderate_spread']:.1f}x at moderate load "
                     f"and {check['widest_spread']}x from busy to quiet servers.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Quality-floored multi-model routing (Lever 1: gCO2e per resolved task)
# ----------------------------------------------------------------------------
DECISION_LEDGER_VERSION = "1.2"  # 1.1: per-record provenance; 1.2: per-side serving options (batch, speculative, sizes)


@dataclass
class ModelRouteScore:
    model: str
    endpoint: EndpointScore
    quality_score: float
    quality_source: str
    meets_quality_floor: bool
    carbon_g_per_resolved_low: float | None
    carbon_g_per_resolved_mid: float | None
    carbon_g_per_resolved_high: float | None
    cost_usd_per_resolved: float | None
    # Delta vs the baseline in attributed gCO2e per resolved task (energy, grid and quality all move it).
    physical_saved_g_vs_baseline: float | None = None
    physical_saved_pct_vs_baseline: float | None = None
    # Decomposition of that delta: energy per resolved task (physical) and the rest (grid/PUE attribution).
    energy_saved_wh_per_resolved_vs_baseline: float | None = None
    saving_decomposition: dict | None = None
    slo_feasible: bool = True
    slo_penalty: float = 0.0


def fetch_openrouter_benchmarks(host: str = "https://openrouter.ai", timeout: int = 30) -> dict:
    """Fetch OpenRouter /api/v1/benchmarks (Artificial Analysis via OpenRouter)."""
    if host.rstrip("/") != "https://openrouter.ai":
        raise ValueError("Authenticated benchmark requests require https://openrouter.ai")
    req = urllib.request.Request("https://openrouter.ai/api/v1/benchmarks",
                                 headers={"User-Agent": "grams-per-token/0.4"})
    key = tc.secret("openrouter-api-key", "OPENROUTER_API_KEY")
    if key:
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return {
        "attribution": "Source: Artificial Analysis (artificialanalysis.ai) via OpenRouter",
        "data": data,
    }


def cascade_estimate(
    small: ModelRouteScore,
    large: ModelRouteScore,
    *,
    verifier_tpr: float = 0.80,
    verifier_fpr: float = 0.20,
    verifier_carbon_g: float = 0.0,
) -> dict:
    """Estimate realistic noisy-verifier 2-stage cascade (small -> large on rejection)."""
    q1 = max(0.01, min(1.0, float(small.quality_score)))
    q2 = max(0.01, min(1.0, float(large.quality_score)))
    c1 = small.endpoint.carbon_g_mid or 0.0
    c2 = large.endpoint.carbon_g_mid or 0.0
    # Verifier accepts q1*tpr (true pass) + (1-q1)*fpr (false accept); remainder escalates.
    p_accept = q1 * verifier_tpr + (1.0 - q1) * verifier_fpr
    p_esc = max(0.0, min(1.0, 1.0 - p_accept))
    # Expected resolve rate under conservative conditional independence for escalated items.
    q_casc = min(1.0, q1 * verifier_tpr + (q1 * (1.0 - verifier_tpr) + (1.0 - q1) * (1.0 - verifier_fpr)) * q2)
    e_casc = c1 + verifier_carbon_g + p_esc * c2
    g_per_res = e_casc / max(q_casc, 0.01)
    best_single = min(
        small.carbon_g_per_resolved_mid or float("inf"),
        large.carbon_g_per_resolved_mid or float("inf"),
    )
    return {
        "stage1_model": small.model,
        "stage2_model": large.model,
        "verifier_tpr": verifier_tpr,
        "verifier_fpr": verifier_fpr,
        "escalation_rate": round(p_esc, 3),
        "expected_quality": round(q_casc, 3),
        "expected_carbon_g": round(e_casc, 6),
        "carbon_g_per_resolved": round(g_per_res, 6),
        "recommended": bool(g_per_res < best_single * 0.98 and q_casc >= max(q1, q2) - 0.02),
    }


def rank_models_by_quality(
    models: list[str],
    *,
    task: str = "coding",
    min_quality: float | None = None,
    quality_scores: dict[str, float] | None = None,
    endpoints_by_model: dict[str, list[dict]] | None = None,
    host: str = "https://openrouter.ai",
    at_iso: str | None = None,
    strategy: str = "high",
    pinned_only: bool = False,
    min_confidence: str | None = None,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    cached_tokens: int = 0,
    include_embodied: bool = False,
    serving_regime: str = "single_node",
    batch: int | None = None,
    current_provider: str | None = None,
    max_latency_ms: float | None = None,
    min_tps: float | None = None,
    min_uptime: float | None = None,
    speculative: str | None = None,
    baseline_model: str | None = None,
    current_model: str | None = None,
) -> dict:
    """Rank (model, provider) pairs by gCO2e per resolved task subject to a quality floor.

    Feasibility: a route must meet the quality floor and every SLO gate (latency, throughput,
    uptime). Only when no model-endpoint pair meets every gate does a minimum-violation fallback
    across all pairs apply, flagged as slo_fallback.

    Prompt cache: current_provider and cached_tokens describe a cache held by current_model.
    Any other model starts cold (different weights and tokenizer), so it is charged full prefill.
    """
    if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
        from . import advisor as _adv
    else:  # run from a checkout
        import advisor as _adv

    if task not in _adv.DEFAULT_MIN_QUALITY:
        raise ValueError(f"Unknown task {task!r}; expected one of {sorted(_adv.DEFAULT_MIN_QUALITY)}")
    q_floor = _adv.DEFAULT_MIN_QUALITY[task] if min_quality is None else float(min_quality)

    endpoints: dict[str, list[EndpointScore]] = {}
    q_lookup: dict[str, tuple[float, str]] = {}
    for m, spec in _adv.QUALITY_BENCHMARKS.items():
        if task in spec:
            q_lookup[m] = (float(spec[task]), f"{_adv.quality_evidence(m, task)}: {spec.get('source', 'vendored')}")
    if quality_scores:
        for m, q in quality_scores.items():
            qf = float(q)
            if not math.isfinite(qf) or qf < 0.0 or qf > 1.0:
                raise ValueError(f"Quality score for {m!r} must be a success probability in [0, 1], got {q!r}")
            q_lookup[tc.resolve_model_id(m)] = (qf, "user_eval")
    cur_canon = tc.resolve_model_id(current_model) if current_model else None

    hostname = urllib.parse.urlparse(host).hostname or ""
    data_region = HOST_DATA_REGION.get(hostname)

    routes: list[ModelRouteScore] = []
    skipped: list[str] = []
    for raw_m in models:
        canon = tc.resolve_model_id(raw_m)
        if canon in endpoints:
            skipped.append(f"{raw_m} (same model as one already listed)")
            continue
        if canon not in tc.MODELS:
            skipped.append(f"{raw_m} (not in open-weight catalog)")
            continue
        if canon not in q_lookup:
            skipped.append(f"{raw_m} (no {task} quality score; pass --quality-map)")
            continue
        q_val, q_src = q_lookup[canon]
        if q_val <= 0.0:
            skipped.append(f"{raw_m} (quality score 0: no expected solves)")
            continue
        if endpoints_by_model is not None:
            eps = endpoints_by_model.get(raw_m) or endpoints_by_model.get(canon) or []
        else:
            eps = fetch_endpoints(raw_m, host=host)
        if not eps:
            skipped.append(f"{raw_m} (no active endpoints)")
            continue
        ranked = rank_endpoints(
            eps, at_iso=at_iso, data_region=data_region, strategy=strategy,
            pinned_only=pinned_only, min_confidence=min_confidence, model=canon,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            # The incumbent's cache belongs to one model; a different model reads none of it.
            cached_tokens=(cached_tokens if (cur_canon is None or canon == cur_canon) else 0),
            include_embodied=include_embodied,
            rank_by="carbon", serving_regime=serving_regime, batch=batch,
            current_provider=(current_provider if (cur_canon is None or canon == cur_canon) else None),
            max_latency_ms=max_latency_ms,
            min_tps=min_tps, min_uptime=min_uptime, speculative=speculative,
        )
        if not ranked:
            skipped.append(f"{raw_m} (no endpoints passed filters)")
            continue
        best_ep = ranked[0]
        endpoints[canon] = ranked
        q_safe = q_val
        slo_pen = 0.0
        if not best_ep.feasible:
            _, _, slo_pen = _evaluate_feasibility(
                best_ep, max_latency_ms=max_latency_ms, min_tps=min_tps, min_uptime=min_uptime,
            )
        g_lo = (best_ep.carbon_g_low / q_safe) if best_ep.carbon_g_low is not None else None
        g_mid = (best_ep.carbon_g_mid / q_safe) if best_ep.carbon_g_mid is not None else None
        g_hi = (best_ep.carbon_g_high / q_safe) if best_ep.carbon_g_high is not None else None
        c_res = (best_ep.task_cost_usd / q_safe) if best_ep.task_cost_usd is not None else None
        routes.append(ModelRouteScore(
            model=canon,
            endpoint=best_ep,
            quality_score=q_val,
            quality_source=q_src,
            meets_quality_floor=(q_val >= q_floor),
            carbon_g_per_resolved_low=g_lo,
            carbon_g_per_resolved_mid=g_mid,
            carbon_g_per_resolved_high=g_hi,
            cost_usd_per_resolved=c_res,
            slo_feasible=best_ep.feasible,
            slo_penalty=slo_pen,
        ))

    if not routes:
        return {
            "task": task,
            "min_quality": q_floor,
            "strategy": strategy,
            "quality_fallback": False,
            "routes": [],
            "baseline_model": baseline_model,
            "baseline_source": None,
            "slo_fallback": False,
            "cascade": None,
            "skipped": skipped,
            "verdict": None,
        }

    def _metric(r: ModelRouteScore) -> float:
        if strategy == "low":
            return r.carbon_g_per_resolved_low if r.carbon_g_per_resolved_low is not None else float("inf")
        if strategy == "mid":
            return r.carbon_g_per_resolved_mid if r.carbon_g_per_resolved_mid is not None else float("inf")
        return r.carbon_g_per_resolved_high if r.carbon_g_per_resolved_high is not None else float("inf")

    # Feasibility is joint over every model-endpoint pair: quality floor AND all SLO gates.
    q_ok = [r for r in routes if r.meets_quality_floor]
    feasible = [r for r in q_ok if r.slo_feasible]
    slo_fallback = bool(q_ok) and not feasible
    quality_fallback = not q_ok
    if feasible:
        feasible.sort(key=lambda r: (_metric(r), r.model))
        rest = [r for r in routes if r not in feasible]
        rest.sort(key=lambda r: (not r.meets_quality_floor, round(r.slo_penalty, 6), -r.quality_score, _metric(r)))
        ordered = feasible + rest
    elif q_ok:
        # No pair meets every SLO gate: minimum violation first across all quality-feasible pairs.
        q_ok.sort(key=lambda r: (round(r.slo_penalty, 6), _metric(r), r.model))
        below = sorted([r for r in routes if not r.meets_quality_floor], key=lambda r: (-r.quality_score, _metric(r)))
        ordered = q_ok + below
    else:
        ordered = sorted(routes, key=lambda r: (-r.quality_score, _metric(r)))

    # Reference baseline: explicit --baseline-model (reported unavailable if it was not scored),
    # else the highest-carbon feasible candidate, labelled as such.
    ref: ModelRouteScore | None = None
    baseline_source: str | None = None
    if baseline_model:
        b_canon = tc.resolve_model_id(baseline_model)
        ref = next((r for r in ordered if r.model == b_canon), None)
        baseline_source = "user" if ref is not None else "unavailable"
    else:
        pool = feasible or q_ok or ordered
        ref = max(pool, key=lambda r: r.carbon_g_per_resolved_mid or 0.0)
        baseline_source = "highest_carbon_feasible"

    if ref and ref.carbon_g_per_resolved_mid and ref.carbon_g_per_resolved_mid > 0:
        ref_g = ref.carbon_g_per_resolved_mid
        ref_ep = ref.endpoint
        ref_wh = (ref_ep.energy_wh_mid / ref.quality_score) if ref_ep.energy_wh_mid is not None else None
        for r in ordered:
            if r.carbon_g_per_resolved_mid is not None:
                dg = ref_g - r.carbon_g_per_resolved_mid
                r.physical_saved_g_vs_baseline = round(dg, 6)
                r.physical_saved_pct_vs_baseline = round(dg / ref_g * 100.0, 1)
                wh = (r.endpoint.energy_wh_mid / r.quality_score) if r.endpoint.energy_wh_mid is not None else None
                if ref_wh is not None and wh is not None and ref_wh > 0:
                    # Split the gram delta: energy at the baseline's intensity, the rest is grid/PUE attribution.
                    g_per_wh_ref = ref_g / ref_wh
                    energy_part = (ref_wh - wh) * g_per_wh_ref
                    r.energy_saved_wh_per_resolved_vs_baseline = round(ref_wh - wh, 6)
                    r.saving_decomposition = {
                        "denominator": "per resolved task (attempt / quality score)",
                        "energy_g": round(energy_part, 6),
                        "grid_and_pue_g": round(dg - energy_part, 6),
                    }

    # Optional 2-stage cascade check: lowest-carbon model vs highest-quality model (when distinct).
    casc: dict | None = None
    if len(ordered) >= 2:
        lightest = min(ordered, key=lambda r: r.endpoint.carbon_g_mid or float("inf"))
        strongest = max(ordered, key=lambda r: (r.quality_score, -(r.endpoint.carbon_g_mid or 0.0)))
        if lightest.model != strongest.model and strongest.quality_score > lightest.quality_score:
            casc = cascade_estimate(lightest, strongest)

    return {
        "task": task,
        "min_quality": q_floor,
        "strategy": strategy,
        "quality_fallback": quality_fallback,
        "slo_fallback": slo_fallback,
        "baseline_source": baseline_source,
        "routes": ordered,
        "baseline_model": ref.model if ref else baseline_model,
        "cascade": casc,
        "skipped": skipped,
        "verdict": _route_verdict(ordered, endpoints, slo_fallback or quality_fallback),
    }


def format_quality_table(res: dict) -> str:
    routes: list[ModelRouteScore] = res.get("routes") or []
    if not routes:
        msg = "No models could be scored."
        if res.get("skipped"):
            msg += "\n  skipped: " + "; ".join(res["skipped"])
        return msg

    lines = [
        f"Quality-Floored Multi-Model Routing (task={res['task']}, min_quality={res['min_quality']:.2f}, strategy={res['strategy']})",
        f"{'MODEL':32s} {'TAG':22s} {'QUAL':6s} {'mg/call':10s} {'mg/solved':11s} {'vs BASE':9s} {'HW':12s} {'FLOOR'}",
        "-" * 112,
    ]
    for r in routes:
        ep = r.endpoint
        c_call = f"{ep.carbon_g_mid*1000:.1f}" if ep.carbon_g_mid is not None else "-"
        c_sol = f"{r.carbon_g_per_resolved_mid*1000:.1f}" if r.carbon_g_per_resolved_mid is not None else "-"
        vs_b = f"{-r.physical_saved_pct_vs_baseline:+.1f}%" if r.physical_saved_pct_vs_baseline is not None else "-"
        hw = f"{(ep.hardware_class or '-')[:8]} T{ep.energy_tier or '?'}"
        fl = ("PASS" if r.slo_feasible else "PASS, SLO miss") if r.meets_quality_floor else "below"
        lines.append(
            f"{r.model[:32]:32s} {ep.tag[:22]:22s} {r.quality_score:5.1%}  {c_call:10s} {c_sol:11s} {vs_b:9s} {hw:12s} {fl}"
        )

    best = routes[0]
    lines.append("")
    if res.get("quality_fallback"):
        lines.append(
            f"Quality fallback: no candidate cleared {res['min_quality']:.2f}; picking highest quality ({best.model}, {best.quality_score:.1%})."
        )
    else:
        if res.get("slo_fallback"):
            lines.append(
                f"SLO fallback: no model-endpoint pair met every latency/throughput/uptime gate; "
                f"showing the smallest violation first ({', '.join(best.endpoint.feasibility_violations)})."
            )
        vs_s = ""
        if res.get("baseline_source") == "unavailable":
            lines.append(f"Baseline {res['baseline_model']} was not scored (unknown, misspelled or filtered out); no saving is reported.")
        elif res.get("baseline_model") and res["baseline_model"] != best.model and best.physical_saved_pct_vs_baseline is not None:
            label = "chosen baseline" if res.get("baseline_source") == "user" else "highest-carbon feasible route"
            vs_s = f" ({best.physical_saved_pct_vs_baseline:.1f}% lower attributed gCO2e/resolved than {res['baseline_model']}, {label}"
            dec = best.saving_decomposition
            if dec:
                vs_s += f"; energy {dec['energy_g']*1000:+.1f} mg, grid/PUE {dec['grid_and_pue_g']*1000:+.1f} mg"
            vs_s += ")"
        verdict = res["verdict"]
        lines.append(f"{verdict['label']}: {best.model} via {best.endpoint.tag} ({best.quality_score:.1%} quality{vs_s}).")
        if others := verdict["cannot_separate"]:
            lines.append(f"Not a clear winner. Our data cannot separate it from {len(others)} other route{'s' if len(others) > 1 else ''}: "
                         + ", ".join(others[:3]) + (", ..." if len(others) > 3 else "") + ".")
    if close := res["verdict"]["providers_too_close"]:
        lines.append(f"We can't separate {best.endpoint.tag} from {len(close)} other provider{'s' if len(close) > 1 else ''} of this model: "
                     + ", ".join(t.split(" via ")[-1] for t in close[:3]) + (", ..." if len(close) > 3 else "") + ".")
    lines.append(f"Quality score from: {best.quality_source}.")
    lines.append(
        f"OpenRouter request target: {json.dumps({'model': best.model, 'provider': best.endpoint.provider_preference()})}"
    )
    casc = res.get("cascade")
    if casc:
        verdict = ("lower than either model alone, on middle estimates only" if casc["recommended"]
                   else "not recommended (single model wins)")
        lines.append(
            f"Cascade check ({casc['stage1_model']} -> {casc['stage2_model']}, noisy verifier TPR={casc['verifier_tpr']:.2f}/FPR={casc['verifier_fpr']:.2f}): "
            f"{casc['expected_quality']:.1%} est. quality, {casc['carbon_g_per_resolved']*1000:.1f} mg/solved ({casc['escalation_rate']*100:.0f}% escalated) -> {verdict}."
        )
    if res.get("skipped"):
        lines.append("Skipped: " + "; ".join(res["skipped"]))
    return "\n".join(lines)


def _route_verdict(routes: list[ModelRouteScore], endpoints: dict[str, list[EndpointScore]], fallback: bool) -> dict:
    """Is the first route clearly lower than every endpoint of the other models, and than its own other endpoints?

    label is "Winner" when it clears every rival model's endpoints, "Best guess" when it does not, and "Pick" when
    there was nothing to compare or no route met every limit.
    """
    best = routes[0]
    usable = [replace(r, endpoint=ep) for r in routes if r.meets_quality_floor and r.quality_score > 0
              for ep in endpoints[r.model] if ep.feasible and ep.carbon_g_mid is not None]
    mine = [r for r in usable if r.endpoint is best.endpoint]
    rivals = [r for r in usable if r.model != best.model]
    own = [r for r in usable if r.model == best.model and not same_listing(r.endpoint, best.endpoint)]
    out: dict = {"label": "Pick", "model": best.model, "endpoint": best.endpoint.tag, "cannot_separate": [], "providers_too_close": []}
    if fallback or not mine:
        return out
    for key, others in (("cannot_separate", rivals), ("providers_too_close", own)):
        if others:
            tie = _route_tie_set(mine + others)
            out[key] = [t for t in [*tie["defeated_by"], *tie["tie_tags"]] if t != tie["best_tag"]]
    if rivals:
        out["label"] = "Best guess" if out["cannot_separate"] else "Winner"
    return out


def _route_tie_set(routes: list[ModelRouteScore]) -> dict:
    """confidence_tie_set for whole routes: the same checks, on energy and carbon per solved task."""
    fields = [f"{unit}_{q}" for unit in ("it_wh", "energy_wh", "carbon_g") for q in ("low", "mid", "high")] + ["embodied_g"]
    scaled = []
    for r in routes:
        values = {f: getattr(r.endpoint, f) for f in fields}
        scaled.append(replace(r.endpoint, tag=f"{r.model} via {r.endpoint.tag}",
                              **{f: v / r.quality_score for f, v in values.items() if v is not None}))
    return confidence_tie_set(scaled)


# ----------------------------------------------------------------------------
# Decision ledger & historical settlement (Lever 6: prove real savings)
# ----------------------------------------------------------------------------
def _endpoint_snapshot(ep: EndpointScore, quality: float | None = None) -> dict:
    zones = list(dict.fromkeys(z["zone"] for z in ep.zones if z.get("zone")))
    return {
        "model": ep.model,
        "provider_name": ep.provider_name,
        "tag": ep.tag,
        "zones": zones,
        "requested_model": ep.requested_model,
        "hardware_class": ep.hardware_class,
        "quantization": ep.quantization,
        "pue_mid": ep.pue,
        "energy_wh_low": ep.energy_wh_low,
        "energy_wh_mid": ep.energy_wh_mid,
        "energy_wh_high": ep.energy_wh_high,
        "intensity_mid": ep.intensity_mid,
        "embodied_g": ep.embodied_g,
        "carbon_g_low": ep.carbon_g_low,
        "carbon_g_mid": ep.carbon_g_mid,
        "carbon_g_high": ep.carbon_g_high,
        "task_cost_usd": ep.task_cost_usd,
        "throughput_p50_tps": ep.throughput_p50_tps,
        "quality_score": quality,
        "serving_regime": ep.serving_regime,
        "batch_requested": ep.batch_requested,
        "speculative": ep.speculative,
        "total_b": ep.total_b,
        "active_b": ep.active_b,
    }


# Keys a 1.2 snapshot carries so settlement replays the serving assumptions that were scored.
_SERVING_KEYS = ("serving_regime", "batch_requested", "speculative", "total_b", "active_b")


def _serving_recorded(side: dict) -> bool:
    return all(k in side for k in _SERVING_KEYS)


@contextmanager
def _ledger_lock(path: Path):
    """Exclusive lock shared by every writer of one ledger (a sidecar .lock file).

    Appending a decision and rewriting the ledger to attach evidence both hold it, so an append
    cannot land between another writer's read and its replace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a+b") as fh:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _decompose_savings(chosen_wh: float, chosen_i: float, base_wh: float, base_i: float) -> dict:
    """Exact Laspeyres identity: E_b*I_b - E_c*I_c == (E_b - E_c)*I_b + E_c*(I_b - I_c).

    Separates physical load reduction (fewer Wh consumed, valued at baseline grid)
    from attributional grid shift (cleaner grid intensity on remaining Wh).
    """
    d_wh = base_wh - chosen_wh
    phys_g = d_wh * base_i / 1000.0
    attr_g = chosen_wh * (base_i - chosen_i) / 1000.0
    tot_g = (base_wh * base_i - chosen_wh * chosen_i) / 1000.0
    return {
        "physical_energy_saved_wh": round(d_wh, 6),
        "physical_carbon_saved_g": round(phys_g, 6),
        "attributional_grid_shift_g": round(attr_g, 6),
        "total_carbon_delta_g": round(tot_g, 6),
    }


def _side_divisor(side: dict, metric: str) -> float:
    """Per-resolved-task metric divides by the side's quality score; per-attempt divides by 1."""
    if metric == "per_resolved":
        q = side.get("quality_score")
        if q is None or q <= 0:
            return float("nan")
        return float(q)
    return 1.0


def log_decision(
    path: str | Path,
    chosen: EndpointScore,
    *,
    baseline: EndpointScore | None = None,
    baseline_dict: dict | None = None,
    at_iso: str | None = None,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    cached_tokens: int = 0,
    task: str | None = None,
    chosen_quality: float | None = None,
    baseline_quality: float | None = None,
    notes: list[str] | None = None,
    include_embodied: bool = False,
    metric: str | None = None,
    execution: dict | None = None,
    task_id: str | None = None,
    arm: str | None = None,
    batch: int | None = None,
) -> dict:
    """Append a routing decision to a JSONL ledger.

    A decision is a forecast. It becomes a realised claim only with execution evidence:
    pass `execution` with at least {"request_id", "success"}. Settlement also reads, when given:
      prompt_tokens, completion_tokens, cached_tokens: observed usage; energy is re-estimated from it.
        Report cached_tokens as 0 for a cold prompt; leave it out only when the provider did not say.
        An absent count is settled as uncached and also re-estimated with the cache assumed here.
      provider_name, tag, model: what actually served the call (a fallback), if not the chosen endpoint
      accepted: whether the result passed the task's acceptance check (defaults to success)
      metered_energy_wh: a measured energy reading for the call, with
        metered_scope: what the meter covers: "facility", "it" (servers) or "gpu" (accelerator boards)
        metered_attribution: "request" (the window held this request alone), "allocated" (the reading
          is already this request's share) or "shared_window" (overlapping requests; give metered_share,
          this request's fraction, or the reading is not used)
        metered_boundary, metered_source, metered_window_s: free-text description, meter and window
      A facility reading replaces the model; an IT reading is scaled by the modelled PUE and labelled
      partly modelled; a GPU reading, or one without scope or attribution, is kept as evidence only.
    task_id groups attempts (retries, fallbacks, failures) at one piece of work; arm labels a trial
    policy so arms can be compared per accepted result. batch is the batch requested at dispatch
    (None for the regime default), so settlement re-estimates under the same assumption.

    metric: 'per_resolved' (energy and carbon divided by each side's quality score, as
    multi-model routing ranks) or 'per_attempt'. Defaults to per_resolved when both
    quality scores are given. include_embodied records the accounting boundary that
    dispatch used, so settlement replays the same quantity.
    """
    ts = at_iso or datetime.now(timezone.utc).isoformat()
    chosen_snap = _endpoint_snapshot(chosen, quality=chosen_quality)
    if baseline is not None:
        base_snap = _endpoint_snapshot(baseline, quality=baseline_quality)
    elif baseline_dict is not None:
        base_snap = dict(baseline_dict)
    else:
        base_snap = dict(chosen_snap)
    if metric is None:
        metric = "per_resolved" if (chosen_quality is not None and baseline_quality is not None) else "per_attempt"
    if metric not in {"per_resolved", "per_attempt"}:
        raise ValueError(f"Unknown metric {metric!r}")

    settleable = chosen_snap.get("energy_wh_mid") is not None and base_snap.get("energy_wh_mid") is not None
    rec_notes = list(notes or [])
    rec: dict[str, Any] = {
        "ledger_version": DECISION_LEDGER_VERSION,
        "decision_id": uuid.uuid4().hex,
        "timestamp_utc": ts,
        "task": task,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "serving_regime": chosen.serving_regime,
        "batch": chosen.batch,
        "metric": metric,
        "include_embodied": bool(include_embodied),
        "settleable": settleable,
        "chosen": chosen_snap,
        "baseline": base_snap,
        "execution": dict(execution) if execution else None,
        "task_id": task_id,
        "arm": arm,
        "batch_requested": batch,
        "notes": rec_notes,
        "provenance": provenance.record(),
    }
    if metric == "per_resolved" and not all(
        0 < _side_divisor(side, metric) <= 1 for side in (chosen_snap, base_snap)
    ):
        raise ValueError("per_resolved requires quality scores in (0, 1] on both sides")
    if settleable:
        c_div = _side_divisor(chosen_snap, metric)
        b_div = _side_divisor(base_snap, metric)
        rec["dispatch_delta"] = _decompose_savings(
            float(chosen_snap["energy_wh_mid"]) / c_div, float(chosen_snap.get("intensity_mid") or 0.0),
            float(base_snap["energy_wh_mid"]) / b_div, float(base_snap.get("intensity_mid") or 0.0),
        )
    else:
        rec["dispatch_delta"] = None
        rec_notes.append("energy unavailable for one side: not settleable for carbon")
    p = Path(path)
    with _ledger_lock(p), p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return rec


EXECUTION_FIELDS = (
    "request_id", "success", "accepted", "prompt_tokens", "completion_tokens", "cached_tokens",
    "provider_name", "tag", "model", "metered_energy_wh", "metered_scope", "metered_attribution",
    "metered_share", "metered_boundary", "metered_source", "metered_window_s",
)


def execution_from_openrouter(resp: dict) -> dict:
    """Execution evidence from an OpenRouter chat completion response.

    The cached-token count is kept only when the response states it (0 included), so settlement can
    tell a cold prompt from one the provider did not report.
    """
    usage = resp.get("usage") or {}
    choices = resp.get("choices") or []
    finish = (choices[0].get("finish_reason") if choices else None) or ""
    ex: dict = {
        "request_id": resp.get("id"),
        "success": bool(choices) and not resp.get("error") and finish != "error",
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "provider_name": resp.get("provider"),
        "model": resp.get("model"),
    }
    details = usage.get("prompt_tokens_details") or {}
    if details.get("cached_tokens") is not None:
        ex["cached_tokens"] = details["cached_tokens"]
    return {k: v for k, v in ex.items() if v is not None}


def attach_execution(path: str | Path, execution: dict, *, decision_id: str | None = None) -> dict:
    """Attach execution evidence to a logged decision and rewrite the ledger atomically.

    decision_id picks the record; without it, the last record. A record that already holds execution
    evidence is never overwritten: evidence for a different request_id is appended as a new attempt (a
    copy of the decision with a fresh decision_id and attempt_of), so retries and fallbacks all count
    toward the task. Delivering the same evidence again for a request already attached to that
    decision changes nothing and returns the existing record; different evidence under the same
    request_id is refused. The read and the rewrite hold the ledger lock, as log_decision's append does.
    Returns the record written (or the existing one).
    """
    unknown = sorted(set(execution) - set(EXECUTION_FIELDS))
    if unknown:
        raise ValueError(f"Unknown execution fields {unknown}; expected some of {list(EXECUTION_FIELDS)}")
    if "request_id" not in execution or "success" not in execution:
        raise ValueError("execution evidence needs at least request_id and success")
    p = Path(path)
    with _ledger_lock(p):
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recs = [json.loads(ln) for ln in lines]
        if not recs:
            raise ValueError(f"No decisions in {p}")
        if decision_id is None:
            idx = len(recs) - 1
        else:
            hits = [i for i, r in enumerate(recs) if r.get("decision_id") == decision_id]
            if not hits:
                raise ValueError(f"No decision {decision_id!r} in {p}")
            idx = hits[0]
        target = recs[idx]
        root = target.get("attempt_of") or target.get("decision_id")
        rid = str(execution["request_id"])
        for r in recs:
            ex = r.get("execution") or {}
            if (r.get("attempt_of") or r.get("decision_id")) == root and str(ex.get("request_id")) == rid:
                if ex == dict(execution):
                    return r
                raise ValueError(f"Request {rid!r} is already attached to decision {root!r} with different "
                                 "evidence; a retry or fallback needs its own request_id")
        if target.get("execution"):
            new = {**target, "decision_id": uuid.uuid4().hex, "attempt_of": root,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "execution": dict(execution)}
            recs.append(new)
            out = new
        else:
            target["execution"] = dict(execution)
            out = target
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    return out


def dispatch_decision(chosen: EndpointScore, prompt: str, *, max_tokens: int,
                      client=None) -> tuple[dict, dict]:
    """Send one prompt to the chosen endpoint only (no fallbacks) and return (response, execution).

    This is a paid OpenRouter call made with the caller's key.
    """
    client = client or tc.CarbonOpenRouter()
    hw = chosen.hardware_class
    try:
        resp, _fp = client.chat(
            chosen.requested_model or chosen.model, [{"role": "user", "content": prompt}],
            max_tokens=max_tokens, provider=chosen.provider_preference(),
            serving_regime=chosen.serving_regime, batch=chosen.batch_requested,
            total_b=chosen.total_b, active_b=chosen.active_b, speculative=chosen.speculative,
            quantization=chosen.quantization,
            hardware=hw if hw in tc.PROVIDER_HARDWARE["hardware"] else None,
        )
    except tc.FootprintError as err:
        # The paid request succeeded. Preserve the response and log its usage exactly once.
        resp = err.response
        print("Request completed but the post-call footprint was unavailable.", file=sys.stderr)
    ex = execution_from_openrouter(resp)
    ex.setdefault("tag", chosen.tag)
    return resp, ex


def _settle_side_intensity(side: dict, at_iso: str | None, *, live_grid: bool) -> tuple[float, int, int]:
    """Grid intensity for a logged side at its decision time: (mean over unique zones, live, attempted).

    Zones are de-duplicated (older ledgers stored resolved aliases twice). Zones without data stay
    in the attempted count, so coverage is successes over attempts.
    """
    zones = list(dict.fromkeys(side.get("zones") or []))
    prov = side.get("provider_name")
    btm_spec = tc.provider_btm_spec(prov)
    mids: dict[str, float] = {}
    live: set[str] = set()
    attempted: set[str] = set()
    for z in zones:
        if live_grid:
            g = tc.grid_intensity(z, at_iso)
        else:
            try:
                rz = grid.resolve_zone(z)
            except KeyError:
                rz = z
            ann = tc.ANNUAL_INTENSITY.get(rz)
            g = (
                {"zone": rz, "carbonIntensity": float(ann["intensity"]), "basis": ann["basis"],
                 "source": f"fallback-{ann['source']}-{ann['year']}"}
                if ann else {"zone": rz, "carbonIntensity": None, "basis": None, "source": "fallback-missing"}
            )
        key = g.get("zone") or z
        attempted.add(key)
        if g.get("carbonIntensity") is None or key in mids:
            continue
        if not str(g.get("source") or "").startswith("fallback"):
            live.add(key)
        _, mid_i, _ = tc.blend_zone_intensity(g, btm_spec, at_iso)
        mids[key] = mid_i
    if not mids:
        return float(side.get("intensity_mid") or 0.0), 0, len(attempted)
    zw = tc.zone_weights(list(attempted), prov)
    mid_val, _ = tc.weighted_zone_mean(list(mids.keys()), list(mids.values()), zw)
    return mid_val, len(live), len(attempted)


def _cache_reported(ex: dict) -> bool:
    """Whether execution evidence states a cached-token count (zero included)."""
    v = ex.get("cached_tokens")
    if v is None or v == "":
        return False
    try:
        int(v)
    except (TypeError, ValueError):
        return False
    return True


def _observed_usage(ex: dict) -> tuple[int, int, int] | None:
    """(prompt, completion, cached) tokens from execution evidence, or None when not reported.

    A missing cached count is read as zero here; callers check _cache_reported to tell an observed
    cold prompt from an unknown one.
    """
    p_tok, o_tok = ex.get("prompt_tokens"), ex.get("completion_tokens")
    if p_tok is None or o_tok is None:
        return None
    try:
        p_i, o_i = int(p_tok), int(o_tok)
        c_i = int(ex.get("cached_tokens") or 0)
    except (TypeError, ValueError):
        return None
    if p_i < 0 or o_i < 0:
        return None
    return p_i, o_i, max(0, min(c_i, p_i))


def _reestimate_side(side: dict, rec: dict, usage: tuple[int, int, int], *,
                     provider: str | None = None, tag: str | None = None,
                     model: str | None = None) -> dict | None:
    """A copy of a logged side with its energy re-estimated for observed usage.

    provider/tag/model, when they differ from the logged side, describe what actually served
    the call (a fallback): its zones, PUE and hardware are looked up afresh. Otherwise the logged
    zones and PUE are kept, so the same tokens reproduce the dispatch figure. The side's recorded
    serving options (regime, requested batch, speculative mode, supplied sizes) are replayed; a
    speculative mode applies only on the same endpoint and supplied sizes only to the same model.
    Sides logged before ledger 1.2 fall back to the record-level regime and batch without speculation.
    None when the model size is unknown.
    """
    p_tok, o_tok, c_tok = usage
    if p_tok == o_tok == 0:
        return {**side, "energy_wh_mid": 0.0, "embodied_g": 0.0}
    prov = provider or side.get("provider_name") or ""
    same_provider = prov == side.get("provider_name") and (tag is None or tag == side.get("tag"))
    tag_v = (side.get("tag") if same_provider else tag) or prov.lower().replace(" ", "-")
    mdl = model or side.get("model")
    resolved = tc.resolve_model_id(mdl) if mdl else None
    ep_q = tc.known_precision(side.get("quantization")) if same_provider else None
    same_model = resolved == side.get("model")
    if _serving_recorded(side):
        regime, batch_req = side["serving_regime"] or "single_node", side["batch_requested"]
        spec = side["speculative"] if same_provider else None
        tot_b, act_b = (side["total_b"], side["active_b"]) if same_model else (None, None)
    else:
        regime, batch_req = rec.get("serving_regime") or "single_node", rec.get("batch_requested")
        spec = tot_b = act_b = None
    core = _model_it_estimate(
        resolved, prov, ep_q, tc._quant_from_tag(tag_v), max(0, p_tok - c_tok), c_tok, o_tok,
        total_b=tot_b, active_b=act_b, serving_regime=regime, batch=batch_req, speculative=spec,
        streamed_tps=side.get("throughput_p50_tps") if same_provider else None,
    )
    if core is None:
        return None
    out = dict(side)
    if same_provider and side.get("pue_mid") is not None:
        pue_mid = float(side["pue_mid"])
    else:
        hit = tc.provider_zones(prov, tag_v, None, rec.get("timestamp_utc"))
        zones = hit[0] if hit else list(tc.DEFAULT_CANDIDATES)
        (_, pue_mid, _), _ = tc.provider_pue_band(prov, zones=zones)
        out.update({"zones": list(dict.fromkeys(zones)), "pue_mid": pue_mid, "intensity_mid": None,
                    "quantization": None})
    est = core["est"]
    out.update({
        "provider_name": prov, "tag": tag_v, "model": resolved,
        "hardware_class": est["hardware_class"],
        "energy_wh_mid": pue_mid * est["it_wh_mid"],
        "embodied_g": est["embodied_g_mid"],
    })
    return out


_METER_SCOPES = ("facility", "it", "gpu")
_METER_ATTRIBUTIONS = ("request", "allocated", "shared_window")


def _meter_reading(ex: dict, pue_mid: float | None) -> dict | None:
    """How a metered reading in execution evidence may be used, or None when there is none.

    Returns the reading and its labels, plus wh (energy to charge at the facility boundary) and
    basis when it can replace the model, or reason when it cannot.
    """
    raw = ex.get("metered_energy_wh")
    if raw is None:
        return None
    scope = str(ex.get("metered_scope") or "").strip().lower() or None
    attribution = str(ex.get("metered_attribution") or "").strip().lower() or None
    m = {"reading_wh": None, "scope": scope, "attribution": attribution,
         "boundary": ex.get("metered_boundary"), "source": ex.get("metered_source"),
         "window_s": ex.get("metered_window_s"), "share": ex.get("metered_share"),
         "used": False, "wh": None, "basis": None, "reason": None}
    try:
        reading = float(raw)
    except (TypeError, ValueError):
        m["reason"] = "not_a_number"
        return m
    if not math.isfinite(reading) or reading < 0:
        m["reason"] = "not_a_number"
        return m
    m["reading_wh"] = reading
    if scope not in _METER_SCOPES:
        m["reason"] = "no_scope"
        return m
    if attribution not in _METER_ATTRIBUTIONS:
        m["reason"] = "no_attribution"
        return m
    wh = reading
    if attribution == "shared_window":
        raw_share = ex.get("metered_share")
        if raw_share is None or isinstance(raw_share, bool):
            m["reason"] = "shared_window_unallocated"
            return m
        try:
            share = float(raw_share)
        except (TypeError, ValueError):
            m["reason"] = "shared_window_unallocated"
            return m
        if not 0.0 < share <= 1.0:
            m["reason"] = "shared_window_unallocated"
            return m
        wh = reading * share
    if scope == "gpu":
        # Board power leaves out CPU, memory, networking, cooling and power conversion. It stays
        # evidence for the GPU term of the model, not a substitute for facility energy.
        m["reason"] = "gpu_only"
        return m
    if scope == "it":
        if pue_mid is None:
            m["reason"] = "no_pue"
            return m
        m.update({"used": True, "wh": wh * float(pue_mid), "basis": "metered_it"})
        return m
    m.update({"used": True, "wh": wh, "basis": "metered"})
    return m


_METER_REASONS = {
    "not_a_number": "reading is not a non-negative number",
    "no_scope": "metered_scope missing (facility, it or gpu)",
    "no_attribution": "metered_attribution missing (request, allocated or shared_window)",
    "shared_window_unallocated": "shared window without this request's metered_share",
    "gpu_only": "GPU board reading, not facility energy",
    "no_pue": "IT reading but no PUE for the serving provider",
}


def _iso_week(ts: str | None) -> str:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return "unknown"
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def _outcome_summary(tasks: list[dict]) -> dict:
    """Energy and carbon per accepted result for a set of tasks (all attempts counted).

    A task is accepted only when one of its attempts passed the task's own check (accepted=True). A task
    with no recorded check has unknown acceptance: it counts in the totals but not in the per-result
    figures, which are over observed tasks only. API success is reported beside it, never as acceptance.
    """
    n = len(tasks)
    obs = [t for t in tasks if t.get("acceptance_observed", True)]
    unobs = [t for t in tasks if not t.get("acceptance_observed", True)]
    n_acc = sum(1 for t in obs if t["accepted"])
    n_att = sum(t["attempts"] for t in tasks)
    wh = sum(t["wh"] for t in tasks)
    g = sum(t["g"] for t in tasks)
    wh_obs = sum(t["wh"] for t in obs)
    g_obs = sum(t["g"] for t in obs)
    return {
        "n_tasks": n,
        "n_accepted": n_acc,
        "n_acceptance_observed": len(obs),
        "acceptance_rate": round(n_acc / len(obs), 4) if obs else None,
        "n_acceptance_unobserved": len(unobs),
        "n_unobserved_api_success": sum(1 for t in unobs if t.get("api_success")),
        "attempts_per_task": round(n_att / n, 3) if n else None,
        "total_wh": round(wh, 6),
        "total_g": round(g, 6),
        "wh_per_accepted": round(wh_obs / n_acc, 6) if n_acc else None,
        "g_per_accepted": round(g_obs / n_acc, 6) if n_acc else None,
    }


def settle_decisions(path: str | Path, *, live_grid: bool = True) -> dict:
    """Replay a decision ledger against the grid at each decision's time.

    Each record is replayed in the metric and boundary it was dispatched with (per resolved task or
    per attempt; operational only or plus embodied). Records without an energy estimate are not
    settled. Without execution evidence the result is a replay of forecast savings, not a realised
    saving: realised claims need a dispatched request with a success flag.

    Where execution evidence reports observed tokens, the chosen side's energy is re-estimated from
    them and from the provider that actually served the call; the baseline is re-estimated for the
    same tokens as a counterfactual. A metered reading replaces the model for the chosen side only
    when its scope and attribution allow it (see log_decision). Each figure carries its basis:
    metered, metered_it (IT reading x modelled PUE), modelled_observed or modelled_forecast.

    Dispatched records (those with a request_id) are also grouped into tasks by (arm, task_id):
    every attempt counts toward a task's energy, and a task is accepted when any attempt passed its
    acceptance check. The same task_id in two arms is two tasks, one per arm, and the arms are also
    compared on the tasks they share. Outcomes are reported per accepted result, overall, per trial
    arm and per ISO week, so growth in total use stays visible next to per-result efficiency. The
    baseline per accepted result is taken over the same checked tasks as the chosen side. The same
    request attached twice to one decision (older ledgers allowed it) is counted once.

    The baseline is always modelled: a meter reading covers only the chosen request. Each side's
    evidence basis is reported, and a comparison is called measured only when both sides are.
    """
    p = Path(path)
    entries: list[dict] = []
    seen_evidence: set[tuple[str, str]] = set()
    n_duplicate_evidence = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        e = json.loads(s)
        rid = (e.get("execution") or {}).get("request_id")
        if rid:
            key = (str(e.get("attempt_of") or e.get("decision_id")), str(rid))
            if key in seen_evidence:
                n_duplicate_evidence += 1
                continue
            seen_evidence.add(key)
        entries.append(e)

    disp_c_g = disp_b_g = 0.0
    set_c_g = set_b_g = 0.0
    set_phys_g = set_attr_g = set_phys_wh = set_emb_g = 0.0
    live_z = att_z = 0
    settled_live_decisions = 0
    n_unsettleable = 0
    n_executed = n_settled = 0
    rows: list[dict] = []
    basis_wh = {"metered": 0.0, "metered_it": 0.0, "modelled_observed": 0.0, "modelled_forecast": 0.0}
    base_basis_wh = {"modelled_observed": 0.0, "modelled_forecast": 0.0}
    n_serving_unrecorded = 0
    meter_unused: dict[str, int] = {}
    # Attempts with observed prompt and completion tokens but no cached count: settled as uncached,
    # and re-estimated again with the cache the dispatcher assumed, to show what the gap could change.
    cache_unk = {"n": 0, "chosen_wh_uncached": 0.0, "chosen_wh_dispatch_cache": 0.0,
                 "n_with_dispatch_cache": 0, "n_saving_sign_changes": 0}
    tasks: dict[tuple[str, str], dict] = {}
    weeks: dict[str, dict] = {}
    boundaries: set[str] = set()

    for idx, rec in enumerate(entries):
        ts = rec.get("timestamp_utc")
        chosen = rec["chosen"]
        base = rec["baseline"]
        if chosen.get("energy_wh_mid") is None or base.get("energy_wh_mid") is None:
            n_unsettleable += 1
            continue
        metric = rec.get("metric") or "per_attempt"
        c_div = _side_divisor(chosen, metric)
        b_div = _side_divisor(base, metric)
        if not (c_div > 0 and b_div > 0):
            n_unsettleable += 1
            continue
        n_settled += 1
        ex = rec.get("execution") or {}
        dispatched = bool(ex.get("request_id"))
        executed = dispatched and ex.get("success") is True
        n_executed += int(executed)
        with_emb = bool(rec.get("include_embodied"))

        # Energy: re-estimated from observed usage and the serving endpoint where reported.
        served, base_s = chosen, base
        basis = "modelled_forecast"
        row_notes: list[str] = []
        serving_recorded = _serving_recorded(chosen) and _serving_recorded(base)
        usage = _observed_usage(ex) if dispatched else None
        cache_status = None
        cache_alt = None
        if usage is not None:
            re_c = _reestimate_side(chosen, rec, usage, provider=ex.get("provider_name"),
                                    tag=ex.get("tag"), model=ex.get("model"))
            re_b = _reestimate_side(base, rec, usage)
            if re_c is not None and re_b is not None:
                served, base_s = re_c, re_b
                basis = "modelled_observed"
                cache_status = "observed" if _cache_reported(ex) else "not_reported"
                if not serving_recorded:
                    n_serving_unrecorded += 1
                    row_notes.append("serving options not recorded (ledger before 1.2); re-estimated "
                                     "without speculative decoding or supplied model sizes")
            else:
                row_notes.append("model size unknown for observed usage; forecast energy kept")
        if cache_status == "not_reported" and usage is not None and re_c is not None and re_b is not None:
            cache_unk["n"] += 1
            row_notes.append("cached tokens not reported; settled as uncached")
            assumed = max(0, min(int(rec.get("cached_tokens") or 0), usage[0]))
            if assumed > 0:
                warm = (usage[0], usage[1], assumed)
                w_c = _reestimate_side(chosen, rec, warm, provider=ex.get("provider_name"),
                                       tag=ex.get("tag"), model=ex.get("model"))
                w_b = _reestimate_side(base, rec, warm)
                if w_c is not None and w_b is not None:
                    cold_save = float(re_b["energy_wh_mid"]) - float(re_c["energy_wh_mid"])
                    warm_save = float(w_b["energy_wh_mid"]) - float(w_c["energy_wh_mid"])
                    flips = (cold_save > 0) != (warm_save > 0)
                    cache_alt = {"cached_tokens": assumed,
                                 "chosen_wh": round(float(w_c["energy_wh_mid"]), 6),
                                 "baseline_wh": round(float(w_b["energy_wh_mid"]), 6),
                                 "saving_sign_changes": flips}
        c_wh_call = float(served["energy_wh_mid"])
        meter = _meter_reading(ex, served.get("pue_mid")) if dispatched else None
        if meter is not None:
            if meter["used"]:
                c_wh_call = meter["wh"]
                basis = meter["basis"]
                boundaries.add(meter["scope"] + (f": {meter['boundary']}" if meter["boundary"] else ""))
            else:
                meter_unused[meter["reason"]] = meter_unused.get(meter["reason"], 0) + 1
                row_notes.append(f"meter reading not used: {_METER_REASONS[meter['reason']]}")
        b_wh_call = float(base_s["energy_wh_mid"])
        base_basis = "modelled_observed" if base_s is not base else "modelled_forecast"

        c_wh = c_wh_call / c_div
        b_wh = b_wh_call / b_div
        c_emb_call = float(served.get("embodied_g") or 0.0) if with_emb else 0.0
        b_emb_call = float(base_s.get("embodied_g") or 0.0) if with_emb else 0.0
        c_emb = c_emb_call / c_div
        b_emb = b_emb_call / b_div
        c_disp_wh = float(chosen["energy_wh_mid"]) / c_div
        b_disp_wh = float(base["energy_wh_mid"]) / b_div
        c_disp_emb = (float(chosen.get("embodied_g") or 0.0) / c_div) if with_emb else 0.0
        b_disp_emb = (float(base.get("embodied_g") or 0.0) / b_div) if with_emb else 0.0
        c_disp_i = float(chosen.get("intensity_mid") or 0.0)
        b_disp_i = float(base.get("intensity_mid") or 0.0)

        c_set_i, c_live, c_att = _settle_side_intensity(served, ts, live_grid=live_grid)
        b_set_i, b_live, b_att = _settle_side_intensity(base_s, ts, live_grid=live_grid)
        live_z += c_live + b_live
        att_z += c_att + b_att
        if c_live > 0 or b_live > 0:
            settled_live_decisions += 1

        dc_g = c_disp_wh * c_disp_i / 1000.0 + c_disp_emb
        db_g = b_disp_wh * b_disp_i / 1000.0 + b_disp_emb
        sc_g = c_wh * c_set_i / 1000.0 + c_emb
        sb_g = b_wh * b_set_i / 1000.0 + b_emb
        dec = _decompose_savings(c_wh, c_set_i, b_wh, b_set_i)
        dec["embodied_g"] = round(b_emb - c_emb, 6)

        disp_c_g += dc_g
        disp_b_g += db_g
        set_c_g += sc_g
        set_b_g += sb_g
        set_phys_g += dec["physical_carbon_saved_g"]
        set_attr_g += dec["attributional_grid_shift_g"]
        set_phys_wh += dec["physical_energy_saved_wh"]
        set_emb_g += dec["embodied_g"]

        # Per attempt, undivided by quality: outcomes use observed acceptance instead.
        att_g = c_wh_call * c_set_i / 1000.0 + c_emb_call
        base_att_g = b_wh_call * b_set_i / 1000.0 + b_emb_call
        accepted = None
        task_id = None
        if dispatched:
            acc = ex.get("accepted")
            # Only the task's own check counts as acceptance; an API success alone leaves it unknown.
            accepted = (acc is True) if acc is not None else None
            task_id = str(rec.get("task_id") or ex.get("task_id") or ex.get("request_id"))
            basis_wh[basis] += c_wh_call
            base_basis_wh[base_basis] += b_wh_call
            if cache_status == "not_reported":
                cache_unk["chosen_wh_uncached"] += c_wh_call
                if cache_alt is not None:
                    cache_unk["n_with_dispatch_cache"] += 1
                    cache_unk["n_saving_sign_changes"] += int(cache_alt["saving_sign_changes"])
                    # A meter reading, if used, already replaced the model; keep it on both sides.
                    cache_unk["chosen_wh_dispatch_cache"] += (
                        c_wh_call if basis in ("metered", "metered_it") else cache_alt["chosen_wh"])
                else:
                    cache_unk["chosen_wh_dispatch_cache"] += c_wh_call
            t = tasks.setdefault((str(rec.get("arm")), task_id), {
                "task_id": task_id, "arm": rec.get("arm"), "first_ts": ts, "attempts": 0,
                "accepted": False, "acceptance_observed": False, "api_success": False, "wh": 0.0, "g": 0.0,
                "baseline_wh": b_wh_call, "baseline_g": base_att_g, "week": _iso_week(ts),
            })
            t["acceptance_observed"] = t["acceptance_observed"] or acc is not None
            if ts and t["first_ts"] and str(ts) < str(t["first_ts"]):
                t.update({"first_ts": ts, "baseline_wh": b_wh_call, "baseline_g": base_att_g, "week": _iso_week(ts)})
            t["attempts"] += 1
            t["accepted"] = t["accepted"] or accepted is True
            t["api_success"] = t["api_success"] or ex.get("success") is True
            t["wh"] += c_wh_call
            t["g"] += att_g
            wk = weeks.setdefault(_iso_week(ts), {"attempts": 0, "accepted": 0, "wh": 0.0, "g": 0.0,
                                                  "metered_wh": 0.0})
            wk["attempts"] += 1
            wk["accepted"] += int(accepted is True)
            wk["wh"] += c_wh_call
            wk["g"] += att_g
            if basis in ("metered", "metered_it"):
                wk["metered_wh"] += c_wh_call

        rows.append({
            "timestamp_utc": ts,
            "metric": metric,
            "include_embodied": with_emb,
            "executed": executed,
            "dispatched": dispatched,
            "accepted": accepted,
            "task_id": task_id,
            "arm": rec.get("arm"),
            "energy_basis": basis,
            "baseline_energy_basis": base_basis,
            "cache_tokens": cache_status,
            "cache_alternative": cache_alt,
            "meter": meter,
            "chosen_model": chosen.get("model"),
            "chosen_tag": chosen.get("tag"),
            "served_model": served.get("model"),
            "served_tag": served.get("tag"),
            "baseline_model": base.get("model"),
            "baseline_tag": base.get("tag"),
            "dispatch_chosen_wh": round(c_disp_wh, 6),
            "settled_chosen_wh": round(c_wh, 6),
            "dispatch_chosen_g": round(dc_g, 6),
            "settled_chosen_g": round(sc_g, 6),
            "settled_baseline_g": round(sb_g, 6),
            "attempt_wh": round(c_wh_call, 6),
            "attempt_g": round(att_g, 6),
            "settled_delta": dec,
            "live_zones": c_live + b_live,
            "attempted_zones": c_att + b_att,
            "notes": row_notes,
        })

    drift_g = set_c_g - disp_c_g
    drift_pct = (drift_g / disp_c_g * 100.0) if disp_c_g > 0 else 0.0
    phys_pct = (set_phys_g / set_b_g * 100.0) if set_b_g > 0 else 0.0
    attr_pct = (set_attr_g / set_b_g * 100.0) if set_b_g > 0 else 0.0
    tot_saved_g = set_b_g - set_c_g
    if n_settled and n_executed == n_settled:
        claim_basis = "realised"
    elif n_executed:
        claim_basis = "mixed"
    else:
        claim_basis = "forecast_replay"

    task_list = sorted(tasks.values(), key=lambda t: (str(t["first_ts"]), t["task_id"], str(t["arm"])))
    outcomes = None
    if task_list:
        outcomes = _outcome_summary(task_list)
        # Counterfactual baseline: one attempt per task, every task accepted. This flatters the
        # baseline, so the saving it implies is conservative; a measured baseline arm replaces it.
        # It covers the same checked tasks as the chosen side's per-result figure, never tasks whose
        # acceptance is unknown, so a difference in tasks cannot pass for a saving.
        obs_t = [t for t in task_list if t["acceptance_observed"]]
        n_acc = sum(1 for t in obs_t if t["accepted"])
        outcomes["baseline_n_tasks"] = len(obs_t)
        outcomes["baseline_basis"] = "counterfactual: one attempt per task, all accepted, over the checked tasks"
        if obs_t:
            bl_wh = sum(t["baseline_wh"] for t in obs_t) / len(obs_t)
            bl_g = sum(t["baseline_g"] for t in obs_t) / len(obs_t)
            outcomes["baseline_wh_per_accepted"] = round(bl_wh, 6)
            outcomes["baseline_g_per_accepted"] = round(bl_g, 6)
        else:
            bl_wh = bl_g = None
            outcomes["baseline_wh_per_accepted"] = outcomes["baseline_g_per_accepted"] = None
        if n_acc and bl_wh:
            c_wh_acc = sum(t["wh"] for t in obs_t) / n_acc  # unrounded, so the percentage is too
            outcomes["wh_saved_per_accepted_pct"] = round((bl_wh - c_wh_acc) / bl_wh * 100.0, 2)
        else:
            outcomes["wh_saved_per_accepted_pct"] = None
    arms: dict[str, dict] = {}
    for a in sorted({t["arm"] for t in task_list if t["arm"] is not None}):
        arms[a] = _outcome_summary([t for t in task_list if t["arm"] == a])
    # Paired comparison: the same tasks in every arm, so a difference is not a difference in tasks.
    paired = None
    if len(arms) >= 2:
        ids = [{t["task_id"] for t in task_list if t["arm"] == a} for a in arms]
        common = set.intersection(*ids)
        paired = {
            "n_tasks": len(common),
            "arms": {a: _outcome_summary([t for t in task_list if t["arm"] == a and t["task_id"] in common])
                     for a in arms} if common else {},
        }
    weekly = [
        {"week": k, "attempts": v["attempts"], "accepted": v["accepted"],
         "wh": round(v["wh"], 6), "g": round(v["g"], 6),
         "metered_share": round(v["metered_wh"] / v["wh"], 4) if v["wh"] > 0 else 0.0}
        for k, v in sorted(weeks.items())
    ]
    dispatched_wh = sum(basis_wh.values())
    base_wh_total = sum(base_basis_wh.values())
    metered_c = basis_wh["metered"] + basis_wh["metered_it"]
    # The baseline has no meter, so no comparison here is measured on both arms.
    if not dispatched_wh:
        comparison_basis = "forecast"
    elif metered_c >= dispatched_wh:
        comparison_basis = "metered_chosen_vs_modelled_baseline"
    elif metered_c > 0:
        comparison_basis = "partly_metered_chosen_vs_modelled_baseline"
    else:
        comparison_basis = "modelled_both"
    energy_basis = {
        "comparison": comparison_basis,
        "wh": {k: round(v, 6) for k, v in basis_wh.items()},
        "share": {k: (round(v / dispatched_wh, 4) if dispatched_wh > 0 else 0.0) for k, v in basis_wh.items()},
        "baseline_wh": {k: round(v, 6) for k, v in base_basis_wh.items()},
        "baseline_share": {k: (round(v / base_wh_total, 4) if base_wh_total > 0 else 0.0)
                           for k, v in base_basis_wh.items()},
        "n_serving_options_unrecorded": n_serving_unrecorded,
        "metered_boundaries": sorted(boundaries),
        "meter_readings_unused": dict(sorted(meter_unused.items())),
        "cache_not_reported": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in cache_unk.items()},
    }
    now_prov = provenance.record()
    changed_files: set[str] = set()
    n_inputs_changed = n_no_prov = 0
    for e in entries:
        if not e.get("provenance"):
            n_no_prov += 1
            continue
        ch = provenance.changed_inputs(e["provenance"], now_prov)
        if ch or e["provenance"].get("estimator_version") != now_prov["estimator_version"]:
            n_inputs_changed += 1
            changed_files.update(ch)
    inputs_since_dispatch = {
        "n_changed": n_inputs_changed,
        "n_without_provenance": n_no_prov,
        "changed_files": sorted(changed_files),
        "estimator_version": now_prov["estimator_version"],
        "code": now_prov["code"],
    }
    return {
        "ledger_path": str(p),
        "n_decisions": len(entries),
        "n_duplicate_evidence": n_duplicate_evidence,
        "inputs_since_dispatch": inputs_since_dispatch,
        "n_settled": n_settled,
        "n_unsettleable": n_unsettleable,
        "n_executed": n_executed,
        "n_dispatched": sum(1 for r in rows if r["dispatched"]),
        "claim_basis": claim_basis,
        "n_settled_live": settled_live_decisions,
        "live_zones": live_z,
        "attempted_zones": att_z,
        "live_zone_share": round(live_z / att_z, 3) if att_z else 0.0,
        "dispatch_chosen_g": round(disp_c_g, 6),
        "settled_chosen_g": round(set_c_g, 6),
        "dispatch_baseline_g": round(disp_b_g, 6),
        "settled_baseline_g": round(set_b_g, 6),
        "forecast_drift_g": round(drift_g, 6),
        "forecast_drift_pct": round(drift_pct, 2),
        "settled_total_delta_g": round(tot_saved_g, 6),
        "settled_physical_saved_wh": round(set_phys_wh, 6),
        "settled_physical_saved_g": round(set_phys_g, 6),
        "settled_physical_saved_pct": round(phys_pct, 2),
        "settled_attributional_grid_g": round(set_attr_g, 6),
        "settled_attributional_grid_pct": round(attr_pct, 2),
        "settled_embodied_g": round(set_emb_g, 6),
        "energy_basis": energy_basis,
        "outcomes": outcomes,
        "arms": arms,
        "paired": paired,
        "weekly": weekly,
        "tasks": task_list,
        "decisions": rows,
    }


def format_settlement(rep: dict) -> str:
    if rep["n_decisions"] == 0:
        return f"No decisions found in {rep['ledger_path']}."
    basis = {
        "realised": "realised (every settled decision has a dispatched, successful request)",
        "mixed": f"mixed ({rep['n_executed']}/{rep['n_settled']} decisions executed; the rest are forecasts)",
        "forecast_replay": "forecast replay: no execution evidence, so nothing below is a realised saving",
    }[rep["claim_basis"]]
    comp = rep.get("energy_basis", {}).get("comparison")
    if rep["claim_basis"] != "realised":
        energy_tag = "[forecast energy difference]"
    elif comp == "metered_chosen_vs_modelled_baseline":
        energy_tag = "[metered chosen vs modelled baseline]"
    elif comp == "partly_metered_chosen_vs_modelled_baseline":
        energy_tag = "[partly metered chosen vs modelled baseline]"
    else:
        energy_tag = "[modelled energy difference]"
    lines = [
        f"Historical Settlement Report ({rep['n_decisions']} decisions from {rep['ledger_path']})",
        f"  Claim basis              : {basis}",
        f"  Settled                  : {rep['n_settled']}/{rep['n_decisions']} decisions"
        + (f" ({rep['n_unsettleable']} without an energy estimate, not settled)" if rep["n_unsettleable"] else ""),
        f"  Historical grid coverage : {rep['n_settled_live']}/{rep['n_settled']} decisions live "
        f"({rep['live_zones']}/{rep['attempted_zones']} unique zone lookups live)",
        f"  Chosen total CO2e        : {rep['settled_chosen_g']:.4f} g settled vs {rep['dispatch_chosen_g']:.4f} g at dispatch (drift {rep['forecast_drift_g']:+.4f} g / {rep['forecast_drift_pct']:+.1f}%)",
        f"  Baseline total CO2e      : {rep['settled_baseline_g']:.4f} g settled vs {rep['dispatch_baseline_g']:.4f} g at dispatch",
        f"  Physical load difference : {rep['settled_physical_saved_g']:+.4f} g ({rep['settled_physical_saved_pct']:+.1f}%, {rep['settled_physical_saved_wh']:+.3f} Wh) {energy_tag}",
        f"  Attributional grid shift : {rep['settled_attributional_grid_g']:+.4f} g ({rep['settled_attributional_grid_pct']:+.1f}%) [attributed emissions, subject to capacity backfill]",
    ]
    if rep.get("settled_embodied_g"):
        lines.append(f"  Embodied difference      : {rep['settled_embodied_g']:+.4f} g")
    lines.append(f"  Combined settled delta   : {rep['settled_total_delta_g']:+.4f} g")
    isd = rep.get("inputs_since_dispatch") or {}
    if isd.get("n_changed"):
        lines.append(f"  Inputs since dispatch    : {isd['n_changed']}/{rep['n_decisions']} decisions were logged with "
                     f"different estimator inputs ({', '.join(isd['changed_files']) or 'estimator version'}); "
                     "re-estimates use today's inputs, dispatch figures keep the logged ones")
    if rep.get("n_duplicate_evidence"):
        lines.append(f"  Duplicate evidence       : {rep['n_duplicate_evidence']} repeated deliveries of a request "
                     "already attached to the same decision, counted once")
    if isd.get("n_without_provenance"):
        lines.append(f"  Inputs since dispatch    : {isd['n_without_provenance']} decisions predate provenance "
                     "(ledger 1.0); whether their inputs changed is unknown")

    oc = rep.get("outcomes")
    if oc:
        sh = rep["energy_basis"]["share"]
        lines += [
            "",
            f"Outcomes ({rep['n_dispatched']} dispatched attempts in {oc['n_tasks']} tasks)",
            f"  Energy basis             : metered facility {sh['metered'] * 100:.0f}%, metered IT x modelled PUE "
            f"{sh['metered_it'] * 100:.0f}%, modelled from observed tokens "
            f"{sh['modelled_observed'] * 100:.0f}%, modelled from forecast {sh['modelled_forecast'] * 100:.0f}%",
            "  Baseline energy basis    : modelled (no meter covers the alternative); "
            f"from observed tokens {rep['energy_basis']['baseline_share']['modelled_observed'] * 100:.0f}%, "
            f"from forecast {rep['energy_basis']['baseline_share']['modelled_forecast'] * 100:.0f}%",
        ]
        if rep["energy_basis"].get("n_serving_options_unrecorded"):
            lines.append(f"  Serving options          : not recorded for {rep['energy_basis']['n_serving_options_unrecorded']} "
                         "attempts (ledger before 1.2); re-estimated without speculative decoding or supplied sizes")
        if rep["energy_basis"]["metered_boundaries"]:
            lines.append(f"  Metered boundary         : {'; '.join(rep['energy_basis']['metered_boundaries'])}")
        unused = rep["energy_basis"].get("meter_readings_unused") or {}
        if unused:
            lines.append("  Meter readings not used  : " + "; ".join(
                f"{n} x {_METER_REASONS[r]}" for r, n in unused.items()))

        def _fmt(v: float | None, unit: str) -> str:
            return "n/a (nothing accepted)" if v is None else f"{v:.4f} {unit}"

        acc = oc["acceptance_rate"]
        acc_s = "n/a" if acc is None else f"{acc * 100:.0f}%"
        lines += [
            f"  Accepted                 : {oc['n_accepted']}/{oc['n_acceptance_observed']} checked tasks ({acc_s}), "
            f"{oc['attempts_per_task']:.2f} attempts per task",
            f"  Per accepted result      : {_fmt(oc['wh_per_accepted'], 'Wh')}, {_fmt(oc['g_per_accepted'], 'g')}",
            f"  Baseline per result      : {_fmt(oc['baseline_wh_per_accepted'], 'Wh')}, "
            f"{_fmt(oc['baseline_g_per_accepted'], 'g')} over {oc['baseline_n_tasks']} tasks [{oc['baseline_basis']}]",
        ]
        if oc["wh_saved_per_accepted_pct"] is not None:
            lines.append(f"  Energy saved per result  : {oc['wh_saved_per_accepted_pct']:+.1f}% vs that modelled baseline")
        cu = rep["energy_basis"].get("cache_not_reported") or {}
        if cu.get("n"):
            msg = (f"  Cache use not reported   : {cu['n']} attempts settled as uncached "
                   f"({cu['chosen_wh_uncached']:.4f} Wh)")
            if cu["n_with_dispatch_cache"]:
                msg += (f"; {cu['chosen_wh_dispatch_cache']:.4f} Wh with the cache assumed at dispatch "
                        f"on {cu['n_with_dispatch_cache']}, and the energy saving changes sign on "
                        f"{cu['n_saving_sign_changes']}")
            lines.append(msg + "; report cached_tokens, 0 for a cold prompt")
        if oc["n_acceptance_unobserved"]:
            lines.append(f"  Acceptance not observed  : {oc['n_acceptance_unobserved']} tasks left out of the per-result "
                         f"figures ({oc['n_unobserved_api_success']} had an API success, which is not acceptance); "
                         "pass accepted to record the task's own check")
        for name, a in rep["arms"].items():
            lines.append(
                f"  Arm {name:<21}: {a['n_accepted']}/{a['n_tasks']} accepted, "
                f"{_fmt(a['wh_per_accepted'], 'Wh')} and {_fmt(a['g_per_accepted'], 'g')} per accepted result"
            )
        pr = rep.get("paired")
        if pr is not None:
            if pr["n_tasks"]:
                lines.append(f"  Paired on shared tasks   : {pr['n_tasks']} tasks run in every arm")
                for name, a in pr["arms"].items():
                    lines.append(
                        f"    {name:<23}: {a['n_accepted']}/{a['n_tasks']} accepted, "
                        f"{_fmt(a['wh_per_accepted'], 'Wh')} and {_fmt(a['g_per_accepted'], 'g')} per accepted result"
                    )
            else:
                lines.append("  Paired on shared tasks   : none; the arms ran different tasks, so their "
                             "difference includes the tasks themselves")
        if any(t["attempts"] > 1 for t in rep["tasks"]):
            lines.append("  Note                     : the per-decision totals above pair every attempt with its own "
                         "baseline; compare per accepted result here instead")
        lines.append("  Weekly totals            :")
        for w in rep["weekly"]:
            lines.append(
                f"    {w['week']}  {w['attempts']} attempts, {w['accepted']} accepted, "
                f"{w['wh']:.3f} Wh, {w['g']:.4f} g (metered {w['metered_share'] * 100:.0f}%)"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if len(raw_argv) >= 1 and raw_argv[0] == "settle":
        sp = argparse.ArgumentParser(prog="grams-router settle", description="Settle logged routing decisions against historical realised grid data")
        sp.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
        sp.add_argument("ledger", help="Path to JSONL decision ledger created by --log-decision")
        sp.add_argument("--offline", action="store_true", help="Use offline annual fallback instead of querying historical live grid APIs")
        sp.add_argument("--json", action="store_true", help="Emit JSON settlement report")
        sp.add_argument("-q", "--quiet", action="store_true", help="Emit only headline settlement counts")
        sa = sp.parse_args(raw_argv[1:])
        try:
            srep = settle_decisions(sa.ledger, live_grid=not sa.offline)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        if sa.json:
            print(json.dumps(srep, indent=2))
        elif sa.quiet:
            print(f"{srep.get('n_decisions', 0)} decisions | {srep.get('n_executed', 0)} executed")
        else:
            print(format_settlement(srep))
        return 0

    if len(raw_argv) >= 1 and raw_argv[0] == "record-execution":
        rp = argparse.ArgumentParser(
            prog="grams-router record-execution",
            description="Attach execution evidence (what actually ran) to a logged decision. A decision that "
                        "already has evidence gets a new attempt record, so retries and fallbacks all count.")
        rp.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
        rp.add_argument("ledger", help="JSONL decision ledger")
        rp.add_argument("--decision-id", default=None, help="Decision to attach to (default: the last one)")
        rp.add_argument("--from-response", default=None,
                        help="OpenRouter chat completion JSON file: request id, tokens, cache count, provider")
        rp.add_argument("--request-id", default=None)
        g = rp.add_mutually_exclusive_group()
        g.add_argument("--success", dest="success", action="store_true", default=None, help="The call succeeded")
        g.add_argument("--failed", dest="success", action="store_false", help="The call failed")
        g2 = rp.add_mutually_exclusive_group()
        g2.add_argument("--accepted", dest="accepted", action="store_true", default=None,
                        help="The result passed the task's acceptance check")
        g2.add_argument("--rejected", dest="accepted", action="store_false",
                        help="The result failed the task's acceptance check")
        rp.add_argument("--prompt-tokens", type=int, default=None)
        rp.add_argument("--completion-tokens", type=int, default=None)
        rp.add_argument("--cached-tokens", type=int, default=None,
                        help="Cached prompt tokens the provider reported; 0 for a cold prompt, omit if not reported")
        rp.add_argument("--provider-name", default=None, help="Provider that actually served the call")
        rp.add_argument("--tag", default=None, help="Endpoint tag that actually served the call")
        rp.add_argument("--served-model", default=None, help="Model that actually served the call")
        rp.add_argument("--metered-energy-wh", type=float, default=None, help="Measured energy for the call (Wh)")
        rp.add_argument("--metered-scope", choices=["facility", "it", "gpu"], default=None)
        rp.add_argument("--metered-attribution", choices=["request", "allocated", "shared_window"], default=None)
        rp.add_argument("--metered-share", type=float, default=None, help="This request's share of a shared window")
        rp.add_argument("--metered-boundary", default=None)
        rp.add_argument("--metered-source", default=None)
        rp.add_argument("--metered-window-s", type=float, default=None)
        rp.add_argument("-q", "--quiet", action="store_true", help="Suppress confirmation output")
        ra = rp.parse_args(raw_argv[1:])
        ex: dict = {}
        if ra.from_response:
            ex.update(execution_from_openrouter(json.loads(Path(ra.from_response).read_text())))
        flags = {
            "request_id": ra.request_id, "success": ra.success, "accepted": ra.accepted,
            "prompt_tokens": ra.prompt_tokens, "completion_tokens": ra.completion_tokens,
            "cached_tokens": ra.cached_tokens, "provider_name": ra.provider_name, "tag": ra.tag,
            "model": ra.served_model, "metered_energy_wh": ra.metered_energy_wh,
            "metered_scope": ra.metered_scope, "metered_attribution": ra.metered_attribution,
            "metered_share": ra.metered_share, "metered_boundary": ra.metered_boundary,
            "metered_source": ra.metered_source, "metered_window_s": ra.metered_window_s,
        }
        ex.update({k: v for k, v in flags.items() if v is not None})
        try:
            rec = attach_execution(ra.ledger, ex, decision_id=ra.decision_id)
        except ValueError as e:
            rp.error(str(e))
        kind = "new attempt of " + rec["attempt_of"] if rec.get("attempt_of") else "decision"
        if not ra.quiet:
            print(f"Recorded execution on {kind} {rec['decision_id']} in {ra.ledger}")
        return 0

    p = argparse.ArgumentParser(description="Rank OpenRouter endpoints for a model or quality-floored model set by full task carbon")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    p.add_argument("model", nargs="?", default=None, help="OpenRouter model id, e.g. openai/gpt-oss-120b (omit when using --models)")
    p.add_argument("--models", default=None, help="Comma-separated open-weight models for quality-floored multi-model routing (Lever 1)")
    p.add_argument("--task", choices=["coding", "reasoning", "chat"], default="coding", help="Task domain for --models quality floor (default coding)")
    p.add_argument("--min-quality", type=float, default=None, help="Minimum quality floor (0-1) for --models")
    p.add_argument("--quality-map", default=None, help="Custom quality overrides: model=score,model2=score2")
    p.add_argument("--baseline-model", default=None, help="Reference baseline model for physical savings delta and --log-decision")
    p.add_argument("--log-decision", default=None, help="Append this routing decision to a settleable JSONL ledger (verify later with `router.py settle`)")
    p.add_argument("--task-id", default=None, help="With --log-decision: groups attempts at one piece of work")
    p.add_argument("--arm", default=None, help="With --log-decision: trial arm label, to compare policies per accepted result")
    p.add_argument("--dispatch", default=None, metavar="PROMPT",
                   help="Send PROMPT to the top-ranked endpoint only (paid OpenRouter call with your key, max "
                        "--out-tokens) and log the observed usage as execution evidence (needs --log-decision)")
    p.add_argument("--host", default="https://openrouter.ai",
                   help="OpenRouter host (https://openrouter.ai, https://eu.openrouter.ai, https://us.openrouter.ai)")
    p.add_argument("--strategy", choices=["high", "mid", "low"], default="high",
                   help="Sort by worst-case ('high', default), 'mid', or 'low' bound")
    p.add_argument("--rank-by", choices=sorted(VALID_RANK_BY), default="auto",
                   help="Ranking policy: auto (full task carbon when model known), carbon, grid, price, throughput, latency")
    p.add_argument("--in-tokens", type=int, default=DEFAULT_PROMPT_TOKENS, help="Representative prompt tokens (default 1500)")
    p.add_argument("--out-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS, help="Representative output tokens (default 500)")
    p.add_argument("--cached-tokens", type=int, default=0, help="Representative cached prompt tokens (default 0)")
    p.add_argument("--current-provider", default=None,
                   help="Incumbent provider or tag holding warm prompt cache; non-matching endpoints pay cold prefill")
    p.add_argument("--regime", choices=sorted(tc.SERVING_REGIME_BATCH), default="single_node",
                   help="Serving concurrency regime: single_node (B=64), interactive (B=8), single_stream (B=1), agentic_single_stream (B=1 + host/idle), large_ep (B=4096)")
    p.add_argument("--batch", type=int, default=None, help="Explicit serving concurrency batch size override")
    p.add_argument("--speculative", choices=sorted(tc.SPECULATIVE_MODES), default="none",
                   help="Opt-in speculative decoding mode (default: none; mtp/eagle)")
    p.add_argument("--max-latency-ms", type=float, default=None, help="Feasibility gate: max 30m median latency (ms)")
    p.add_argument("--min-tps", type=float, default=None, help="Feasibility gate: min 30m median throughput (tok/s)")
    p.add_argument("--min-uptime", type=float, default=None, help="Feasibility gate: min 30m uptime (%% or 0-1 fraction)")
    p.add_argument("--total-b", type=float, default=None, help="Total params (B) for models outside MODELS")
    p.add_argument("--active-b", type=float, default=None, help="Active params (B) for models outside MODELS")
    p.add_argument("--include-embodied", action="store_true", help="Include amortized embodied hardware CO2e in task carbon")
    p.add_argument("--pinned-only", action="store_true", help="Only include single-zone endpoints")
    p.add_argument("--min-confidence", choices=list(CONFIDENCE_RANK), help="Minimum location confidence")
    p.add_argument("--compare-baselines", action="store_true", help="Output policy baseline comparison JSON (with --json)")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress informational stderr notices")
    a = p.parse_args(raw_argv)

    if a.models:
        if a.dispatch:
            p.error("--dispatch needs one model, not --models")
        if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
            from . import advisor as _adv
        else:  # run from a checkout
            import advisor as _adv
        m_list = [m.strip() for m in a.models.split(",") if m.strip()]
        q_res = rank_models_by_quality(
            m_list,
            task=a.task,
            min_quality=a.min_quality,
            quality_scores=_adv._parse_quality_map(a.quality_map),
            host=a.host,
            strategy=a.strategy,
            pinned_only=a.pinned_only,
            min_confidence=a.min_confidence,
            prompt_tokens=a.in_tokens,
            output_tokens=a.out_tokens,
            cached_tokens=a.cached_tokens,
            include_embodied=a.include_embodied,
            serving_regime=a.regime,
            batch=a.batch,
            current_provider=a.current_provider,
            max_latency_ms=a.max_latency_ms,
            min_tps=a.min_tps,
            min_uptime=a.min_uptime,
            speculative=a.speculative,
            baseline_model=a.baseline_model,
        )
        if a.log_decision and q_res["routes"]:
            best_r = q_res["routes"][0]
            base_r = next((r for r in q_res["routes"] if r.model == q_res.get("baseline_model")), best_r)
            logged = log_decision(
                a.log_decision,
                best_r.endpoint,
                baseline=base_r.endpoint,
                prompt_tokens=a.in_tokens,
                output_tokens=a.out_tokens,
                cached_tokens=a.cached_tokens,
                task=a.task,
                chosen_quality=best_r.quality_score,
                baseline_quality=base_r.quality_score,
                include_embodied=a.include_embodied,
                metric="per_resolved",
                task_id=a.task_id, arm=a.arm, batch=a.batch,
                notes=[f"verdict: {q_res['verdict']['label']}",
                       "forecast: no request was dispatched by router.py; attach execution evidence to settle as realised"],
            )
            if not a.quiet:
                print(f"Logged decision {logged['decision_id']} to {a.log_decision}", file=sys.stderr)
        if a.json:
            payload = {**q_res, "routes": [asdict(r) for r in q_res["routes"]]}
            print(json.dumps(payload, indent=2))
        else:
            print(format_quality_table(q_res))
        return 0

    if not a.model:
        p.error("Provide a model id, pass --models m1,m2,..., or run `router.py settle <ledger.jsonl>`.")
    if a.dispatch and not a.log_decision:
        p.error("--dispatch records what ran, so it needs --log-decision LEDGER")

    cap_excl: list = []
    ranked = rank_model(
        a.model, host=a.host, strategy=a.strategy, pinned_only=a.pinned_only,
        min_confidence=a.min_confidence, prompt_tokens=a.in_tokens,
        output_tokens=a.out_tokens, cached_tokens=a.cached_tokens,
        total_b=a.total_b, active_b=a.active_b,
        include_embodied=a.include_embodied, rank_by=a.rank_by,
        serving_regime=a.regime, batch=a.batch,
        current_provider=a.current_provider,
        max_latency_ms=a.max_latency_ms, min_tps=a.min_tps, min_uptime=a.min_uptime,
        speculative=a.speculative, capacity_excluded=cap_excl,
    )
    if cap_excl and not a.json and not a.quiet:
        for ex in cap_excl:
            print(f"Excluded {ex['tag']}: cannot complete request ({'; '.join(ex['violations'])})", file=sys.stderr)
    if a.log_decision and ranked:
        # Baseline is OpenRouter carbon-blind median endpoint when single-model routing.
        by_mid = sorted(ranked, key=lambda s: (s.carbon_g_mid is None, s.carbon_g_mid or float("inf"), s.tag))
        base_ep = by_mid[len(by_mid) // 2]
        logged = log_decision(
            a.log_decision,
            ranked[0],
            baseline=base_ep,
            prompt_tokens=a.in_tokens,
            output_tokens=a.out_tokens,
            cached_tokens=a.cached_tokens,
            include_embodied=a.include_embodied,
            metric="per_attempt",
            task_id=a.task_id, arm=a.arm, batch=a.batch,
            notes=["single-model routing baseline: median active endpoint",
                   "verdict: " + ("only one endpoint, nothing compared" if len(ranked) == 1 else
                                  "no clear winner" if confidence_tie_set(ranked)["abstain"] else "clear winner")]
            + ([] if a.dispatch else
               ["forecast: no request was dispatched by router.py; attach execution evidence to settle as realised"]),
        )
        if not a.dispatch and not a.quiet:
            print(f"Logged decision {logged['decision_id']} to {a.log_decision}; attach what ran with "
                  "`grams-router record-execution`", file=sys.stderr)
        if a.dispatch:
            resp, ex = dispatch_decision(ranked[0], a.dispatch, max_tokens=a.out_tokens)
            rec = attach_execution(a.log_decision, ex, decision_id=logged["decision_id"])
            if not a.quiet:
                print(f"Dispatched to {ranked[0].tag}: request {ex.get('request_id')}, "
                      f"{ex.get('prompt_tokens')} in / {ex.get('completion_tokens')} out tokens; "
                      f"logged as decision {rec['decision_id']}", file=sys.stderr)
            if not a.json and not a.quiet:
                msg = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                print(msg.strip(), "\n", file=sys.stderr)
    if a.json:
        if a.compare_baselines:
            print(json.dumps({"baselines": compare_policies(ranked, strategy=a.strategy),
                              "endpoints": [asdict(s) for s in ranked]}, indent=2))
        else:
            print(json.dumps([asdict(s) for s in ranked], indent=2))
        if not a.quiet and confidence_tie_set(ranked)["abstain"]:
            print("No clear winner: the first endpoint is only our best guess. --compare-baselines adds the details.", file=sys.stderr)
    else:
        print(format_table(ranked, strategy=a.strategy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
