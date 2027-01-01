#!/usr/bin/env python3
"""Endpoint Carbon Label and RFP Comparison Generator for Gramly (grams-per-token).

Produces appliance-style Endpoint Carbon Labels (SVG, JSON, Markdown, plain text)
and multi-endpoint RFP comparison sheets (Markdown, CSV, JSON) per
model x provider [x region/zone], with explicit disclosure tiers, data-quality
grades (1-5), disclosed vs. modelled input transparency, and band-separation checks.

Strictly stdlib-only and offline by default.

Usage:
    grams-label deepseek/deepseek-r1 --provider DeepInfra
    grams-label minimax/minimax-m2.5 --provider "Amazon Bedrock" --zone aws:eu-north-1 --svg -o label.svg
    grams-label openai/gpt-oss-120b --rfp "Amazon Bedrock:aws:eu-north-1,DeepInfra,Together,Fireworks"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import grid, provenance, report
    from .disclosure import TIERS, provider_scores
    from . import token_carbon as tc
else:
    from disclosure import TIERS, provider_scores
    import grid
    import provenance
    import report
    import token_carbon as tc

__all__ = [
    "LABEL_SPEC_VERSION",
    "SESSION_REFERENCE",
    "EndpointLabel",
    "endpoint_label",
    "compare_endpoints",
    "render_label_svg",
    "render_label_markdown",
    "render_label_text",
    "render_rfp_markdown",
    "render_rfp_csv",
    "main",
]

LABEL_SPEC_VERSION = "1.1.0"

# Matches docs/index.html scenario & reports/Copilot workloads.md 40-call baseline:
# 40 calls x (20,000 prompt tokens @ 90% cached, 300 output tokens) = 800k in, 12k out.
SESSION_REFERENCE: dict[str, int | float | str] = {
    "label": "40-call coding session (40 x 20k in @ 90% cached, 300 out = 800k in / 12k out)",
    "calls": 40,
    "per_call_prompt": 20_000,
    "per_call_cached": 18_000,
    "per_call_output": 300,
    "prompt_tokens": 800_000,
    "cached_tokens": 720_000,
    "uncached_tokens": 80_000,
    "output_tokens": 12_000,
}

# Standard 1M-token rate evaluated as 1,000 representative 1k-in / 1k-out calls
# (avoids artificial 1M-token single-context quadratic attention distortion).
MTOK_CALLS = 1_000
MTOK_PER_CALL_IN = 1_000
MTOK_PER_CALL_OUT = 1_000

_DATA_DIR = Path(__file__).resolve().parent / "data"
_DISCLOSURE_CACHE: dict[str, Any] | None = None
_PARETO_CACHE: dict[str, Any] | None = None


def _load_json_optional(filename: str) -> dict[str, Any]:
    path = _DATA_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _disclosure_db() -> dict[str, Any]:
    global _DISCLOSURE_CACHE
    if _DISCLOSURE_CACHE is None:
        _DISCLOSURE_CACHE = provider_scores(_load_json_optional("disclosure.json"))
    return _DISCLOSURE_CACHE


def _pareto_db() -> dict[str, Any]:
    global _PARETO_CACHE
    if _PARETO_CACHE is None:
        _PARETO_CACHE = _load_json_optional("pareto_results.json")
    return _PARETO_CACHE


def _provider_disclosure(provider: str | None) -> dict[str, Any]:
    """Return a copy so editing a label cannot change subsequent labels."""
    result = _disclosure_db().get((provider or "").strip().lower())
    if result is None:
        return {"company": None, "tier": None, "tier_label": "Ungraded",
                "points": None, "max_points": None, "share_pct": None}
    return dict(result)


def _model_price_usd(model: str, *, uncached_in: int, cached_in: int, out_tokens: int) -> float | None:
    p = report.list_price(model)
    if not isinstance(p, dict):
        return None
    p_in = float(p.get("input") or 0.0)
    p_out = float(p.get("output") or 0.0)
    p_cache = report.cache_read_price(p)
    usd = (uncached_in * p_in + cached_in * p_cache + out_tokens * p_out) / 1_000_000.0
    return round(usd, 5)


def _pareto_solved_g(model: str) -> dict[str, Any] | None:
    models = _pareto_db().get("models", {})
    if not isinstance(models, dict):
        return None
    short = model.split("/", 1)[-1].lower()
    entry = models.get(short) or models.get(model.lower())
    if not isinstance(entry, dict):
        return None
    return {
        "resolve_rate_pct": round(float(entry.get("res", 0.0)), 1),
        "g_per_solved_pjm": round(float(entry["pjm"]), 2) if entry.get("pjm") is not None else None,
        "g_per_solved_pjm_low": round(float(entry["pjmLo"]), 2) if entry.get("pjmLo") is not None else None,
        "g_per_solved_pjm_high": round(float(entry["pjmHi"]), 2) if entry.get("pjmHi") is not None else None,
        "g_per_solved_fi": round(float(entry["fi"]), 2) if entry.get("fi") is not None else None,
        "usd_per_solved": round(float(entry["costS"]), 4) if entry.get("costS") is not None else None,
    }


def _run_footprint(
    model: str,
    provider: str | None,
    *,
    prompt_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    zones: list[str] | None,
    endpoint_tag: str | None,
    hardware: str | None,
    pue: float | None,
    regime: str,
    total_b: float | None,
    active_b: float | None,
    allow_closed_size_assumptions: bool,
    offline: bool,
) -> tuple[tc.Footprint, bool, str | None]:
    """Evaluate a single synthetic workload; handles optional closed-model size tier widening."""
    gen: dict[str, Any] = {
        "model": model,
        "provider_name": provider or "",
        "native_tokens_prompt": prompt_tokens,
        "native_tokens_completion": output_tokens,
        "native_tokens_cached": cached_tokens,
    }
    kw: dict[str, Any] = {
        "zones": zones,
        "endpoint_tag": endpoint_tag,
        "hardware": hardware,
        "pue": pue,
        "serving_regime": regime,
    }
    if total_b is not None:
        kw["total_b"] = total_b
    if active_b is not None:
        kw["active_b"] = active_b

    # Match the browser's pinned region map for offline presets. Explicit
    # region overrides can still use extra regions in a local cache.
    with grid.offline_mode(offline, pinned=offline and not zones):
        try:
            fp = tc.footprint(gen, **kw)
            return fp, False, None
        except ValueError as exc:
            if not allow_closed_size_assumptions or total_b is not None:
                raise ValueError(
                    f"{exc}. Pass --total-b/--active-b or opt in with --assume-closed-size."
                ) from exc
            tier = report.size_tier(model)
            pairs = report.tier_pairs(tier, model)
            runs = {}
            for k in ("low", "mid", "high"):
                tb, ab = pairs[k]
                runs[k] = tc.footprint(gen, total_b=tb, active_b=ab, size_scenario=True, **kw)
            m = report.combine_size_runs(runs)
            m.provenance = dict(m.provenance)
            m.provenance["model_size_source"] = f"assumed_tier:{tier}"
            return m, True, tier


def _band_dict(fp: tc.Footprint, *, scale: float = 1.0) -> dict[str, float]:
    emb_lo, emb, emb_hi = (round(float(g) * scale, 4) for g in (fp.embodied_g_low, fp.embodied_g, fp.embodied_g_high))
    meter_wh = float(fp.energy_wh) * scale
    it_wh = meter_wh / float(fp.pue)
    meter_kwh = meter_wh / 1000.0
    u_lo = float(fp.usage_g_low) * scale
    u_mid = float(fp.usage_g_mid) * scale
    u_hi = float(fp.usage_g_high) * scale
    return {
        "usage_g_low": round(u_lo, 4),
        "usage_g_mid": round(u_mid, 4),
        "usage_g_high": round(u_hi, 4),
        "embodied_g_low": emb_lo,
        "embodied_g": emb,
        "embodied_g_high": emb_hi,
        "total_g_low": round(u_lo + emb_lo, 4),
        "total_g_mid": round(u_mid + emb, 4),
        "total_g_high": round(u_hi + emb_hi, 4),
        "meter_kwh_mid": round(meter_kwh, 6),
        "it_wh_mid": round(it_wh, 4),
    }


def _effective_grid_band(fp: tc.Footprint) -> dict[str, float]:
    if band := fp.provenance.get("grid_intensity_g_per_kwh"):
        return {k: round(float(band[k]), 1) for k in ("min", "mid", "max")}
    # Older footprints only carry the grid readings, before on-site generation.
    intensities = [float(z["carbonIntensity"]) for z in fp.zones if z.get("carbonIntensity") is not None]
    meter_kwh = float(fp.energy_wh) / 1000.0
    if meter_kwh > 0 and fp.usage_g_mid > 0:
        eff_mid = float(fp.usage_g_mid) / meter_kwh
    elif intensities:
        eff_mid = sum(intensities) / len(intensities)
    else:
        eff_mid = 0.0
    g_min = min([*intensities, eff_mid])
    g_max = max([*intensities, eff_mid])
    return {"min": round(g_min, 1), "mid": round(eff_mid, 1), "max": round(g_max, 1)}


def _model_param_label(
    canon_model: str,
    *,
    total_b: float | None,
    active_b: float | None,
    size_assumed: bool,
    closed_tier: str | None,
) -> str:
    if total_b is not None:
        ab = active_b if active_b is not None else total_b
        return f"{total_b:g}B total / {ab:g}B active (user override)"
    if size_assumed and closed_tier:
        pairs = report.tier_pairs(closed_tier, canon_model)
        tb, ab = pairs["mid"]
        return f"{tb:g}B total / {ab:g}B active (assumed {closed_tier} tier)"
    known = tc.MODELS.get(canon_model)
    if known:
        return f"{known[0]:g}B total / {known[1]:g}B active"
    return "undisclosed"


def _disclosed_vs_modelled(
    fp: tc.Footprint,
    provider: str | None,
    grid_band: dict[str, float],
    param_label: str,
    size_assumed: bool,
) -> list[dict[str, str]]:
    prov = fp.provenance or {}
    loc_conf = str(fp.location_confidence or "unknown")
    loc_status = ("user supplied" if "user-specified" in loc_conf.lower() else
                  "disclosed" if "official" in loc_conf.lower() or "pinned" in loc_conf.lower() else "modelled")
    zones_str = ", ".join(sorted({z["zone"] for z in fp.zones})) or "unknown"

    pue_src = str(prov.get("pue_source", "default_band"))
    pue_status = ("user supplied" if pue_src == "user" else
                  "disclosed" if pue_src.startswith("published") else "modelled")
    pue_val = f"{fp.pue_band[1]:.2f} ({fp.pue_band[0]:.2f}-{fp.pue_band[2]:.2f})"

    hw_src = str(prov.get("hardware_source", ""))
    hw_status = {"user": "user supplied", "provider_model_override": "disclosed",
                 "provider_default": "inferred"}.get(hw_src, "modelled")
    hw_val = str(prov.get("hardware_class") or "fleet default")

    size_src = str(prov.get("model_size_source", ""))
    size_status = "disclosed" if (size_src == "published" and not size_assumed) else "modelled"

    energy_tier = prov.get("energy_tier")
    energy_basis = str(prov.get("energy_basis") or f"Tier {energy_tier}")
    energy_method = str(prov.get("energy_method") or energy_basis)
    meter_bnd = str(prov.get("meter_boundary") or "point_d_pue3_modeled")
    pue_cat = str(prov.get("pue_meter_boundary") or "undisclosed")

    p_entry = tc.PROVIDER_ZONES.get(provider or "", {})
    raw_proc = p_entry.get("procurement")
    proc: dict[str, Any] = raw_proc if isinstance(raw_proc, dict) else {}
    proc_str = str(proc.get("claim") or "No public renewable-contract claim recorded")
    proc_status = "disclosed" if proc.get("matching") in {"hourly", "annual"} else "modelled"

    return [
        {"field": "Location & grid", "status": loc_status, "value": f"{zones_str} ({grid_band['mid']:.0f} g/kWh)", "basis": loc_conf},
        {"field": "Facility PUE", "status": pue_status, "value": pue_val, "basis": f"{pue_src} (ISO cat: {pue_cat})"},
        {"field": "Accelerator hardware", "status": hw_status, "value": hw_val, "basis": hw_src or "fallback"},
        {"field": "Model parameters", "status": size_status, "value": param_label, "basis": size_src or "unknown"},
        {"field": "Per-request energy", "status": "modelled", "value": energy_method, "basis": f"Tier {energy_tier} ({meter_bnd}, no provider meter)"},
        {"field": "Renewable contracts", "status": proc_status, "value": proc_str, "basis": "Shown separately; never subtracted"},
    ]


@dataclass
class EndpointLabel:
    spec_version: str
    is_modelled: bool
    size_assumed: bool
    closed_size_tier: str | None
    statement: str
    model: str
    provider: str
    zones: list[str]
    location_confidence: str
    grid_g_per_kwh: dict[str, float]
    pue_band: list[float]
    hardware: str
    serving_regime: str
    energy_tier: int | None
    disclosure: dict[str, Any]
    data_quality: dict[str, int]
    data_quality_mean: float
    data_quality_worst: int
    per_1m_uncached: dict[str, float]
    per_1m_cached_90pct: dict[str, float]
    per_coding_session: dict[str, float]
    cost_usd_per_coding_session: float | None
    cost_usd_per_1m_uncached: float | None
    pareto_swebench: dict[str, Any] | None
    disclosed_vs_modelled: list[dict[str, str]]
    provenance_hash: str
    estimator_version: str
    grid_vintage: str
    energy_method: str = "Modelled estimate"
    rack_profile: str = "air_node"
    meter_boundary: dict[str, Any] = field(default_factory=dict)
    power_breakdown: dict[str, Any] | None = None
    load_scenarios: list[dict[str, Any]] = field(default_factory=list)   # session electricity, no embodied

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def endpoint_label(
    model: str,
    provider: str,
    *,
    zones: list[str] | None = None,
    endpoint_tag: str | None = None,
    hardware: str | None = None,
    pue: float | None = None,
    regime: str = "single_node",
    total_b: float | None = None,
    active_b: float | None = None,
    allow_closed_size_assumptions: bool = False,
    offline: bool = True,
) -> EndpointLabel:
    """Compute a complete, provenance-pinned Endpoint Carbon Label."""
    canon_model = tc.resolve_model_id(model)
    provider = tc.provider_key(provider) or provider
    tc.require_text(canon_model, provider)
    if regime not in tc.SERVING_REGIME_BATCH:
        raise ValueError(f"Unknown serving regime {regime!r}; choose from {sorted(tc.SERVING_REGIME_BATCH)}")
    if endpoint_tag:
        if zones:
            raise ValueError("Use either an endpoint tag or explicit zones")
        tags = tc.PROVIDER_ZONES.get(provider, {}).get("tags", {})
        if not any(part.lower() in tags for part in endpoint_tag.split("/")[1:]):
            raise ValueError(f"No region in {endpoint_tag!r} matches the tags for {provider!r}")

    # 1. Standard 40-call coding session: 40 calls x (20k prompt @ 90% cached, 300 output)
    sess_calls = int(SESSION_REFERENCE["calls"])
    fp_sess, size_assumed, closed_tier = _run_footprint(
        canon_model,
        provider,
        prompt_tokens=int(SESSION_REFERENCE["per_call_prompt"]),
        cached_tokens=int(SESSION_REFERENCE["per_call_cached"]),
        output_tokens=int(SESSION_REFERENCE["per_call_output"]),
        zones=zones,
        endpoint_tag=endpoint_tag,
        hardware=hardware,
        pue=pue,
        regime=regime,
        total_b=total_b,
        active_b=active_b,
        allow_closed_size_assumptions=allow_closed_size_assumptions,
        offline=offline,
    )
    # 2. Per 1M output + 1M fresh input (1,000 representative 1k/1k calls, 0% cached)
    fp_1m_uncached, _, _ = _run_footprint(
        canon_model,
        provider,
        prompt_tokens=MTOK_PER_CALL_IN,
        cached_tokens=0,
        output_tokens=MTOK_PER_CALL_OUT,
        zones=zones,
        endpoint_tag=endpoint_tag,
        hardware=hardware,
        pue=pue,
        regime=regime,
        total_b=total_b,
        active_b=active_b,
        allow_closed_size_assumptions=allow_closed_size_assumptions,
        offline=offline,
    )
    # 3. Per 1M output + 1M prompt at 90% cached (1,000 representative 1k/1k calls)
    fp_1m_cached, _, _ = _run_footprint(
        canon_model,
        provider,
        prompt_tokens=MTOK_PER_CALL_IN,
        cached_tokens=int(MTOK_PER_CALL_IN * 0.9),
        output_tokens=MTOK_PER_CALL_OUT,
        zones=zones,
        endpoint_tag=endpoint_tag,
        hardware=hardware,
        pue=pue,
        regime=regime,
        total_b=total_b,
        active_b=active_b,
        allow_closed_size_assumptions=allow_closed_size_assumptions,
        offline=offline,
    )
    sess_band = _band_dict(fp_sess, scale=float(sess_calls))
    m1_uncached_band = _band_dict(fp_1m_uncached, scale=float(MTOK_CALLS))
    m1_cached_band = _band_dict(fp_1m_cached, scale=float(MTOK_CALLS))

    dq = tc.data_quality(fp_sess.provenance, fp_sess.location_confidence)
    dq_vals = list(dq.values())
    dq_mean = round(sum(dq_vals) / len(dq_vals), 1) if dq_vals else 5.0
    dq_worst = max(dq_vals) if dq_vals else 5

    zone_list = sorted({z["zone"] for z in fp_sess.zones})
    grid_band = _effective_grid_band(fp_sess)
    hw_class = str(fp_sess.provenance.get("hardware_class") or "fleet default")
    param_label = _model_param_label(
        canon_model,
        total_b=total_b,
        active_b=active_b,
        size_assumed=size_assumed,
        closed_tier=closed_tier,
    )

    disclosure = _provider_disclosure(provider)
    grid_vintage = str(tc._ANNUAL_DB.get("_meta", {}).get("fetched", "unknown"))
    est_ver = str(provenance.record().get("estimator_version", tc.__version__))
    hash_payload = json.dumps(
        {
            "spec": LABEL_SPEC_VERSION,
            "model": canon_model,
            "provider": provider,
            "zones": zone_list,
            **({"endpoint_tag": endpoint_tag} if endpoint_tag else {}),
            "hardware": hw_class,
            "pue": [round(float(x), 3) for x in fp_sess.pue_band],
            "regime": regime,
            "size_assumed": size_assumed,
            "estimator_version": est_ver,
            "grid_vintage": grid_vintage,
            "session": sess_band,
        },
        sort_keys=True,
    )
    prov_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]

    sess_pb = tc.power_breakdown(
        fp_sess.energy_wh * sess_calls / fp_sess.pue,
        float(fp_sess.pue),
        hardware_class=hw_class,
        idle_overhead=float(fp_sess.idle_overhead),
        meter_g=fp_sess.usage_g_mid * sess_calls,
        serving_regime=regime,
        provider=provider,
        energy_source=fp_sess.provenance.get("energy_source"),
        pue_source=fp_sess.provenance.get("pue_source"),
        rack_profile=fp_sess.provenance.get("rack_profile"),
    )
    meter_bnd = {
        **sess_pb["meter_boundary"],
        "pue_category": sess_pb["pue_meter_boundary"]["pue_category"],
        "pdu_whip_gap_possible": sess_pb["pue_meter_boundary"]["pdu_whip_gap_possible"],
    }

    return EndpointLabel(
        spec_version=LABEL_SPEC_VERSION,
        is_modelled=True,
        size_assumed=size_assumed,
        closed_size_tier=closed_tier,
        statement=(
            "Modelled scenario (not a metered GHG certificate). "
            "Ranges are conditional sensitivity bands, not calibrated confidence intervals."
        ),
        model=canon_model,
        provider=provider,
        zones=zone_list,
        location_confidence=fp_sess.location_confidence,
        grid_g_per_kwh=grid_band,
        pue_band=[round(float(x), 3) for x in fp_sess.pue_band],
        hardware=hw_class,
        serving_regime=regime,
        energy_tier=fp_sess.provenance.get("energy_tier"),
        disclosure=disclosure,
        data_quality=dq,
        data_quality_mean=dq_mean,
        data_quality_worst=dq_worst,
        per_1m_uncached=m1_uncached_band,
        per_1m_cached_90pct=m1_cached_band,
        per_coding_session=sess_band,
        cost_usd_per_coding_session=_model_price_usd(
            canon_model,
            uncached_in=int(SESSION_REFERENCE["uncached_tokens"]),
            cached_in=int(SESSION_REFERENCE["cached_tokens"]),
            out_tokens=int(SESSION_REFERENCE["output_tokens"]),
        ),
        cost_usd_per_1m_uncached=_model_price_usd(
            canon_model, uncached_in=1_000_000, cached_in=0, out_tokens=1_000_000
        ),
        pareto_swebench=_pareto_solved_g(canon_model),
        disclosed_vs_modelled=_disclosed_vs_modelled(fp_sess, provider, grid_band, param_label, size_assumed),
        provenance_hash=prov_hash,
        load_scenarios=[{**c, **{k: round(v * sess_calls, 6) for k, v in c.items() if isinstance(v, float)}}
                        for c in fp_sess.load_scenarios()],
        estimator_version=est_ver,
        grid_vintage=grid_vintage,
        energy_method=str(fp_sess.provenance.get("energy_method") or "Modelled estimate"),
        rack_profile=str(sess_pb["rack_profile"]),
        meter_boundary=meter_bnd,
        power_breakdown=sess_pb,
    )


def _parse_endpoint_spec(spec: str) -> tuple[str, list[str] | None]:
    """Parse 'Provider' or 'Provider@zone1,zone2' or 'Provider:aws:eu-north-1'."""
    s = spec.strip()
    if "@" in s:
        prov, zpart = s.split("@", 1)
        zones = [z.strip() for z in zpart.split("+") if z.strip()]
        return prov.strip(), zones or None
    if ":" in s:
        # Support 'Amazon Bedrock:aws:eu-north-1' or 'DeepInfra:FR'
        prov, zpart = s.split(":", 1)
        return prov.strip(), [zpart.strip()] if zpart.strip() else None
    return s, None


def compare_endpoints(
    model: str,
    endpoint_specs: list[str],
    *,
    hardware: str | None = None,
    regime: str = "single_node",
    total_b: float | None = None,
    active_b: float | None = None,
    allow_closed_size_assumptions: bool = False,
    offline: bool = True,
) -> dict[str, Any]:
    """Compare multiple provider/region endpoints for one model as an RFP procurement sheet."""
    if not endpoint_specs:
        raise ValueError("Provide at least one provider endpoint to compare")
    labels: list[EndpointLabel] = []
    for raw in endpoint_specs:
        prov, zones = _parse_endpoint_spec(raw)
        labels.append(
            endpoint_label(
                model,
                prov,
                zones=zones,
                hardware=hardware,
                regime=regime,
                total_b=total_b,
                active_b=active_b,
                allow_closed_size_assumptions=allow_closed_size_assumptions,
                offline=offline,
            )
        )
    labels.sort(key=lambda x: (x.per_coding_session["total_g_mid"], x.provider, ",".join(x.zones)))
    best = labels[0]
    best_hi = best.per_coding_session["total_g_high"]

    rows = []
    separated_count = 0
    for idx, lbl in enumerate(labels):
        sess = lbl.per_coding_session
        if idx == 0:
            status = "lowest_midpoint"
        elif sess["total_g_low"] > best_hi:
            status = "separated_higher"
            separated_count += 1
        else:
            status = "bands_overlap"
        rows.append({
            "rank": idx + 1,
            "provider": lbl.provider,
            "zones": lbl.zones,
            "hardware": lbl.hardware,
            "disclosure_tier": lbl.disclosure["tier"] or "ungraded",
            "data_quality_mean": lbl.data_quality_mean,
            "data_quality_worst": lbl.data_quality_worst,
            "grid_mid_g_per_kwh": lbl.grid_g_per_kwh["mid"],
            "pue_mid": lbl.pue_band[1],
            "session_g_low": sess["total_g_low"],
            "session_g_mid": sess["total_g_mid"],
            "session_g_high": sess["total_g_high"],
            "per_1m_uncached_g_mid": lbl.per_1m_uncached["total_g_mid"],
            "session_kwh_mid": sess["meter_kwh_mid"],
            "energy_method": lbl.energy_method,
            "meter_boundary": lbl.meter_boundary.get("it_boundary", "unknown"),
            "pue_category": lbl.meter_boundary.get("pue_category", "undisclosed"),
            "comparison_status": status,
            "provenance_hash": lbl.provenance_hash,
        })

    decidable = separated_count > 0
    return {
        "spec_version": LABEL_SPEC_VERSION,
        "is_modelled": True,
        "statement": best.statement,
        "model": best.model,
        "serving_regime": regime,
        "session_reference": SESSION_REFERENCE,
        "decidable_pairs_vs_lowest": separated_count,
        "total_comparisons": max(0, len(labels) - 1),
        "decision_verdict": (
            f"{separated_count} of {len(labels) - 1} alternatives sit above {best.provider}'s upper bound under these assumptions."
            if len(labels) > 1 and decidable
            else "All compared endpoint bands overlap under current disclosure; carbon alone cannot break ties."
            if len(labels) > 1
            else "Single endpoint evaluated."
        ),
        "rows": rows,
        "labels": [x.to_dict() for x in labels],
    }


def _load_line(lbl: EndpointLabel) -> str:
    """Session electricity by server load, or why there are no cases."""
    if not lbl.load_scenarios:
        return "Not available for this load setting or chip"
    names = {"busy": "Busy", "moderate": "20 users", "light": "Quiet"}
    return " | ".join(f"{names[c['key']]} {_fmt_g(c['usage_g_low'])}-{_fmt_g(c['usage_g_high'])}" for c in lbl.load_scenarios) + " (middle grid figure)"


def _fmt_g(val: float) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} kg"
    if val >= 10.0:
        return f"{val:.1f} g"
    if val >= 0.1:
        return f"{val:.2f} g"
    return f"{val * 1000.0:.1f} mg"


# --- Renderers (SVG, Markdown, CSV, plain text) -----------------------------

def render_label_svg(lbl: EndpointLabel) -> str:
    """Render a self-contained, appliance-style SVG Endpoint Carbon Label (zero em-dashes)."""
    e = html.escape
    sess = lbl.per_coding_session
    m1 = lbl.per_1m_uncached
    active_tier = lbl.disclosure.get("tier")
    zones_preview = ", ".join(lbl.zones[:3]) + (f" (+{len(lbl.zones) - 3})" if len(lbl.zones) > 3 else "")
    grid_str = f"{lbl.grid_g_per_kwh['mid']:.0f} g/kWh"
    if lbl.grid_g_per_kwh["min"] != lbl.grid_g_per_kwh["max"]:
        grid_str += f" ({lbl.grid_g_per_kwh['min']:.0f}-{lbl.grid_g_per_kwh['max']:.0f})"

    tier_colors = {
        "S": "#0d5c54",
        "A": "#1c7c71",
        "B": "#3f9188",
        "C": "#c5dad3",
        "D": "#dfc3a0",
        "F": "#d9a598",
    }
    tier_text = {"S": "#ffffff", "A": "#ffffff", "B": "#ffffff", "C": "#183a3a", "D": "#4e2e0f", "F": "#5e1c0e"}

    tier_boxes = []
    for idx, (code, _, _) in enumerate(TIERS):
        x = 24 + idx * 82
        is_active = code == active_tier
        stroke = "#183a3a" if is_active else "#cfd9d4"
        sw = "2.5" if is_active else "1"
        opacity = "1" if (is_active or active_tier is None) else "0.38"
        tier_boxes.append(
            f'<g opacity="{opacity}">'
            f'<rect x="{x}" y="148" width="74" height="34" rx="4" fill="{tier_colors[code]}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x + 37}" y="170" text-anchor="middle" font-family="Georgia,serif" font-size="18" font-weight="700" fill="{tier_text[code]}">{code}</text>'
            f'</g>'
        )
    tier_caption = (
        f"Disclosure tier {active_tier} ({lbl.disclosure['points']}/{lbl.disclosure['max_points']} pts, {lbl.disclosure['share_pct']}%)"
        if active_tier
        else "Disclosure tier: Ungraded (no public company disclosure scorecard entry)"
    )

    dq_items = []
    dq_keys = [("energy", "Energy"), ("grid", "Grid"), ("location", "Loc"), ("PUE", "PUE"), ("hardware", "HW"), ("model_size", "Size")]
    for idx, (k, label_txt) in enumerate(dq_keys):
        x = 24 + idx * 82
        val = lbl.data_quality.get(k, 5)
        bg = "#d8ede6" if val <= 2 else "#f2ead8" if val == 3 else "#f0dfd8"
        fg = "#0d5c54" if val <= 2 else "#6d4c16" if val == 3 else "#73341c"
        dq_items.append(
            f'<rect x="{x}" y="310" width="74" height="36" rx="4" fill="{bg}"/>'
            f'<text x="{x + 37}" y="325" text-anchor="middle" font-size="10" font-weight="600" fill="#355956">{label_txt}</text>'
            f'<text x="{x + 37}" y="340" text-anchor="middle" font-size="13" font-weight="700" fill="{fg}">{val}/5</text>'
        )

    cost_txt = f"${lbl.cost_usd_per_coding_session:.3f}" if lbl.cost_usd_per_coding_session is not None else "n/a"
    badge_txt = "SIZE ASSUMED" if lbl.size_assumed else "MODELLED SCENARIO"
    badge_fill = "#973e1b" if lbl.size_assumed else "#00766c"

    disclosed_count = sum(1 for d in lbl.disclosed_vs_modelled if d["status"] == "disclosed")
    total_dims = len(lbl.disclosed_vs_modelled)
    mb_it = str(lbl.meter_boundary.get("it_boundary") or "point_d_pue3_modeled")
    mb_pue = str(lbl.meter_boundary.get("pue_category") or "undisclosed")
    pb_shares = (lbl.power_breakdown or {}).get("shares_of_utility", {})
    pb_line = (
        f"L0-L7 split: Silicon {pb_shares.get('active_silicon', 0)*100:.0f}% | "
        f"Rack/Host {pb_shares.get('rack_host', 0)*100:.0f}% | "
        f"Facility {pb_shares.get('facility', 0)*100:.0f}% | "
        f"Idle {pb_shares.get('fleet_idle', 0)*100:.0f}% | "
        f"VRM/Fabric {(pb_shares.get('vrm_pdn', 0)+pb_shares.get('cluster_fabric', 0))*100:.0f}%"
        if pb_shares else f"Method: {lbl.energy_method}"
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 550" width="540" height="550" role="img" aria-labelledby="lbl-title lbl-desc">
  <title id="lbl-title">AI Endpoint Carbon Label: {e(lbl.model)} on {e(lbl.provider)}</title>
  <desc id="lbl-desc">{e(lbl.statement)} Estimated {_fmt_g(sess['total_g_mid'])} CO2e ({_fmt_g(sess['total_g_low'])} to {_fmt_g(sess['total_g_high'])}) per 40-call coding session.</desc>
  <rect x="1" y="1" width="538" height="548" rx="10" fill="#f7f6f1" stroke="#204e49" stroke-width="2"/>
  <rect x="2" y="2" width="536" height="54" rx="8" fill="#183a3a"/>
  <text x="24" y="27" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="700" letter-spacing="1.4" fill="#a8d5ce">AI ENDPOINT CARBON LABEL</text>
  <text x="24" y="45" font-family="Georgia,serif" font-size="17" fill="#ffffff">{e(lbl.model)}</text>
  <rect x="372" y="15" width="144" height="24" rx="4" fill="{badge_fill}"/>
  <text x="444" y="31" text-anchor="middle" font-family="system-ui,-apple-system,sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.6" fill="#ffffff">{badge_txt}</text>

  <text x="24" y="80" font-family="system-ui,-apple-system,sans-serif" font-size="14" font-weight="700" fill="#183a3a">Provider: {e(lbl.provider)}</text>
  <text x="24" y="100" font-family="system-ui,-apple-system,sans-serif" font-size="12" fill="#425b59">Zones: {e(zones_preview)} | Grid: {e(grid_str)}</text>
  <text x="24" y="118" font-family="system-ui,-apple-system,sans-serif" font-size="12" fill="#425b59">Hardware: {e(lbl.hardware)} ({e(lbl.rack_profile)}) | PUE: {lbl.pue_band[1]:.2f} ({lbl.pue_band[0]:.2f}-{lbl.pue_band[2]:.2f}) | Regime: {e(lbl.serving_regime)}</text>

  <line x1="24" y1="132" x2="516" y2="132" stroke="#cfd9d4" stroke-width="1"/>
  {"".join(tier_boxes)}
  <text x="24" y="198" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" fill="#425b59">{e(tier_caption)}</text>

  <rect x="24" y="210" width="492" height="42" rx="6" fill="#ffffff" stroke="#00766c" stroke-width="1.5"/>
  <text x="36" y="227" font-family="system-ui,-apple-system,sans-serif" font-size="10.5" font-weight="700" fill="#355956">SESSION ELECTRICITY CO2e BY SERVER LOAD (LOAD NOT PUBLISHED)</text>
  <text x="36" y="244" font-family="system-ui,-apple-system,sans-serif" font-size="12.5" font-weight="700" fill="#00665d">{e(_load_line(lbl))}</text>
  <g transform="translate(0,50)">
  <rect x="24" y="210" width="240" height="82" rx="6" fill="#ffffff" stroke="#cfd9d4"/>
  <text x="36" y="229" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="700" fill="#355956">40-CALL SESSION, DEFAULT SCENARIO</text>
  <text x="36" y="259" font-family="Georgia,serif" font-size="26" font-weight="700" fill="#00665d">{e(_fmt_g(sess['total_g_mid']))} CO2e</text>
  <text x="36" y="279" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" fill="#425b59">Range: {e(_fmt_g(sess['total_g_low']))} to {e(_fmt_g(sess['total_g_high']))} | Est. {e(cost_txt)}</text>

  <rect x="276" y="210" width="240" height="82" rx="6" fill="#ffffff" stroke="#cfd9d4"/>
  <text x="288" y="229" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="700" fill="#355956">1M OUT + 1M FRESH IN, DEFAULT</text>
  <text x="288" y="259" font-family="Georgia,serif" font-size="26" font-weight="700" fill="#183a3a">{e(_fmt_g(m1['total_g_mid']))} CO2e</text>
  <text x="288" y="279" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" fill="#425b59">Range: {e(_fmt_g(m1['total_g_low']))} to {e(_fmt_g(m1['total_g_high']))}</text>

  <text x="24" y="304" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="700" fill="#355956">DATA QUALITY (1=MEASURED, 5=DEFAULT) | MEAN {lbl.data_quality_mean:.1f} | DISCLOSED {disclosed_count}/{total_dims}</text>
  {"".join(dq_items)}

  <rect x="24" y="356" width="492" height="40" rx="5" fill="#eef3f0" stroke="#cfd9d4"/>
  <text x="34" y="372" font-family="monospace" font-size="10.5" font-weight="700" fill="#183a3a">ISO 30134-2 BOUNDARY: {e(mb_it)} -&gt; Point A | PUE cat: {e(mb_pue)}</text>
  <text x="34" y="388" font-family="system-ui,-apple-system,sans-serif" font-size="10.5" fill="#355956">{e(pb_line)}</text>

  <line x1="24" y1="408" x2="516" y2="408" stroke="#cfd9d4" stroke-width="1"/>
  <text x="24" y="426" font-family="system-ui,-apple-system,sans-serif" font-size="11" fill="#183a3a">Location-based lifecycle electricity + embodied hardware. Renewable claims not subtracted.</text>
  <text x="24" y="444" font-family="system-ui,-apple-system,sans-serif" font-size="11" fill="#425b59">Not a metered GHG certificate. Ranges are conditional sensitivity bands, not confidence intervals.</text>
  <text x="24" y="466" font-family="monospace" font-size="10.5" fill="#425b59">Gramly v{e(lbl.estimator_version)} | Spec v{e(lbl.spec_version)} | Grid {e(lbl.grid_vintage)} | Hash {e(lbl.provenance_hash)}</text>
  <text x="24" y="484" font-family="system-ui,-apple-system,sans-serif" font-size="10.5" fill="#00675e">https://fiacrerougieux.github.io/gramly/label.html</text>
  </g>
</svg>
"""


def render_label_markdown(lbl: EndpointLabel) -> str:
    """Render a copy-pasteable Markdown Endpoint Carbon Label (zero em-dashes)."""
    sess = lbl.per_coding_session
    m1 = lbl.per_1m_uncached
    m1c = lbl.per_1m_cached_90pct
    tier_str = (
        f"Tier {lbl.disclosure['tier']} ({lbl.disclosure['points']}/{lbl.disclosure['max_points']}, {lbl.disclosure['share_pct']}%)"
        if lbl.disclosure.get("tier")
        else "Ungraded"
    )
    lines = [
        f"### AI Endpoint Carbon Label: `{lbl.model}` on **{lbl.provider}**",
        "",
        f"> **{lbl.statement}**" + (" **Closed-model parameter tier assumed.**" if lbl.size_assumed else ""),
        "",
        f"**Session electricity by server load** (providers do not publish the load): {_load_line(lbl)}",
        "",
        "| Default scenario | Low | Mid | High | Notes |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| **40-call coding session** (800k in @ 90% cached, 12k out) | {_fmt_g(sess['total_g_low'])} | **{_fmt_g(sess['total_g_mid'])}** | {_fmt_g(sess['total_g_high'])} | {sess['meter_kwh_mid'] * 1000:.2f} Wh meter"
        + (f"; est. ${lbl.cost_usd_per_coding_session:.3f}" if lbl.cost_usd_per_coding_session is not None else "")
        + " |",
        f"| **1M output + 1M fresh input** (0% cached) | {_fmt_g(m1['total_g_low'])} | **{_fmt_g(m1['total_g_mid'])}** | {_fmt_g(m1['total_g_high'])} | {m1['meter_kwh_mid']:.3f} kWh meter |",
        f"| **1M output + 1M cached input** (90% cached) | {_fmt_g(m1c['total_g_low'])} | **{_fmt_g(m1c['total_g_mid'])}** | {_fmt_g(m1c['total_g_high'])} | {m1c['meter_kwh_mid']:.3f} kWh meter |",
    ]
    if lbl.pareto_swebench and lbl.pareto_swebench.get("g_per_solved_pjm") is not None:
        lines.append(
            f"| **SWE-bench Verified solved task (PJM reference)** | n/a | **{lbl.pareto_swebench['g_per_solved_pjm']:.2f} g** | n/a | "
            f"{lbl.pareto_swebench['resolve_rate_pct']:.1f}% resolve rate |"
        )
    lines.extend([
        "",
        f"- **Disclosure tier:** {tier_str}",
        f"- **Energy method & ISO 30134-2 boundary:** `{lbl.energy_method}` (`{lbl.meter_boundary.get('it_boundary', 'unknown')}` -> Point A utility; PUE cat `{lbl.meter_boundary.get('pue_category', 'undisclosed')}`; rack `{lbl.rack_profile}`)",
        f"- **Data quality (1 = measured, 5 = default):** mean `{lbl.data_quality_mean:.1f}`, worst `{lbl.data_quality_worst}` "
        + "(" + ", ".join(f"{k}={v}" for k, v in lbl.data_quality.items()) + ")",
        f"- **Provenance:** Gramly `v{lbl.estimator_version}` · spec `{lbl.spec_version}` · grid vintage `{lbl.grid_vintage}` · hash `{lbl.provenance_hash}`",
        "",
        "| Input dimension | Status | Value | Basis |",
        "| :--- | :--- | :--- | :--- |",
    ])
    for item in lbl.disclosed_vs_modelled:
        lines.append(f"| {item['field']} | `{item['status']}` | {item['value']} | {item['basis']} |")
    return "\n".join(lines) + "\n"


def render_label_text(lbl: EndpointLabel, *, quiet: bool = False) -> str:
    """Render a terminal summary card (or one-line quiet output)."""
    sess = lbl.per_coding_session
    tier = lbl.disclosure.get("tier") or "ungraded"
    if quiet:
        return (
            f"{lbl.model} @ {lbl.provider} ({','.join(lbl.zones[:2])}): "
            f"{_fmt_g(sess['total_g_low'])}-{_fmt_g(sess['total_g_high'])} CO2e/session "
            f"(mid {_fmt_g(sess['total_g_mid'])}, tier {tier}, DQ {lbl.data_quality_mean:.1f}/5, hash {lbl.provenance_hash})"
        )
    lines = [
        f"AI Endpoint Carbon Label: {lbl.model} @ {lbl.provider}",
        f"  Status:     {'SIZE ASSUMED - ' if lbl.size_assumed else ''}{lbl.statement}",
        f"  Zones:      {', '.join(lbl.zones)} (grid {lbl.grid_g_per_kwh['mid']:.0f} gCO2e/kWh, {lbl.location_confidence})",
        f"  Infra:      hardware={lbl.hardware} ({lbl.rack_profile}), PUE={lbl.pue_band[1]:.2f} ({lbl.pue_band[0]:.2f}-{lbl.pue_band[2]:.2f}), regime={lbl.serving_regime}",
        f"  Boundary:   {lbl.energy_method} | ISO 30134-2 {lbl.meter_boundary.get('it_boundary', 'unknown')} -> Point A (PUE cat {lbl.meter_boundary.get('pue_category', 'undisclosed')})",
        f"  Disclosure: tier {tier} | data quality mean {lbl.data_quality_mean:.1f}/5 (worst {lbl.data_quality_worst}/5)",
        f"  By load:    {_load_line(lbl)} (electricity, per 40-call coding session)",
        f"  Default:    {_fmt_g(sess['total_g_mid'])} CO2e ({_fmt_g(sess['total_g_low'])} to {_fmt_g(sess['total_g_high'])}) per 40-call coding session",
        f"  Per 1M tok: {_fmt_g(lbl.per_1m_uncached['total_g_mid'])} CO2e (1M out + 1M fresh in) | {_fmt_g(lbl.per_1m_cached_90pct['total_g_mid'])} (90% cached)",
        f"  Provenance: Gramly v{lbl.estimator_version} | grid {lbl.grid_vintage} | hash {lbl.provenance_hash}",
    ]
    return "\n".join(lines)


def render_rfp_markdown(comp: dict[str, Any]) -> str:
    """Render a multi-endpoint RFP comparison table in Markdown (zero em-dashes)."""
    lines = [
        f"## AI Endpoint RFP Carbon Comparison: `{comp['model']}`",
        "",
        f"> **{comp['statement']}**",
        "",
        f"**Decision check:** {comp['decision_verdict']}",
        "",
        "| Rank | Provider | Zones | Tier | DQ (mean/worst) | Grid mid (g/kWh) | PUE | Session CO2e (low / mid / high) | Separation vs. #1 |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in comp["rows"]:
        zstr = ", ".join(r["zones"][:3]) + (f" (+{len(r['zones']) - 3})" if len(r["zones"]) > 3 else "")
        band = f"{_fmt_g(r['session_g_low'])} / **{_fmt_g(r['session_g_mid'])}** / {_fmt_g(r['session_g_high'])}"
        lines.append(
            f"| {r['rank']} | **{r['provider']}** | {zstr} | {r['disclosure_tier']} | "
            f"{r['data_quality_mean']:.1f} / {r['data_quality_worst']} | {r['grid_mid_g_per_kwh']:.0f} | "
            f"{r['pue_mid']:.2f} | {band} | `{r['comparison_status']}` |"
        )
    lines.append("")
    lines.append(f"*Reference workload:* {comp['session_reference']['label']}. Location-based lifecycle grid electricity plus amortised hardware embodied emissions.")
    return "\n".join(lines) + "\n"


def render_rfp_csv(comp: dict[str, Any]) -> str:
    """Render a multi-endpoint RFP comparison sheet as CSV."""
    buf = io.StringIO()
    cols = [
        "rank",
        "model",
        "provider",
        "zones",
        "hardware",
        "disclosure_tier",
        "data_quality_mean",
        "data_quality_worst",
        "grid_mid_g_per_kwh",
        "pue_mid",
        "session_g_low",
        "session_g_mid",
        "session_g_high",
        "per_1m_uncached_g_mid",
        "session_kwh_mid",
        "comparison_status",
        "provenance_hash",
    ]
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in comp["rows"]:
        w.writerow([
            r["rank"],
            comp["model"],
            r["provider"],
            ";".join(r["zones"]),
            r["hardware"],
            r["disclosure_tier"],
            r["data_quality_mean"],
            r["data_quality_worst"],
            r["grid_mid_g_per_kwh"],
            r["pue_mid"],
            r["session_g_low"],
            r["session_g_mid"],
            r["session_g_high"],
            r["per_1m_uncached_g_mid"],
            r["session_kwh_mid"],
            r["comparison_status"],
            r["provenance_hash"],
        ])
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="grams-label",
        description="Generate appliance-style AI Endpoint Carbon Labels (SVG, JSON, Markdown) and RFP comparisons.",
    )
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    ap.add_argument("model", help="Model ID (e.g. deepseek/deepseek-r1, minimax/minimax-m2.5, openai/gpt-oss-120b)")
    ap.add_argument("--provider", help="Provider name from data/provider_zones.json (e.g. DeepInfra, 'Amazon Bedrock')")
    ap.add_argument("--zone", action="append", default=[], help="Grid zone or cloud region override (repeatable, e.g. aws:eu-north-1, FR)")
    ap.add_argument("--endpoint-tag", help="Use a provider’s listed region and its location evidence (e.g. azure/global)")
    ap.add_argument("--hardware", help="Accelerator override (e.g. h100, h200, b200, gb200)")
    ap.add_argument("--pue", type=float, help="Facility PUE override (>= 1.0)")
    ap.add_argument("--regime", default="single_node", choices=sorted(tc.SERVING_REGIME_BATCH), help="Serving concurrency regime")
    ap.add_argument("--total-b", type=float, help="Override total parameters (billions)")
    ap.add_argument("--active-b", type=float, help="Override active parameters (billions)")
    ap.add_argument("--assume-closed-size", action="store_true", help="Opt into documented closed-model size tier assumptions")
    ap.add_argument("--rfp", metavar="ENDPOINTS", help="Compare comma-separated endpoints as an RFP sheet (e.g. 'Amazon Bedrock:aws:eu-north-1,DeepInfra,Together')")
    ap.add_argument("--svg", action="store_true", help="Emit an appliance-style SVG label (single endpoint)")
    ap.add_argument("--markdown", action="store_true", help="Emit Markdown card or RFP table")
    ap.add_argument("--csv", action="store_true", help="Emit CSV table (for --rfp mode)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument("-o", "--out", help="Write output to file instead of stdout")
    ap.add_argument("--online", action="store_true", help="Allow live grid lookups (default: offline annual averages)")
    ap.add_argument("-q", "--quiet", action="store_true", help="Print a concise one-line summary")
    args = ap.parse_args(argv)

    if args.pue is not None and args.pue < 1.0:
        ap.error("--pue must be >= 1.0")
    if not args.rfp and not args.provider:
        ap.error("specify --provider (for one label) or --rfp (to compare endpoints)")
    if args.endpoint_tag and args.rfp:
        ap.error("--endpoint-tag applies to one provider only")

    try:
        if args.rfp:
            specs = [s.strip() for s in args.rfp.split(",") if s.strip()]
            comp = compare_endpoints(
                args.model,
                specs,
                hardware=args.hardware,
                regime=args.regime,
                total_b=args.total_b,
                active_b=args.active_b,
                allow_closed_size_assumptions=args.assume_closed_size,
                offline=not args.online,
            )
            if args.json:
                rendered = json.dumps(comp, indent=2, ensure_ascii=False) + "\n"
            elif args.csv:
                rendered = render_rfp_csv(comp)
            elif args.quiet:
                top = comp["rows"][0]
                rendered = (
                    f"{comp['model']} RFP: best={top['provider']} ({_fmt_g(top['session_g_mid'])}/session) | "
                    f"{comp['decision_verdict']}\n"
                )
            else:
                rendered = render_rfp_markdown(comp)
        else:
            lbl = endpoint_label(
                args.model,
                args.provider,
                zones=args.zone or None,
                endpoint_tag=args.endpoint_tag,
                hardware=args.hardware,
                pue=args.pue,
                regime=args.regime,
                total_b=args.total_b,
                active_b=args.active_b,
                allow_closed_size_assumptions=args.assume_closed_size,
                offline=not args.online,
            )
            if args.svg:
                rendered = render_label_svg(lbl)
            elif args.json:
                rendered = json.dumps(lbl.to_dict(), indent=2, ensure_ascii=False) + "\n"
            elif args.markdown:
                rendered = render_label_markdown(lbl)
            else:
                rendered = render_label_text(lbl, quiet=args.quiet) + "\n"
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, tc.FootprintError) as exc:
        print(f"grams-label: {exc}", file=sys.stderr)
        return 1

    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        if not args.quiet:
            print(f"Wrote {out_path}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
