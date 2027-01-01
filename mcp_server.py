"""Read-only, offline Model Context Protocol (MCP) stdio server for grams-per-token (Gramly).

Lets coding agents and MCP clients (Claude Code, Cursor, Codex, Antigravity) query Gramly's
offline carbon estimator, provider/model catalog, configuration comparator, and usage-reduction
advisor over newline-delimited JSON-RPC 2.0 on stdin/stdout.

Security and privacy guarantees:
- Strictly read-only: no shell execution, no file writes, and no filesystem traversal.
- Strictly offline: every tool runs inside ``grid.offline_mode(True)`` (zero network calls).
- Standard library only: zero third-party runtime dependencies.
- Epistemic honesty: every estimate returns explicit low/mid/high sensitivity bands,
  location confidence, and a reminder that figures are modelled scenarios, not meter readings.

Configure in an MCP client (e.g. Claude Code / Cursor):
    {
      "mcpServers": {
        "gramly": {
          "command": "grams-mcp"
        }
      }
    }

Or without installing the Python package:
    {
      "mcpServers": {
        "gramly": {
          "command": "npx",
          "args": ["-y", "@gramly/cli", "mcp"]
        }
      }
    }
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import advisor, grid, otel, report
    from . import token_carbon as tc
else:  # run from a checkout
    import advisor
    import grid
    import otel
    import report
    import token_carbon as tc

__all__ = [
    "SUPPORTED_PROTOCOLS",
    "DEFAULT_PROTOCOL_VERSION",
    "TOOL_DEFINITIONS",
    "RESOURCE_DEFINITIONS",
    "config_snippet",
    "call_tool",
    "read_resource",
    "handle_message",
    "serve_stdio",
    "main",
]

SUPPORTED_PROTOCOLS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
MAX_MESSAGE_BYTES = 2 * 1024 * 1024  # 2 MiB guard against oversized stdin payloads

_CAVEAT = (
    "Modelled sensitivity scenario, not a wall-plug measurement. "
    f"Against whole-server AC meters: {tc.WALL_CHECK}. "
    "Do not use for formal GHG accounting."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "estimate_footprint",
        "description": (
            "Estimate operational and embodied CO2e (low/mid/high g) and energy (Wh) for one LLM "
            "request offline using annual grid averages. Closed models (Claude, GPT, Gemini, Grok) "
            "require explicit total_b/active_b or allow_closed_size_assumptions=true."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Model id, e.g. meta-llama/llama-3.3-70b-instruct or claude-sonnet-4-6"},
                "prompt_tokens": {"type": "integer", "minimum": 0, "description": "Total input/prompt tokens (including cached)"},
                "output_tokens": {"type": "integer", "minimum": 0, "description": "Output/completion tokens"},
                "cached_tokens": {"type": "integer", "minimum": 0, "default": 0, "description": "Prompt cache-read tokens"},
                "cache_write_tokens": {"type": "integer", "minimum": 0, "default": 0, "description": "Prompt cache-write tokens"},
                "reasoning_tokens": {"type": "integer", "minimum": 0, "default": 0, "description": "Reasoning/thinking output tokens"},
                "provider": {"type": "string", "description": "Provider name from data/provider_zones.json, e.g. DeepInfra, Anthropic, Amazon Bedrock"},
                "zones": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Explicit Electricity Maps zone codes, e.g. ['FR'] or ['US-VA']",
                },
                "hardware": {"type": "string", "description": "Optional accelerator override, e.g. h100, h200, b200, gb200, mi355x"},
                "quantization": {"type": "string", "description": "Optional weight precision override, e.g. fp8, fp4, bf16"},
                "serving_regime": {
                    "type": "string",
                    "enum": sorted(tc.SERVING_REGIME_BATCH),
                    "default": "single_node",
                    "description": "Serving concurrency regime",
                },
                "batch": {"type": "integer", "minimum": 1, "description": "Optional explicit serving concurrency override"},
                "gpus": {"type": "integer", "enum": list(tc.GPU_COUNTS),
                         "description": "Optional number of GPUs one copy of the model is split across"},
                "speculative": {
                    "type": "string",
                    "enum": sorted(tc.SPECULATIVE_MODES),
                    "default": "none",
                    "description": "Optional speculative decoding mode",
                },
                "total_b": {"type": "number", "exclusiveMinimum": 0, "description": "Total parameters in billions (required for unlisted/closed models unless allow_closed_size_assumptions=true)"},
                "active_b": {"type": "number", "exclusiveMinimum": 0, "description": "Active parameters in billions (for MoE models)"},
                "allow_closed_size_assumptions": {
                    "type": "boolean",
                    "default": False,
                    "description": "Opt in to data/closed_model_sizes.json tier ranges for closed models",
                },
                "include_training": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include separate amortised training CO2e line when published",
                },
            },
            "required": ["model", "prompt_tokens", "output_tokens"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "estimate_response",
        "description": (
            "Estimate CO2e directly from a raw OpenAI, Anthropic, Google Gemini, or OpenRouter "
            "API response JSON object offline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "response": {"type": "object", "description": "Raw provider API response JSON object"},
                "provider": {"type": "string", "description": "Optional provider name override"},
                "model": {"type": "string", "description": "Optional model id override"},
                "zones": {"type": "array", "items": {"type": "string"}, "description": "Optional Electricity Maps zones"},
                "allow_closed_size_assumptions": {
                    "type": "boolean",
                    "default": False,
                    "description": "Opt in to data/closed_model_sizes.json tier ranges for closed models",
                },
            },
            "required": ["response"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "compare_configurations",
        "description": (
            "Compare two LLM serving/provider/model configurations A vs B on a token workload "
            "offline, returning both footprints, midpoint ratio (A/B), delta_g_mid, and a "
            "model-based P(A < B) score."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "object", "description": "Configuration A (same fields as estimate_footprint)"},
                "b": {"type": "object", "description": "Configuration B (same fields as estimate_footprint)"},
                "include_embodied": {"type": "boolean", "default": True, "description": "Compare operational + embodied (default true) or operational only"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "lookup_model_and_provider",
        "description": (
            "Inspect Gramly's curated offline catalog for a model (published parameter counts, "
            "closed-model tier if any) and/or provider (candidate grid zones, location confidence, "
            "hardware priors, PUE, disclosure score)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Optional model id to inspect"},
                "provider": {"type": "string", "description": "Optional provider name to inspect"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "analyze_usage_records",
        "description": (
            "Run Gramly's reduction advisor offline on an in-memory list of OpenRouter or "
            "normalised call records and return ranked physical CO2e reduction levers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                    "description": "Array of OpenRouter generation or normalised usage records",
                },
                "task": {"type": "string", "enum": sorted(advisor.DEFAULT_MIN_QUALITY), "default": "coding"},
                "min_quality": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning_cap": {"type": "integer", "minimum": 0, "default": 4000},
                "context_cap": {"type": "integer", "minimum": 0, "default": 16000},
                "serving_regime": {"type": "string", "enum": sorted(tc.SERVING_REGIME_BATCH), "default": "single_node"},
                "include_embodied": {"type": "boolean", "default": False},
            },
            "required": ["records"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
]

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "gramly://methodology/limits",
        "name": "Gramly epistemic limits and scope",
        "description": "Summary of what Gramly models, wall-validation caveats, and excluded scopes.",
        "mimeType": "text/plain",
    },
    {
        "uri": "gramly://catalog/summary",
        "name": "Gramly offline catalog summary",
        "description": "Counts of known open-weight models, providers, zones, serving regimes, and chip families.",
        "mimeType": "application/json",
    },
]


def _fp_to_dict(fp: tc.Footprint, *, size_assumed: bool = False, include_training: bool = False) -> dict[str, Any]:
    zone_codes = sorted({str(z.get("zone", "")) for z in fp.zones if z.get("zone")})
    out: dict[str, Any] = {
        "model": fp.model,
        "provider": fp.provider,
        "tokens_in": fp.tokens_in,
        "tokens_in_cached": fp.tokens_in_cached,
        "tokens_out": fp.tokens_out,
        "tokens_reasoning": fp.tokens_reasoning,
        "energy_method": fp.provenance.get("energy_method"),
        "meter_boundary": fp.provenance.get("meter_boundary"),
        "power_breakdown": fp.power_breakdown,
        "energy_wh": round(fp.energy_wh, 6),
        "energy_wh_low": round(fp.energy_wh_low, 6),
        "energy_wh_high": round(fp.energy_wh_high, 6),
        "usage_g_low": round(fp.usage_g_low, 6),
        "usage_g_mid": round(fp.usage_g_mid, 6),
        "usage_g_high": round(fp.usage_g_high, 6),
        "embodied_g_low": round(fp.embodied_g_low, 6),
        "embodied_g": round(fp.embodied_g, 6),
        "embodied_g_high": round(fp.embodied_g_high, 6),
        "load_scenarios": fp.load_scenarios(),
        "load_scenarios_note": "At the middle grid and cooling figures. The provider's sites can be cleaner or dirtier.",
        "load_scenario_note": tc.LOAD_SCENARIO_NOTE,
        "total_g_low": round(fp.usage_g_low + fp.embodied_g_low, 6),
        "total_g_mid": round(fp.usage_g_mid + fp.embodied_g, 6),
        "total_g_high": round(fp.usage_g_high + fp.embodied_g_high, 6),
        "g_per_out_token_mid": round(fp.g_per_out_token_mid, 8) if fp.g_per_out_token_mid is not None else None,
        "pue": round(fp.pue, 4),
        "zones": zone_codes,
        "location_confidence": fp.location_confidence,
        "size_assumed": size_assumed,
        "data_quality": fp.data_quality,
        "notes": list(fp.notes),
        "estimator_version": tc.__version__,
        "is_modelled": True,
        "caveat": _CAVEAT,
    }
    if include_training and fp.training is not None:
        out["training"] = fp.training
    return out


def _estimate_cfg(args: dict[str, Any]) -> tuple[tc.Footprint, bool]:
    model = args.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    prompt_tokens = args.get("prompt_tokens")
    output_tokens = args.get("output_tokens")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 0:
        raise ValueError("prompt_tokens must be a non-negative integer")
    if not isinstance(output_tokens, int) or isinstance(output_tokens, bool) or output_tokens < 0:
        raise ValueError("output_tokens must be a non-negative integer")

    cached_tokens = args.get("cached_tokens", 0)
    cache_write_tokens = args.get("cache_write_tokens", 0)
    reasoning_tokens = args.get("reasoning_tokens", 0)
    for name, val in (
        ("cached_tokens", cached_tokens),
        ("cache_write_tokens", cache_write_tokens),
        ("reasoning_tokens", reasoning_tokens),
    ):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    gen: dict[str, Any] = {
        "model": model.strip(),
        "native_tokens_prompt": prompt_tokens,
        "native_tokens_completion": output_tokens,
        "native_tokens_cached": cached_tokens,
    }
    if cache_write_tokens > 0:
        gen["native_tokens_cache_write"] = cache_write_tokens
    if reasoning_tokens > 0:
        gen["native_tokens_reasoning"] = reasoning_tokens
    provider = args.get("provider")
    if isinstance(provider, str) and provider.strip():
        gen["provider_name"] = provider.strip()

    kw: dict[str, Any] = {}
    zones = args.get("zones")
    if zones is not None:
        if not isinstance(zones, list) or not all(isinstance(z, str) and z.strip() for z in zones):
            raise ValueError("zones must be a list of non-empty zone code strings")
        kw["zones"] = [z.strip() for z in zones]
    for k in ("hardware", "quantization", "serving_regime", "speculative"):
        if args.get(k) is not None:
            kw[k] = args[k]
    for k in ("batch", "gpus", "total_b", "active_b"):
        if args.get(k) is not None:
            kw[k] = args[k]

    allow_closed = bool(args.get("allow_closed_size_assumptions", False))
    with grid.offline_mode(True):
        return otel._estimate_with_optional_closed_size(
            gen,
            offline=True,
            allow_closed_size_assumptions=allow_closed,
            footprint_kwargs=kw,
        )


def _prob_a_less_than_b(a_lo: float, a_mid: float, a_hi: float, b_lo: float, b_mid: float, b_hi: float) -> float:
    """Model-based log-normal overlap score P(A < B) from 5-95% sensitivity bands."""
    if a_mid <= 0 or b_mid <= 0:
        return 0.5
    def spread(lo: float, mid: float, hi: float) -> float:
        # The wider side, as in router._paired_log_sigma. An open bound cannot support a comparison.
        return max(math.log(mid / lo), math.log(hi / mid)) / 1.645 if 0 < lo <= mid <= hi < math.inf else math.inf

    sigma = math.hypot(spread(a_lo, a_mid, a_hi), spread(b_lo, b_mid, b_hi))
    if not math.isfinite(sigma):
        return 0.5
    diff = math.log(b_mid / a_mid)
    if sigma < 1e-9:
        return 1.0 if diff > 1e-9 else (0.0 if diff < -1e-9 else 0.5)
    return round(0.5 * (1.0 + math.erf(diff / (sigma * math.sqrt(2.0)))), 4)


def _tool_estimate_footprint(args: dict[str, Any]) -> dict[str, Any]:
    fp, assumed = _estimate_cfg(args)
    return _fp_to_dict(fp, size_assumed=assumed, include_training=bool(args.get("include_training", False)))


def _tool_estimate_response(args: dict[str, Any]) -> dict[str, Any]:
    response = args.get("response")
    if not isinstance(response, dict):
        raise ValueError("response must be a JSON object")
    provider = args.get("provider")
    model = args.get("model")
    zones = args.get("zones")
    kw: dict[str, Any] = {}
    if zones is not None:
        if not isinstance(zones, list) or not all(isinstance(z, str) and z.strip() for z in zones):
            raise ValueError("zones must be a list of non-empty zone code strings")
        kw["zones"] = [z.strip() for z in zones]

    gen, usage = tc.normalize_response(
        response,
        provider=str(provider) if isinstance(provider, str) and provider.strip() else None,
        model=str(model) if isinstance(model, str) and model.strip() else None,
    )
    if usage:
        kw["usage"] = usage
    allow_closed = bool(args.get("allow_closed_size_assumptions", False))
    with grid.offline_mode(True):
        fp, assumed = otel._estimate_with_optional_closed_size(
            gen,
            offline=True,
            allow_closed_size_assumptions=allow_closed,
            footprint_kwargs=kw,
        )
    return _fp_to_dict(fp, size_assumed=assumed)


def _tool_compare_configurations(args: dict[str, Any]) -> dict[str, Any]:
    cfg_a = args.get("a")
    cfg_b = args.get("b")
    if not isinstance(cfg_a, dict) or not isinstance(cfg_b, dict):
        raise ValueError("Both 'a' and 'b' configuration objects are required")
    include_embodied = bool(args.get("include_embodied", True))
    fp_a, ass_a = _estimate_cfg(cfg_a)
    fp_b, ass_b = _estimate_cfg(cfg_b)

    a_lo = fp_a.usage_g_low + (fp_a.embodied_g_low if include_embodied else 0.0)
    a_mid = fp_a.usage_g_mid + (fp_a.embodied_g if include_embodied else 0.0)
    a_hi = fp_a.usage_g_high + (fp_a.embodied_g_high if include_embodied else 0.0)
    b_lo = fp_b.usage_g_low + (fp_b.embodied_g_low if include_embodied else 0.0)
    b_mid = fp_b.usage_g_mid + (fp_b.embodied_g if include_embodied else 0.0)
    b_hi = fp_b.usage_g_high + (fp_b.embodied_g_high if include_embodied else 0.0)

    ratio = round(a_mid / b_mid, 4) if b_mid > 0 else None
    delta = round(a_mid - b_mid, 6)
    p_a_lt_b = _prob_a_less_than_b(a_lo, a_mid, a_hi, b_lo, b_mid, b_hi)
    check = tc.load_check(min(a_mid, b_mid), max(a_mid, b_mid)) if fp_a.load_scenarios() and fp_b.load_scenarios() else None
    apart = bool(a_hi < b_lo or b_hi < a_lo) and max(p_a_lt_b, 1 - p_a_lt_b) >= 0.85
    unusable = any(fp.provenance.get("grid_missing_zones") or (fp.provenance.get("implied_gpu_power_share") or 0) > 1
                   for fp in (fp_a, fp_b))
    clear = ("a" if a_mid < b_mid else "b") if apart and not unusable and check and check["holds_at_moderate_load"] else None
    return {
        "include_embodied": include_embodied,
        "a": _fp_to_dict(fp_a, size_assumed=ass_a),
        "b": _fp_to_dict(fp_b, size_assumed=ass_b),
        "delta_g_mid": delta,
        "ratio_a_over_b_mid": ratio,
        "p_a_less_than_b": p_a_lt_b,
        "clear_winner": clear,
        "clear_winner_note": "null means we don't name one: the ranges overlap, the score is under 0.85, a provider has sites with "
                             "no grid data, an estimate needs more power than its chips can draw, or server load could reverse "
                             "the order or has not been measured on these chips. This is stricter than the router.",
        "load_check": check,
        "load_check_note": "flip_ratio: how many times more energy per token the lower option would need, because its server is quieter, to lose its lead.",
        "note": "p_a_less_than_b is a model-based sensitivity score assuming independent bands, not a calibrated probability.",
    }


def _tool_lookup(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"estimator_version": tc.__version__}
    model = args.get("model")
    provider = args.get("provider")
    if not model and not provider:
        raise ValueError("Provide at least one of 'model' or 'provider'")

    if isinstance(model, str) and model.strip():
        raw_m = model.strip()
        canon_m = otel._canonicalize_model_for_gen({"model": raw_m, "provider_name": provider})
        published = report.is_published(canon_m)
        info: dict[str, Any] = {"query": raw_m, "canonical": canon_m, "published_size": published}
        if canon_m in tc.MODELS:
            row = tc.MODELS[canon_m]
            info["total_b"] = row[0]
            info["active_b"] = row[1]
            info["architecture"] = "moe" if row[1] < row[0] else "dense"
        else:
            tier = report.size_tier(canon_m)
            info["closed_size_tier"] = tier
            info["closed_tier_pairs_b"] = report.tier_pairs(tier, canon_m)
        out["model"] = info

    if isinstance(provider, str) and provider.strip():
        raw_p = provider.strip()
        mapped_p = otel._map_provider(raw_p) or raw_p
        with grid.offline_mode(True):
            pz = tc.provider_zones(mapped_p)
        zones, confidence = (list(pz[0]), pz[1]) if pz is not None else ([], "unknown")
        raw_entry = tc.PROVIDER_ZONES.get(mapped_p)
        (pue_lo, pue_mid, pue_hi), pue_source = tc.provider_pue_band(mapped_p)
        p_info: dict[str, Any] = {
            "query": raw_p,
            "provider": mapped_p,
            "known": isinstance(raw_entry, dict),
            "zones": list(zones),
            "confidence": confidence,
            "pue": round(pue_mid, 4),
            "pue_band": [round(pue_lo, 4), round(pue_mid, 4), round(pue_hi, 4)],
            "pue_source": pue_source,
        }
        if isinstance(raw_entry, dict):
            if raw_entry.get("pue_class"):
                p_info["pue_class"] = raw_entry["pue_class"]
            if raw_entry.get("evidence_date"):
                p_info["evidence_date"] = raw_entry["evidence_date"]
            if raw_entry.get("basis"):
                p_info["basis"] = raw_entry["basis"]
        out["provider"] = p_info
    return out


def _tool_analyze_usage_records(args: dict[str, Any]) -> dict[str, Any]:
    records = args.get("records")
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("records must be a non-empty list of JSON objects")
    with grid.offline_mode(True):
        rep = advisor.analyze_logs(
            records,
            task=str(args.get("task", "coding")),
            min_quality=args.get("min_quality"),
            reasoning_cap=int(args.get("reasoning_cap", 4000)),
            context_cap=int(args.get("context_cap", 16000)),
            serving_regime=str(args.get("serving_regime", "single_node")),
            live_grid=False,
            include_embodied=bool(args.get("include_embodied", False)),
        )
    return {**asdict(rep), "is_modelled": True, "caveat": _CAVEAT}


_TOOL_HANDLERS = {
    "estimate_footprint": _tool_estimate_footprint,
    "estimate_response": _tool_estimate_response,
    "compare_configurations": _tool_compare_configurations,
    "lookup_model_and_provider": _tool_lookup,
    "analyze_usage_records": _tool_analyze_usage_records,
}


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke a named MCP tool and return an MCP ``tools/call`` result payload."""
    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        return {
            "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}],
            "isError": True,
        }
    try:
        result = handler(dict(arguments or {}))
    except (ValueError, KeyError, TypeError) as e:
        return {
            "content": [{"type": "text", "text": json.dumps({"error": str(e)})}],
            "isError": True,
        }
    return {
        "content": [{"type": "text", "text": json.dumps(result, indent=2, sort_keys=False)}],
        "structuredContent": result,
        "isError": False,
    }


def read_resource(uri: str) -> dict[str, Any]:
    """Read one of Gramly's built-in read-only MCP resources."""
    if uri == "gramly://methodology/limits":
        gaps_path = Path(__file__).resolve().parent / "data" / "boundary_gaps.json"
        gap_lines: list[str] = []
        if gaps_path.exists():
            gaps = json.loads(gaps_path.read_text(encoding="utf-8")).get("gaps", [])
            if gaps:
                gap_lines.append("")
                gap_lines.append("Boundary & exclusion gap table (not counted | rough magnitude | bias direction):")
                for g in gaps:
                    gap_lines.append(
                        f"- {g['item']} ({g['status']}): {g['magnitude']} | Bias: {g['bias_label']}"
                    )
        text = (
            f"grams-per-token (Gramly) {tc.__version__} methodology limits:\n"
            "- Modelled sensitivity scenarios assuming single-node shared API concurrency (B=16-256, default B=64), "
            "not wall-plug measurements.\n"
            f"- Against whole-server AC meters: {tc.WALL_CHECK} "
            "(reports/MLPerf power validation.md, reports/Light load validation.md).\n"
            "- Scope: operational inference electricity (with idle headroom and PUE) plus 5-year "
            "amortised server embodied hardware. Excludes cooling water, networks, end-user devices, "
            "and model training (opt-in separate line).\n"
            "- Closed models (Claude, GPT, Gemini, Grok) have no published parameter counts; "
            "pass total_b/active_b explicitly or opt into data/closed_model_sizes.json tier ranges.\n"
            "- Offline mode uses annual zone carbon intensities (data/annual_intensity.json).\n"
            + ("\n".join(gap_lines) + "\n" if gap_lines else "")
        )
        return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]}
    if uri == "gramly://catalog/summary":
        payload = {
            "estimator_version": tc.__version__,
            "open_weight_models": len(tc.MODELS),
            "providers": len([k for k in tc.PROVIDER_ZONES if not k.startswith("_")]),
            "serving_regimes": sorted(tc.SERVING_REGIME_BATCH),
            "speculative_modes": sorted(tc.SPECULATIVE_MODES),
            "offline_only": True,
        }
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(payload, indent=2)}]}
    raise KeyError(f"Unknown resource URI: {uri}")


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_message(msg: Any) -> dict[str, Any] | None:
    """Process one decoded JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _rpc_error(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object")
    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg
    if not isinstance(method, str):
        return None if is_notification else _rpc_error(req_id, -32600, "Invalid Request: missing method")

    params = msg.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return None if is_notification else _rpc_error(req_id, -32602, "Invalid params: expected object")

    if method == "notifications/initialized" or method.startswith("notifications/"):
        return None

    if method == "initialize":
        requested = params.get("protocolVersion")
        proto = requested if isinstance(requested, str) and requested in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL_VERSION
        result: dict[str, Any] = {
            "protocolVersion": proto,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": "grams-per-token", "version": tc.__version__},
            "instructions": (
                "Gramly estimates operational and embodied CO2e for LLM calls offline with explicit "
                "low/mid/high sensitivity bands. Always report the low-high range and note that "
                "figures are modelled scenarios, not wall-plug measurements."
            ),
        }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}

    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments")
        if not isinstance(tname, str) or not tname:
            return _rpc_error(req_id, -32602, "tools/call requires a string 'name'")
        if targs is not None and not isinstance(targs, dict):
            return _rpc_error(req_id, -32602, "tools/call 'arguments' must be an object")
        return {"jsonrpc": "2.0", "id": req_id, "result": call_tool(tname, targs)}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": RESOURCE_DEFINITIONS}}

    if method == "resources/read":
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _rpc_error(req_id, -32602, "resources/read requires a string 'uri'")
        try:
            return {"jsonrpc": "2.0", "id": req_id, "result": read_resource(uri)}
        except KeyError as e:
            return _rpc_error(req_id, -32002, str(e))

    return None if is_notification else _rpc_error(req_id, -32601, f"Method not found: {method}")


def serve_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server loop on stdin/stdout."""
    inp = sys.stdin if stdin is None else stdin
    out = sys.stdout if stdout is None else stdout
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        if len(line.encode("utf-8")) > MAX_MESSAGE_BYTES:
            resp: dict[str, Any] | None = _rpc_error(None, -32600, "Message exceeds 2 MiB limit")
        else:
            try:
                decoded = json.loads(line)
            except ValueError:
                resp = _rpc_error(None, -32700, "Parse error: invalid JSON")
            else:
                resp = handle_message(decoded)
        if resp is not None:
            out.write(json.dumps(resp, separators=(",", ":")) + "\n")
            out.flush()
    return 0


def config_snippet(command: str = "grams-mcp", args: list[str] | None = None) -> str:
    entry: dict[str, Any] = {"command": command}
    if args:
        entry["args"] = args
    return json.dumps({"mcpServers": {"gramly": entry}}, indent=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only, offline MCP stdio server for grams-per-token (Gramly)"
    )
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    ap.add_argument("--print-config", action="store_true",
                    help="print an MCP client configuration snippet and exit")
    ap.add_argument("--npx", action="store_true",
                    help="with --print-config, output the zero-install `npx -y @gramly/cli mcp` config")
    ap.add_argument("--list-tools", action="store_true",
                    help="print the exposed MCP tool schemas as JSON and exit")
    args = ap.parse_args(argv)

    if args.print_config:
        if args.npx:
            print(config_snippet("npx", ["-y", "@gramly/cli", "mcp"]))
        else:
            print(config_snippet("grams-mcp"))
        return 0
    if args.list_tools:
        print(json.dumps(TOOL_DEFINITIONS, indent=2))
        return 0
    try:
        return serve_stdio()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
