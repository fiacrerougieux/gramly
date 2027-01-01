"""advisor: physical CO2e reduction advisor for OpenRouter LLM usage logs.

Reads real OpenRouter generation logs (JSONL, JSON, or Activity CSV export) and
ranks verifiable carbon savings across physical load-reduction levers, keeping
directly verifiable physical savings separate from attributional provider/grid
shifts:

  1. Model right-sizing (physical): switch to a lower-carbon open-weight model
     that clears a task quality floor (grounded in N=500 SWE-bench Verified
     Pareto data or custom user evals).
  2. Reasoning-token diet (physical): cap runaway reasoning traces (default
     4,000-token accuracy/joule sweet spot per SIMPLE, arXiv:2611.03330).
  3. Prompt caching & session stickiness (physical): eliminate uncached repeated
     multi-turn prefixes and cache-busting mid-session provider switches.
  4. Context compaction (physical): cap long attended context lengths where
     additive KV reads (KV_BETA * K_KV * L_bar) and quadratic prefill dominate.
  5. Agent workflow shape (physical): parallelise sequential single-stream loops
     and trim excessive tool-loop turns via early stopping.
  6. Batch / flex tiers (physical): shift non-interactive bulk workloads onto
     async batch APIs (higher serving batch, lower idle overhead, ~50% cheaper).
  7. Avoidable calls (physical, observed): exact repeats of an earlier request
     (same model, same prompt hash) and session turns after the task already
     passed its acceptance check, when the logs record either.
  8. Provider & grid routing (attributional): shown separately with explicit
     capacity-backfill caveat (Scope 2 demand signal, not guaranteed abatement).

Zero third-party dependencies (Python stdlib only).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import grid
    from . import token_carbon as tc
else:  # run from a checkout
    import grid
    import token_carbon as tc

__all__ = [
    "NormalizedCall",
    "ScoredCall",
    "LeverFinding",
    "AdvisorReport",
    "QUALITY_BENCHMARKS",
    "DEFAULT_MIN_QUALITY",
    "quality_evidence",
    "validate_quality",
    "normalize_record",
    "parse_logs_text",
    "load_records",
    "analyze_logs",
    "format_report",
    "sample_agentic_logs",
    "main",
]

# Open-weight quality anchors (0.0-1.0 scale) by task domain.
# Coding scores whose source starts "SWE-bench Verified N=500 (mini-SWE-agent" are measured N=500
# resolve rates for that exact checkpoint (reports/Performance vs CO2e Pareto.md). Other coding scores
# and every reasoning/chat score are capability priors, labelled "prior" wherever they are used.
# Scores measured on a different checkpoint sit under "proxy" and are never used as this model's
# quality: pass --quality-map with a model-specific evaluation instead.
QUALITY_BENCHMARKS: dict[str, dict[str, Any]] = {
    "minimax/minimax-m2.5": {
        "coding": 0.758,
        "reasoning": 0.74,
        "chat": 0.80,
        "source": "SWE-bench Verified N=500 (mini-SWE-agent v2.0.0)",
    },
    "z-ai/glm-5": {
        "coding": 0.728,
        "reasoning": 0.73,
        "chat": 0.80,
        "source": "SWE-bench Verified N=500 (mini-SWE-agent v2.0.0)",
    },
    "moonshotai/kimi-k2.5": {
        "coding": 0.708,
        "reasoning": 0.72,
        "chat": 0.80,
        "source": "SWE-bench Verified N=500 (mini-SWE-agent v2.0.0)",
    },
    "deepseek/deepseek-r1": {
        "reasoning": 0.74,
        "chat": 0.78,
        "source": "capability prior",
        "proxy": {"model": "DeepSeek V3.2 (high)", "coding": 0.700,
                  "source": "SWE-bench Verified N=500, a different checkpoint"},
    },
    "deepseek/deepseek-chat-v3-0324": {
        "coding": 0.650,
        "reasoning": 0.65,
        "chat": 0.78,
        "source": "Open-weight 671B/37B chat baseline",
    },
    "qwen/qwen3.5-397b-a17b": {
        "coding": 0.710,
        "reasoning": 0.72,
        "chat": 0.80,
        "source": "Sparse 17B-active frontier MoE",
    },
    "qwen/qwen3-235b-a22b": {
        "coding": 0.660,
        "reasoning": 0.70,
        "chat": 0.78,
        "source": "Sparse 22B-active MoE",
    },
    "openai/gpt-oss-120b": {
        "coding": 0.640,
        "reasoning": 0.68,
        "chat": 0.76,
        "source": "Ultra-sparse 5.1B-active MoE",
    },
    "z-ai/glm-4.5": {
        "reasoning": 0.62,
        "chat": 0.74,
        "source": "capability prior",
        "proxy": {"model": "GLM 4.6", "coding": 0.554,
                  "source": "SWE-bench Verified N=500, a different checkpoint"},
    },
    "mistralai/mistral-small-3.1-24b-instruct": {
        "reasoning": 0.56,
        "chat": 0.72,
        "source": "capability prior",
        "proxy": {"model": "Devstral Small 2 24B", "coding": 0.564,
                  "source": "SWE-bench Verified N=500, a different checkpoint"},
    },
    "meta-llama/llama-3.3-70b-instruct": {
        "coding": 0.520,
        "reasoning": 0.55,
        "chat": 0.74,
        "source": "70B dense baseline",
    },
    "meta-llama/llama-3.1-405b-instruct": {
        "coding": 0.540,
        "reasoning": 0.58,
        "chat": 0.76,
        "source": "405B dense legacy flagship",
    },
    "qwen/qwen3-32b": {
        "coding": 0.580,
        "reasoning": 0.64,
        "chat": 0.75,
        "source": "32B dense reasoning/coding model",
    },
    "qwen/qwen-2.5-72b-instruct": {
        "coding": 0.500,
        "reasoning": 0.54,
        "chat": 0.72,
        "source": "72B dense general model",
    },
    "meta-llama/llama-3.1-8b-instruct": {
        "coding": 0.300,
        "reasoning": 0.35,
        "chat": 0.62,
        "source": "8B dense lightweight chat model",
    },
    "qwen/qwen3-8b": {
        "coding": 0.380,
        "reasoning": 0.48,
        "chat": 0.66,
        "source": "8B dense lightweight model",
    },
    "google/gemma-3-27b-it": {
        "coding": 0.480,
        "reasoning": 0.52,
        "chat": 0.73,
        "source": "27B dense general model",
    },
    "meta-llama/llama-4-maverick": {
        "coding": 0.600,
        "reasoning": 0.62,
        "chat": 0.76,
        "source": "400B/17B sparse MoE",
    },
}

# Measured in reports/Shared batch check.md: eight requests at once on one H100.
SHARE_NOTE = ("Savings are your calls' share of the servers. Cutting a few calls saves less at first: "
              "with eight requests on one GPU, skipping one saved a little over half its share.")

DEFAULT_MIN_QUALITY: dict[str, float] = {
    "coding": 0.70,
    "reasoning": 0.68,
    "chat": 0.72,
}

# Cleanest reference grid zone for attributional provider-routing ceiling (FI annual lifecycle).
CLEAN_REF_ZONE = "FI"
CLEAN_REF_PUE = 1.14


@dataclass
class NormalizedCall:
    idx: int
    raw_model: str
    model: str
    provider: str | None
    tokens_in: int
    tokens_out: int
    tokens_cached: int
    tokens_reasoning: int
    cost_usd: float | None = None
    created_at: str | None = None
    timestamp_s: float | None = None
    session_id: str | None = None
    quantization: str | None = None
    hardware: str | None = None
    latency_ms: float | None = None
    generation_time_ms: float | None = None
    streamed: bool = False
    batch_eligible: bool = False
    # False when the record carries no cached-token count at all. Such a call is scored as
    # uncached (the upper estimate) but is never counted as an observed cache miss.
    cache_observed: bool = True
    # Avoidable-call evidence. prompt_hash comes from a logged hash or is computed locally from the
    # logged messages/prompt (the text never leaves this process). accepted is the task's acceptance
    # outcome when the log records it; failed marks an errored or cancelled call.
    prompt_hash: str | None = None
    accepted: bool | None = None
    failed: bool = False
    # Where the call ran, as the record states it: the provider endpoint tag (e.g. "mistral/eu") and
    # the requested data region ("us", "europe"). Both go to the shared location resolver.
    endpoint_tag: str | None = None
    data_region: str | None = None
    endpoint_region: str | None = None
    workload: str | None = None


@dataclass
class ScoredCall:
    call: NormalizedCall
    energy_wh_mid: float
    energy_wh_low: float
    energy_wh_high: float
    carbon_g_mid: float
    carbon_g_low: float
    carbon_g_high: float
    embodied_g: float
    intensity_mid: float
    pue_mid: float
    zones: list[str]
    hardware_class: str
    quant_bits: int
    serving_regime: str
    batch: int
    energy_method: str
    power_limit_exceeded: bool = False


@dataclass
class LeverFinding:
    lever: str
    title: str
    kind: str  # "physical" or "attributional"
    affected_calls: int
    saved_g_mid: float
    saved_g_low: float
    saved_g_high: float
    saved_pct: float
    saved_energy_wh: float
    saved_usd: float | None
    summary: str
    recommendation: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdvisorReport:
    n_records: int
    n_scored: int
    n_excluded_closed: int
    excluded_closed_models: dict[str, int]
    task: str
    min_quality: float
    serving_regime: str
    total_tokens_in: int
    total_tokens_cached: int
    total_tokens_out: int
    total_tokens_reasoning: int
    total_energy_wh: float
    total_g_mid: float
    total_g_low: float
    total_g_high: float
    total_g_lognormal_mean: float
    total_embodied_g: float
    total_cost_usd: float | None
    combined_physical_saved_g: float
    combined_physical_saved_pct: float
    combined_physical_saved_wh: float
    attributional_grid_saved_g: float
    attributional_grid_saved_pct: float
    cost_coverage_calls: int = 0          # scored calls whose cost is known (total_cost_usd covers only these)
    n_cache_unreported: int = 0           # scored calls with no cached-token count (scored as uncached)
    load_scenarios: list[dict[str, Any]] = field(default_factory=list)   # observed electricity CO2e by server load
    cache_unreported_g_mid: float = 0.0   # how much lower the total is if those follow-up turns reused their prefix
    levers: list[LeverFinding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return max(0, int(round(float(val))))
    except (TypeError, ValueError):
        return default


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# g/solved figures come from the one Pareto results file the site and report also read (audit 4).
_PARETO_KEYS = {"minimax/minimax-m2.5": "minimax-m2.5", "z-ai/glm-5": "glm-5", "moonshotai/kimi-k2.5": "kimi-k2.5"}
try:
    _PARETO = json.loads((Path(__file__).parent / "data" / "pareto_results.json").read_text())["models"]
except (OSError, ValueError, KeyError):
    _PARETO = {}
for _m, _k in _PARETO_KEYS.items():
    if _m in QUALITY_BENCHMARKS and _k in _PARETO and _PARETO[_k].get("pjm") is not None:
        QUALITY_BENCHMARKS[_m]["swebench_g_per_solved_pjm"] = _PARETO[_k]["pjm"]


def quality_evidence(model: str, task: str) -> str | None:
    """'measured' (SWE-bench on this checkpoint), 'prior' (capability tier) or None (no score)."""
    spec = QUALITY_BENCHMARKS.get(model) or {}
    if task not in spec:
        return None
    src = str(spec.get("source", ""))
    return "measured" if (task == "coding" and src.startswith("SWE-bench Verified N=500 (mini-SWE-agent")) else "prior"


def validate_quality(model: str, q: Any) -> float:
    """A quality score is a success probability: finite and in [0, 1]."""
    qf = float(q)
    if not math.isfinite(qf) or qf < 0.0 or qf > 1.0:
        raise ValueError(f"Quality score for {model!r} must be a success probability in [0, 1], got {q!r}")
    return qf


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _parse_ts(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v / 1000.0 if v > 1e12 else v
    s = str(val).strip()
    if not s:
        return None
    try:
        num = float(s)
        return num / 1000.0 if num > 1e12 else num
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        # A naive timestamp is read as UTC, never as the machine's local time.
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return dt.timestamp()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _first_present(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def normalize_record(rec: dict[str, Any], idx: int = 0) -> NormalizedCall:
    """Normalize an OpenRouter generation JSON/CSV dict into a NormalizedCall."""
    raw_model = str(_first_present(rec, ("model", "model_permaslug", "model_id")) or "").strip()
    model = tc.resolve_model_id(raw_model) if raw_model else ""
    provider = _first_present(rec, ("provider_name", "provider", "upstream_provider"))
    provider = str(provider).strip() if provider else None

    usage = _as_dict(rec.get("usage"))
    p_det = _as_dict(usage.get("prompt_tokens_details"))
    c_det = _as_dict(usage.get("completion_tokens_details"))

    t_in = _to_int(_first_present(rec, (
        "native_tokens_prompt", "tokens_prompt", "prompt_tokens", "input_tokens",
    )) or usage.get("prompt_tokens"))
    t_out = _to_int(_first_present(rec, (
        "native_tokens_completion", "tokens_completion", "completion_tokens", "output_tokens",
    )) or usage.get("completion_tokens"))
    cached_raw = _first_present(rec, (
        "native_tokens_cached", "tokens_cached", "cached_tokens", "prompt_cache_hit_tokens",
    ))
    if cached_raw is None and p_det.get("cached_tokens") not in (None, ""):
        cached_raw = p_det.get("cached_tokens")
    # An explicit zero is an observed cold prompt; an absent count is unknown.
    cache_observed = _to_float(cached_raw) is not None
    t_cached = min(_to_int(cached_raw), t_in)
    t_reas = _to_int(_first_present(rec, (
        "native_tokens_reasoning", "tokens_reasoning", "reasoning_tokens",
    )) or c_det.get("reasoning_tokens"))
    t_reas = min(t_reas, t_out)

    cost_raw = _first_present(rec, ("total_cost", "cost_total", "cost_usd", "usage_usd"))
    if cost_raw is None and not isinstance(rec.get("usage"), dict):
        cost_raw = rec.get("usage")
    if cost_raw is None:
        cost_raw = usage.get("cost")
    cost_usd = _to_float(cost_raw)

    created = _first_present(rec, ("created_at", "timestamp", "time", "date"))
    ts_s = _parse_ts(created)
    # One normalised form for every later use: an aware UTC ISO timestamp.
    created_s = datetime.fromtimestamp(ts_s, tz=timezone.utc).isoformat() if ts_s is not None else None

    p_hash = _first_present(rec, ("prompt_hash", "request_hash", "input_hash"))
    if p_hash is None:
        body = _first_present(rec, ("messages", "prompt", "input"))
        if body not in (None, ""):
            p_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    acc_raw = _first_present(rec, ("accepted", "task_accepted", "tests_passed", "acceptance_passed"))
    accepted = None if acc_raw in (None, "") else _to_bool(acc_raw)
    failed = bool(rec.get("error")) or _to_bool(_first_present(rec, ("cancelled", "canceled", "failed")) or False)

    sess = _first_present(rec, ("session_id", "conversation_id", "trace_id", "thread_id"))
    quant = _first_present(rec, ("quantization", "precision"))
    hw = _first_present(rec, ("hardware", "gpu"))
    tag = _first_present(rec, ("endpoint_tag", "provider_tag"))
    region = _first_present(rec, ("data_region",))

    return NormalizedCall(
        idx=idx,
        raw_model=raw_model,
        model=model,
        provider=provider,
        tokens_in=t_in,
        tokens_out=t_out,
        tokens_cached=t_cached,
        tokens_reasoning=t_reas,
        cache_observed=cache_observed,
        cost_usd=cost_usd,
        created_at=created_s,
        timestamp_s=ts_s,
        session_id=str(sess).strip() if sess else None,
        quantization=str(quant).strip() if quant else None,
        hardware=str(hw).strip() if hw else None,
        latency_ms=_to_float(_first_present(rec, ("latency", "latency_ms"))),
        generation_time_ms=_to_float(_first_present(rec, ("generation_time", "generation_time_ms"))),
        streamed=_to_bool(_first_present(rec, ("streamed", "is_streamed"))),
        batch_eligible=_to_bool(_first_present(rec, ("batch_eligible", "async", "non_interactive"))),
        prompt_hash=str(p_hash).strip() if p_hash not in (None, "") else None,
        accepted=accepted,
        failed=failed,
        endpoint_tag=str(tag).strip() if tag else None,
        workload=str(rec.get("workload") or "").strip().lower() or None,
        endpoint_region=str(rec.get("endpoint_region") or "").strip().lower() or None,
        data_region=str(region).strip().lower() if region else None,
    )


def _unwrap(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Unwrap list envelopes and OpenRouter's single-generation {"data": {...}} envelope."""
    for key in ("data", "generations", "records", "items"):
        if isinstance(parsed.get(key), list):
            return [r for r in parsed[key] if isinstance(r, dict)]
    if isinstance(parsed.get("data"), dict):
        return [parsed["data"]]
    return [parsed]


def parse_logs_text(text: str, fmt: str = "auto") -> list[dict[str, Any]]:
    """Parse OpenRouter JSON, JSONL, or CSV text into a list of raw record dicts."""
    stripped = text.strip()
    if not stripped:
        return []
    if fmt == "auto":
        if stripped.startswith("[") or stripped.startswith("{"):
            # Try full JSON first, then fall back to JSONL.
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [r for r in parsed if isinstance(r, dict)]
                if isinstance(parsed, dict):
                    return _unwrap(parsed)
            except json.JSONDecodeError:
                fmt = "jsonl"
        else:
            fmt = "csv"

    if fmt == "json":
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)]
        if isinstance(parsed, dict):
            return _unwrap(parsed)
        return []

    if fmt == "jsonl":
        out: list[dict[str, Any]] = []
        for line in stripped.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.extend(_unwrap(obj) if isinstance(obj.get("data"), dict) else [obj])
        return out

    if fmt == "csv":
        reader = csv.DictReader(stripped.splitlines())
        return [dict(row) for row in reader if any(v and str(v).strip() for v in row.values())]

    raise ValueError(f"Unsupported format {fmt!r}; expected auto, json, jsonl, or csv")


def load_records(path: str | Path, fmt: str = "auto") -> list[dict[str, Any]]:
    p = Path(path)
    if fmt == "auto":
        ext = p.suffix.lower()
        if ext == ".csv":
            fmt = "csv"
        elif ext == ".jsonl":
            fmt = "jsonl"
        elif ext == ".json":
            fmt = "json"
    return parse_logs_text(p.read_text(encoding="utf-8"), fmt=fmt)


def _offline_grid_intensity(zone: str) -> dict[str, Any]:
    """Fast offline annual lifecycle intensity lookup (never touches network)."""
    try:
        resolved = grid.resolve_zone(zone, offline=True)
    except KeyError:
        return {"zone": zone, "carbonIntensity": None, "basis": None, "source": "unresolved"}
    ann = tc.ANNUAL_INTENSITY.get(resolved)
    if ann:
        return {
            "zone": resolved,
            "carbonIntensity": float(ann["intensity"]),
            "basis": ann["basis"],
            "source": f"fallback-{ann['source']}-{ann['year']}",
        }
    return {"zone": resolved, "carbonIntensity": None, "basis": None, "source": "fallback-missing"}


def _resolve_provider_grid(provider: str | None, at_iso: str | None, *,
                           live_grid: bool = False, endpoint_tag: str | None = None,
                           data_region: str | None = None, endpoint_region: str | None = None,
                           ) -> tuple[float, float, float, tuple[float, float, float], list[str]]:
    """Return (intensity_low, intensity_mid, intensity_high, pue_band, resolved_zones).

    Zones come from tc.candidate_zones, the resolver footprint() uses, so a call tagged with a
    region or endpoint resolves to the same place on both paths.
    """
    zones, conf = tc.candidate_zones(provider, endpoint_tag, data_region, at_iso, endpoint_region=endpoint_region)
    hit = conf is not None
    pue_band, _ = tc.provider_pue_band(provider, zones=zones)
    btm_spec = tc.provider_btm_spec(provider)

    grid_vals: list[dict[str, Any]] = []
    seen: set[str] = set()
    missing = False
    for z in zones:
        g = tc.grid_intensity(z, at_iso) if live_grid else _offline_grid_intensity(z)
        zk = g.get("zone") or z
        if g.get("carbonIntensity") is None:
            missing = True
            continue
        if zk in seen:
            continue
        seen.add(zk)
        grid_vals.append(g)

    if not grid_vals:
        if hit:
            raise LookupError(f"no grid data for any of {provider}'s zones ({', '.join(zones)}); "
                              "refresh the region cache or add zone data instead of substituting defaults")
        grid_vals = [_offline_grid_intensity(z) for z in tc.DEFAULT_CANDIDATES]
        grid_vals = [g for g in grid_vals if g.get("carbonIntensity") is not None]

    lows: list[float] = []
    mids: list[float] = []
    highs: list[float] = []
    for g in grid_vals:
        lo, mid, hi = tc.blend_zone_intensity(g, btm_spec, at_iso)
        lows.append(lo)
        mids.append(mid)
        highs.append(hi)
    resolved_keys = [g["zone"] for g in grid_vals]
    zw = tc.zone_weights(resolved_keys, provider)
    i_mid, _ = tc.weighted_zone_mean(resolved_keys, mids, zw)
    entry = tc.PROVIDER_ZONES.get(provider or "", {})
    if missing or (conf != "user-specified" and (entry.get("unresolved_region") or entry.get("annual_span"))):
        # The site could be anywhere in the observed range (as in tc.footprint).
        span = [a["intensity"] for a in tc.ANNUAL_INTENSITY.values()]
        lows, highs = [*lows, *span], [*highs, *span]
    return (
        min(lows),
        i_mid,
        max(highs),
        pue_band,
        resolved_keys,
    )


def _score_call_variant(
    call: NormalizedCall,
    *,
    model: str | None = None,
    provider: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    tokens_cached: int | None = None,
    serving_regime: str = "single_node",
    batch: int | None = None,
    idle_scale: float = 1.0,
    live_grid: bool = False,
    include_embodied: bool = False,
    grid_cache: dict[tuple, tuple[float, float, float, tuple[float, float, float], list[str]]] | None = None,
    override_grid: tuple[float, float, float, tuple[float, float, float], list[str]] | None = None,
) -> ScoredCall:
    """Compute carbon footprint for a call or counterfactual variant using token_carbon physics."""
    mdl = model or call.model
    prov = call.provider if provider is None else provider
    total_b, active_b = tc.MODELS[mdl]
    t_in = call.tokens_in if tokens_in is None else max(0, tokens_in)
    t_out = call.tokens_out if tokens_out is None else max(0, tokens_out)
    t_cached = call.tokens_cached if tokens_cached is None else max(0, min(tokens_cached, t_in))
    t_uncached = max(0, t_in - t_cached)

    nat_q = tc.MODEL_NATIVE_QUANT.get(mdl)
    if mdl == call.model and prov == call.provider and call.quantization and call.quantization.lower() in tc.QUANT_TO_BITS:
        q_str, q_src = call.quantization.lower(), "openrouter"
    elif nat_q:
        q_str, q_src = nat_q, "model_native"
    else:
        q_str, q_src = None, "default_16bit"
    q_bits = tc.QUANT_TO_BITS.get(q_str or "", tc.QUANT_BITS)
    widen_quant = q_src == "model_native" and q_bits < tc.QUANT_BITS

    l_star, _ = tc.model_context_profile(mdl, total_b, active_b)
    pred_s = tc._pred_duration_s(active_b, t_out, t_uncached, t_cached, q_bits, l_star)
    gen_s = pred_s
    if model is None and tokens_out is None and tokens_in is None:
        lat_ms = call.latency_ms or 0.0
        gen_ms = call.generation_time_ms or 0.0
        obs_s = (lat_ms + gen_ms) / 1000.0 if (call.streamed and lat_ms and gen_ms) else max(gen_ms, lat_ms) / 1000.0
        if obs_s > 0:
            gen_s = min(obs_s, pred_s) if pred_s > 0 else obs_s

    est = tc.estimate_it_energy(
        mdl, prov, total_b, active_b, t_out, t_uncached, t_cached, gen_s,
        q_bits, q_src, widen_quant, hardware=call.hardware,
        serving_regime=serving_regime, batch=batch,
    )

    if override_grid is not None:
        i_lo, i_mid, i_hi, pue_band, zones = override_grid
    else:
        # An endpoint tag names one provider's endpoint; a counterfactual on another provider drops it.
        tag = call.endpoint_tag if prov == call.provider else None
        # Offline, the date still matters: dated sites enter and leave service.
        when = call.created_at if live_grid else (call.created_at or "")[:10] or None
        region = call.endpoint_region if prov == call.provider else None
        cache_key = (prov, tag, call.data_region, region, when)
        if grid_cache is not None and cache_key in grid_cache:
            i_lo, i_mid, i_hi, pue_band, zones = grid_cache[cache_key]
        else:
            res = _resolve_provider_grid(prov, call.created_at, live_grid=live_grid,
                                         endpoint_tag=tag, data_region=call.data_region, endpoint_region=region)
            if grid_cache is not None:
                grid_cache[cache_key] = res
            i_lo, i_mid, i_hi, pue_band, zones = res

    alternative = tc.PROVIDER_ZONES.get(prov or "", {}).get("pue_alternative") if override_grid is None else None
    e_lo, e_mid, e_hi, g_lo, g_mid, g_hi = tc._meter_bands(
        (est["it_wh_low"] * idle_scale, est["it_wh_mid"] * idle_scale, est["it_wh_high"] * idle_scale),
        pue_band, (i_lo, i_mid, i_hi), alternative)
    emb_mid = est["embodied_g_mid"]
    if include_embodied:
        g_mid += emb_mid
        g_lo += est["embodied_g_low"]
        g_hi += est["embodied_g_high"]

    return ScoredCall(
        call=call,
        energy_wh_mid=e_mid,
        energy_wh_low=e_lo,
        energy_wh_high=e_hi,
        carbon_g_mid=g_mid,
        carbon_g_low=g_lo,
        carbon_g_high=g_hi,
        embodied_g=emb_mid,
        intensity_mid=i_mid,
        pue_mid=pue_band[1],
        zones=zones,
        hardware_class=est["hardware_class"],
        quant_bits=q_bits,
        serving_regime=est["serving_regime"],
        batch=est["batch"],
        energy_method=est["energy_method"],
        power_limit_exceeded=(est.get("implied_gpu_power_share") or 0) > 1,
    )


def _confirmed_lower(low: ScoredCall, high: ScoredCall) -> bool:
    """Separate ranges, on chips whose load we have readings for, and a lead that holds at moderate load."""
    check = tc.load_check(low.carbon_g_mid, high.carbon_g_mid)
    return bool(low.carbon_g_high < high.carbon_g_low and check and check["holds_at_moderate_load"]
                and all(tc.on_gpus(s.hardware_class) and not s.power_limit_exceeded for s in (low, high)))


def _group_sessions(scored: list[ScoredCall], max_gap_s: float = 600.0,
                    infer: bool = False) -> list[list[ScoredCall]]:
    """Group calls into multi-turn sessions by explicit session_id.

    Calls without a session id are not grouped: shared model and timing are not evidence of a
    shared prefix. infer=True restores timestamp grouping for hypothetical scenarios only.
    """
    by_explicit: dict[str, list[ScoredCall]] = defaultdict(list)
    untagged: list[ScoredCall] = []
    for sc in scored:
        if sc.call.session_id:
            by_explicit[sc.call.session_id].append(sc)
        else:
            untagged.append(sc)

    sessions: list[list[ScoredCall]] = []
    for grp in by_explicit.values():
        grp.sort(key=lambda s: (s.call.timestamp_s if s.call.timestamp_s is not None else float(s.call.idx), s.call.idx))
        sessions.append(grp)

    if untagged and not infer:
        sessions.extend([sc] for sc in untagged)
    elif untagged:
        untagged.sort(key=lambda s: (s.call.timestamp_s if s.call.timestamp_s is not None else float(s.call.idx), s.call.idx))
        cur: list[ScoredCall] = [untagged[0]]
        for sc in untagged[1:]:
            prev = cur[-1]
            same_model = sc.call.model == prev.call.model
            within_gap = (
                sc.call.timestamp_s is not None
                and prev.call.timestamp_s is not None
                and 0.0 <= (sc.call.timestamp_s - prev.call.timestamp_s) <= max_gap_s
            )
            growing_prefix = sc.call.tokens_in >= prev.call.tokens_in and prev.call.tokens_in >= 500
            if same_model and (within_gap or (sc.call.timestamp_s is None and growing_prefix)):
                cur.append(sc)
            else:
                sessions.append(cur)
                cur = [sc]
        sessions.append(cur)
    return sessions


def _lognormal_mean_from_band(lo: float, mid: float, hi: float) -> float:
    """Approximate a mean by treating scenario limits as lognormal 5th and 95th percentiles."""
    if mid <= 0:
        return 0.0
    if lo > 0 and hi > lo:
        sigma = math.log(hi / lo) / (2.0 * 1.645)
        return mid * math.exp(0.5 * sigma * sigma)
    return mid


def _choose_right_sized_model(
    current_model: str,
    task: str,
    min_quality: float,
    quality_map: dict[str, float],
    sample_call: NormalizedCall,
    serving_regime: str,
    grid_tuple: tuple[float, float, float, tuple[float, float, float], list[str]],
    include_embodied: bool,
) -> tuple[str | None, float]:
    """Find the lowest-carbon open-weight model clearing min_quality on the same workload."""
    candidates: list[tuple[float, str, float]] = []
    cur_sc = _score_call_variant(
        sample_call,
        model=current_model,
        serving_regime=serving_regime,
        override_grid=grid_tuple,
        include_embodied=include_embodied,
    )
    cur_g = cur_sc.carbon_g_mid
    for mdl, q in quality_map.items():
        if mdl not in tc.MODELS or q < min_quality:
            continue
        alt_sc = _score_call_variant(
            sample_call,
            model=mdl,
            serving_regime=serving_regime,
            override_grid=grid_tuple,
            include_embodied=include_embodied,
        )
        # Rank by gCO2e per quality-adjusted task (g / q) so high-resolve sparse models win cleanly.
        candidates.append((alt_sc.carbon_g_mid / max(q, 0.05), mdl, alt_sc.carbon_g_mid))

    if not candidates:
        return None, 0.0
    candidates.sort(key=lambda x: x[0])
    _, best_mdl, best_g = candidates[0]
    if best_mdl == current_model or best_g >= cur_g * 0.92:
        return None, 0.0
    return best_mdl, cur_g - best_g


def analyze_logs(
    records: list[dict[str, Any]],
    *,
    task: str = "coding",
    min_quality: float | None = None,
    reasoning_cap: int = 4000,
    context_cap: int = 16000,
    serving_regime: str = "single_node",
    live_grid: bool = False,
    include_embodied: bool = False,
    quality_scores: dict[str, float] | None = None,
) -> AdvisorReport:
    """Analyze OpenRouter logs and rank verifiable physical CO2e reduction levers."""
    if task not in DEFAULT_MIN_QUALITY:
        raise ValueError(f"Unknown task {task!r}; expected one of {sorted(DEFAULT_MIN_QUALITY)}")
    q_floor = DEFAULT_MIN_QUALITY[task] if min_quality is None else float(min_quality)

    q_map: dict[str, float] = {
        m: float(spec[task]) for m, spec in QUALITY_BENCHMARKS.items() if task in spec
    }
    if quality_scores:
        for m, q in quality_scores.items():
            q_map[tc.resolve_model_id(m)] = validate_quality(m, q)
    q_map = {m: q for m, q in q_map.items() if q > 0.0}   # zero: no expected solves, never a target

    norm_calls = [normalize_record(r, idx=i) for i, r in enumerate(records)]
    grid_cache: dict[tuple, tuple[float, float, float, tuple[float, float, float], list[str]]] = {}

    scored: list[ScoredCall] = []
    excluded_closed: dict[str, int] = defaultdict(int)
    for c in norm_calls:
        if not c.model or c.model not in tc.MODELS or tc.unsupported_workload(c.model, c.provider, c.workload):
            key = c.raw_model or "<missing_model>"
            excluded_closed[key] += 1
            continue
        scored.append(_score_call_variant(
            c,
            serving_regime=serving_regime,
            live_grid=live_grid,
            include_embodied=include_embodied,
            grid_cache=grid_cache,
        ))

    if not scored:
        return AdvisorReport(
            n_records=len(records),
            n_scored=0,
            n_excluded_closed=sum(excluded_closed.values()),
            excluded_closed_models=dict(excluded_closed),
            task=task,
            min_quality=q_floor,
            serving_regime=serving_regime,
            total_tokens_in=0,
            total_tokens_cached=0,
            total_tokens_out=0,
            total_tokens_reasoning=0,
            total_energy_wh=0.0,
            total_g_mid=0.0,
            total_g_low=0.0,
            total_g_high=0.0,
            total_g_lognormal_mean=0.0,
            total_embodied_g=0.0,
            total_cost_usd=None,
            combined_physical_saved_g=0.0,
            combined_physical_saved_pct=0.0,
            combined_physical_saved_wh=0.0,
            attributional_grid_saved_g=0.0,
            attributional_grid_saved_pct=0.0,
            levers=[],
            notes=["No open-weight models from the catalog were found in the supplied logs."],
        )

    tot_in = sum(s.call.tokens_in for s in scored)
    tot_cached = sum(s.call.tokens_cached for s in scored)
    tot_out = sum(s.call.tokens_out for s in scored)
    tot_reas = sum(s.call.tokens_reasoning for s in scored)
    tot_wh = sum(s.energy_wh_mid for s in scored)
    tot_g_mid = sum(s.carbon_g_mid for s in scored)
    tot_g_lo = sum(s.carbon_g_low for s in scored)
    tot_g_hi = sum(s.carbon_g_high for s in scored)
    tot_g_mean = sum(_lognormal_mean_from_band(s.carbon_g_low, s.carbon_g_mid, s.carbon_g_high) for s in scored)
    tot_emb = sum(s.embodied_g for s in scored)
    costs = [s.call.cost_usd for s in scored if s.call.cost_usd is not None]
    tot_cost = sum(costs) if costs else None

    sessions = _group_sessions(scored)

    # Track per-call counterfactual targets for the stacking-safe combined physical waterfall.
    call_right_model: dict[int, str] = {}
    call_target_out: dict[int, int] = {}
    call_target_cached: dict[int, int] = {}
    call_target_in: dict[int, int] = {}
    call_batch_async: set[int] = set()
    call_dropped: set[int] = set()

    # ------------------------------------------------------------------
    # Lever 1: Model right-sizing (physical)
    # ------------------------------------------------------------------
    rs_g_mid = rs_g_lo = rs_g_hi = rs_wh = 0.0
    rs_affected = 0
    rs_confirmed = 0
    rs_swaps: dict[str, int] = defaultdict(int)
    model_choice_cache: dict[tuple[str, str | None, int, int], str | None] = {}
    for sc in scored:
        c = sc.call
        g_tuple = (sc.intensity_mid, sc.intensity_mid, sc.intensity_mid, (sc.pue_mid, sc.pue_mid, sc.pue_mid), sc.zones)
        # One choice per model, provider and workload shape (log2 bins of input and output tokens),
        # so a short decode and a long prefill can get different targets.
        ckey = (c.model, c.provider, int(math.log2(max(c.tokens_in, 1))), int(math.log2(max(c.tokens_out, 1))))
        if ckey not in model_choice_cache:
            best_m, _ = _choose_right_sized_model(
                c.model, task, q_floor, q_map, c, serving_regime, g_tuple, include_embodied,
            )
            model_choice_cache[ckey] = best_m
        target_m = model_choice_cache[ckey]
        if target_m:
            alt = _score_call_variant(
                c,
                model=target_m,
                serving_regime=serving_regime,
                live_grid=live_grid,
                include_embodied=include_embodied,
                grid_cache=grid_cache,
            )
            dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
            if dg > 0:
                rs_affected += 1
                rs_g_mid += dg
                rs_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
                rs_confirmed += _confirmed_lower(alt, sc)
                rs_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)
                rs_wh += max(0.0, sc.energy_wh_mid - alt.energy_wh_mid)
                rs_swaps[f"{c.model} -> {target_m}"] += 1
                call_right_model[c.idx] = target_m

    # ------------------------------------------------------------------
    # Lever 2a: Reasoning-token diet (physical)
    # ------------------------------------------------------------------
    reas_g_mid = reas_g_lo = reas_g_hi = reas_wh = 0.0
    reas_affected = 0
    reas_trimmed_tokens = 0
    reas_caps_used: dict[int, int] = defaultdict(int)
    for sc in scored:
        c = sc.call
        if c.tokens_reasoning <= 0:
            continue
        answer_tok = max(1, c.tokens_out - c.tokens_reasoning)
        # Cap reasoning at reasoning_cap, or 3x answer tokens on short prompts (<2k in) when reasoning > 1.5k.
        eff_cap = reasoning_cap
        if c.tokens_in < 2000 and c.tokens_reasoning > max(1500, 3 * answer_tok):
            eff_cap = min(eff_cap, max(1000, 2 * answer_tok))
        if c.tokens_reasoning > eff_cap:
            trim = c.tokens_reasoning - eff_cap
            new_out = max(answer_tok, c.tokens_out - trim)
            alt = _score_call_variant(
                c,
                tokens_out=new_out,
                serving_regime=serving_regime,
                live_grid=live_grid,
                include_embodied=include_embodied,
                grid_cache=grid_cache,
            )
            dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
            if dg > 0:
                reas_affected += 1
                reas_trimmed_tokens += trim
                reas_caps_used[eff_cap] += 1
                reas_g_mid += dg
                reas_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
                reas_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)
                reas_wh += max(0.0, sc.energy_wh_mid - alt.energy_wh_mid)
                call_target_out[c.idx] = new_out

    # ------------------------------------------------------------------
    # Lever 2b: Prompt caching & session stickiness (physical)
    # ------------------------------------------------------------------
    cache_g_mid = cache_g_lo = cache_g_hi = cache_wh = 0.0
    cache_affected = 0
    cache_misses_tokens = 0
    provider_switch_misses = 0
    provider_switch_g = 0.0
    # Follow-up turns whose log has no cached-token count: the same saving, if they really ran
    # cold. Kept apart and out of the combined total, since they may already have been cached.
    unk_cache_g_mid = 0.0
    unk_cache_affected = 0
    for sess in sessions:
        if len(sess) < 2:
            continue
        for i in range(1, len(sess)):
            prev = sess[i - 1]
            cur = sess[i]
            shared_prefix = min(prev.call.tokens_in, cur.call.tokens_in)
            if shared_prefix < 1000:
                continue
            target_cached = int(round(0.90 * shared_prefix))
            if cur.call.tokens_cached < int(round(0.80 * shared_prefix)):
                alt = _score_call_variant(
                    cur.call,
                    tokens_cached=target_cached,
                    serving_regime=serving_regime,
                    live_grid=live_grid,
                    include_embodied=include_embodied,
                    grid_cache=grid_cache,
                )
                dg = max(0.0, cur.carbon_g_mid - alt.carbon_g_mid)
                if dg > 0 and not cur.call.cache_observed:
                    unk_cache_affected += 1
                    unk_cache_g_mid += dg
                elif dg > 0:
                    cache_affected += 1
                    cache_misses_tokens += max(0, target_cached - cur.call.tokens_cached)
                    cache_g_mid += dg
                    cache_g_lo += max(0.0, cur.carbon_g_low - alt.carbon_g_high)
                    cache_g_hi += max(0.0, cur.carbon_g_high - alt.carbon_g_low)
                    cache_wh += max(0.0, cur.energy_wh_mid - alt.energy_wh_mid)
                    call_target_cached[cur.call.idx] = target_cached
                    if (
                        prev.call.provider
                        and cur.call.provider
                        and prev.call.provider != cur.call.provider
                    ):
                        provider_switch_misses += 1
                        provider_switch_g += dg

    # ------------------------------------------------------------------
    # Lever 2c: Context compaction (physical, additive KV + quadratic prefill)
    # ------------------------------------------------------------------
    ctx_g_mid = ctx_g_lo = ctx_g_hi = ctx_wh = 0.0
    ctx_affected = 0
    ctx_trimmed_tokens = 0
    for sc in scored:
        c = sc.call
        if c.tokens_in <= context_cap:
            continue
        # Keep the same cache fraction on the compacted prompt.
        cache_frac = (c.tokens_cached / c.tokens_in) if c.tokens_in > 0 else 0.0
        new_in = context_cap
        new_cached = int(round(new_in * cache_frac))
        alt = _score_call_variant(
            c,
            tokens_in=new_in,
            tokens_cached=new_cached,
            serving_regime=serving_regime,
            live_grid=live_grid,
            include_embodied=include_embodied,
            grid_cache=grid_cache,
        )
        dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
        if dg > 0:
            ctx_affected += 1
            ctx_trimmed_tokens += (c.tokens_in - new_in)
            ctx_g_mid += dg
            ctx_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
            ctx_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)
            ctx_wh += max(0.0, sc.energy_wh_mid - alt.energy_wh_mid)
            call_target_in[c.idx] = new_in

    # ------------------------------------------------------------------
    # Lever 3: Agent workflow shape (sequential loops & turn bloat)
    # ------------------------------------------------------------------
    ag_g_mid = ag_g_lo = ag_g_hi = ag_wh = 0.0
    ag_affected = 0
    ag_sessions = 0
    ag_mode_note = ""
    for sess in sessions:
        is_agent_loop = (
            len(sess) >= 5
            and sess[-1].call.tokens_in >= sess[0].call.tokens_in * 1.5
        )
        if not is_agent_loop and serving_regime != "agentic_single_stream":
            continue
        ag_sessions += 1
        if serving_regime == "agentic_single_stream":
            # Quantify moving sequential single-stream agent turns to batched/parallel serving.
            ag_mode_note = "single-stream -> batched parallel execution"
            for sc in sess:
                alt = _score_call_variant(
                    sc.call,
                    serving_regime="single_node",
                    live_grid=live_grid,
                    include_embodied=include_embodied,
                    grid_cache=grid_cache,
                )
                dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
                if dg > 0:
                    ag_affected += 1
                    ag_g_mid += dg
                    ag_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
                    ag_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)
                    ag_wh += max(0.0, sc.energy_wh_mid - alt.energy_wh_mid)
        elif len(sess) > 10:
            # Conservative 25% late-turn trim / early stopping on long tool loops (the tail turns are longest!).
            ag_mode_note = "25% early-stop trim on long tool-loop tails"
            n_trim = max(1, int(round(0.25 * len(sess))))
            tail = sess[-n_trim:]
            for sc in tail:
                call_dropped.add(sc.call.idx)
                ag_affected += 1
                ag_g_mid += sc.carbon_g_mid
                ag_g_lo += sc.carbon_g_low
                ag_g_hi += sc.carbon_g_high
                ag_wh += sc.energy_wh_mid

    # ------------------------------------------------------------------
    # Lever: Avoidable calls (observed in the logs, never inferred)
    # ------------------------------------------------------------------
    av_g_mid = av_g_lo = av_g_hi = av_wh = 0.0
    av_cost = 0.0
    av_has_cost = False
    av_repeat: list[int] = []
    av_after: list[int] = []
    seen_ok: dict[tuple[str, str], int] = {}
    for sc in sorted(scored, key=lambda s: (s.call.timestamp_s if s.call.timestamp_s is not None
                                            else float(s.call.idx), s.call.idx)):
        c = sc.call
        if not c.prompt_hash:
            continue
        k = (c.model, c.prompt_hash)
        if k in seen_ok:
            av_repeat.append(c.idx)
        elif not c.failed:
            seen_ok[k] = c.idx   # a failed call is a reason to resend, so it is not the original
    for sess in sessions:
        if len(sess) < 2 or not sess[0].call.session_id:
            continue
        done = next((i for i, sc in enumerate(sess) if sc.call.accepted), None)
        if done is not None:
            av_after += [sc.call.idx for sc in sess[done + 1:]]
    av_idx = set(av_repeat) | set(av_after)
    for sc in scored:
        if sc.call.idx not in av_idx:
            continue
        call_dropped.add(sc.call.idx)
        av_g_mid += sc.carbon_g_mid
        av_g_lo += sc.carbon_g_low
        av_g_hi += sc.carbon_g_high
        av_wh += sc.energy_wh_mid
        if sc.call.cost_usd is not None:
            av_has_cost = True
            av_cost += sc.call.cost_usd
    n_hashed = sum(1 for sc in scored if sc.call.prompt_hash)
    n_acc_sessions = sum(1 for sess in sessions
                         if sess and sess[0].call.session_id and any(sc.call.accepted is not None for sc in sess))

    # ------------------------------------------------------------------
    # Lever 4: Async batch / flex tiers (physical: larger batch + zero idle)
    # ------------------------------------------------------------------
    batch_g_mid = batch_g_lo = batch_g_hi = batch_wh = 0.0
    batch_affected = 0
    batch_cost_saved = 0.0
    has_batch_cost = False
    # Identify independent bulk bursts (>=8 non-streamed calls within 300s NOT inside a single sequential session)
    # or calls explicitly tagged batch_eligible=True. Sequential multi-turn sessions depend on prior turns.
    seq_session_idxs: set[int] = set()
    for sess in sessions:
        if len(sess) >= 2:
            for sc in sess:
                seq_session_idxs.add(sc.call.idx)

    burst_idxs: set[int] = set()
    ts_calls: list[tuple[float, ScoredCall]] = [
        (s.call.timestamp_s, s) for s in scored
        if s.call.timestamp_s is not None and s.call.idx not in seq_session_idxs and not s.call.streamed
    ]
    ts_calls.sort(key=lambda pair: pair[0])
    left = 0
    for right in range(len(ts_calls)):
        while ts_calls[right][0] - ts_calls[left][0] > 300.0:
            left += 1
        if (right - left + 1) >= 8:
            for b_idx in range(left, right + 1):
                burst_idxs.add(ts_calls[b_idx][1].call.idx)

    for sc in scored:
        c = sc.call
        eligible = c.batch_eligible or (not c.streamed and c.idx in burst_idxs)
        if not eligible:
            continue
        # Async batch APIs saturate larger batches (B=256) and eliminate interactive idle headroom (1/1.11).
        target_b = max(256, sc.batch * 2)
        alt = _score_call_variant(
            c,
            serving_regime="single_node",
            batch=target_b,
            idle_scale=1.0 / tc.IDLE_OVERHEAD_MID,
            live_grid=live_grid,
            include_embodied=include_embodied,
            grid_cache=grid_cache,
        )
        dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
        if dg > 0:
            batch_affected += 1
            batch_g_mid += dg
            batch_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
            batch_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)
            batch_wh += max(0.0, sc.energy_wh_mid - alt.energy_wh_mid)
            call_batch_async.add(c.idx)
            if c.cost_usd is not None:
                has_batch_cost = True
                batch_cost_saved += 0.50 * c.cost_usd

    # ------------------------------------------------------------------
    # Lever 5: Provider & grid routing (attributional — shown separately)
    # ------------------------------------------------------------------
    clean_ann = _offline_grid_intensity(CLEAN_REF_ZONE)
    clean_i = float(clean_ann["carbonIntensity"] or 57.5)
    attr_g_mid = attr_g_lo = attr_g_hi = 0.0
    attr_affected = 0
    for sc in scored:
        # Grid only: hold the call's own PUE so the lever moves intensity, not Wh.
        own_pue = (sc.pue_mid, sc.pue_mid, sc.pue_mid)
        alt = _score_call_variant(
            sc.call,
            serving_regime=serving_regime,
            override_grid=(clean_i, clean_i, clean_i, own_pue, [CLEAN_REF_ZONE]),
            include_embodied=include_embodied,
        )
        dg = max(0.0, sc.carbon_g_mid - alt.carbon_g_mid)
        if dg > 0:
            attr_affected += 1
            attr_g_mid += dg
            attr_g_lo += max(0.0, sc.carbon_g_low - alt.carbon_g_high)
            attr_g_hi += max(0.0, sc.carbon_g_high - alt.carbon_g_low)

    # ------------------------------------------------------------------
    # Stacking-safe combined physical waterfall (no double-counting)
    # ------------------------------------------------------------------
    comb_g_after = 0.0
    comb_wh_after = 0.0
    for sc in scored:
        c = sc.call
        if c.idx in call_dropped:
            continue   # trimmed tail turn: removed entirely in the combined scenario
        new_m = call_right_model.get(c.idx, c.model)
        new_in = call_target_in.get(c.idx, c.tokens_in)
        new_out = call_target_out.get(c.idx, c.tokens_out)
        new_cached = call_target_cached.get(c.idx, c.tokens_cached)
        if new_in < c.tokens_in and c.tokens_in > 0:
            # Preserve upgraded cache ratio on compacted context.
            frac = max(c.tokens_cached, new_cached) / c.tokens_in
            new_cached = min(new_in, int(round(new_in * frac)))
        else:
            new_cached = min(new_in, new_cached)
        is_async = c.idx in call_batch_async
        new_reg = "single_node" if (serving_regime == "agentic_single_stream" or is_async) else serving_regime
        new_b = max(256, sc.batch * 2) if is_async else None
        idle_s = (1.0 / tc.IDLE_OVERHEAD_MID) if is_async else 1.0
        alt = _score_call_variant(
            c,
            model=new_m,
            tokens_in=new_in,
            tokens_out=new_out,
            tokens_cached=new_cached,
            serving_regime=new_reg,
            batch=new_b,
            idle_scale=idle_s,
            live_grid=live_grid,
            include_embodied=include_embodied,
            grid_cache=grid_cache,
        )
        comb_g_after += min(sc.carbon_g_mid, alt.carbon_g_mid)
        comb_wh_after += min(sc.energy_wh_mid, alt.energy_wh_mid)

    comb_saved_g = max(0.0, tot_g_mid - comb_g_after)
    comb_saved_wh = max(0.0, tot_wh - comb_wh_after)
    comb_saved_pct = (comb_saved_g / tot_g_mid * 100.0) if tot_g_mid > 0 else 0.0

    def _pct(v: float) -> float:
        return round((v / tot_g_mid * 100.0), 1) if tot_g_mid > 0 else 0.0

    levers: list[LeverFinding] = []
    if rs_g_mid > 0:
        top_swap = max(rs_swaps.items(), key=lambda x: x[1])[0]
        levers.append(LeverFinding(
            lever="model_right_sizing",
            title="Model right-sizing (quality-floored)",
            kind="physical",
            affected_calls=rs_affected,
            saved_g_mid=rs_g_mid,
            saved_g_low=rs_g_lo,
            saved_g_high=rs_g_hi,
            saved_pct=_pct(rs_g_mid),
            saved_energy_wh=rs_wh,
            saved_usd=None,
            summary=f"{rs_affected}/{len(scored)} calls could move to a lower-carbon model clearing {task} quality >= {q_floor:.2f} (top swap: {top_swap}). Assumes equal token counts, retries and task completion.",
            recommendation=f"Route {task} traffic via `router.py --models ... --task {task} --min-quality {q_floor:.2f}` to optimise gCO2e per resolved task.",
            details={"swaps": dict(rs_swaps), "calls_confirmed_lower": rs_confirmed, "task": task, "min_quality": q_floor},
        ))
    if reas_g_mid > 0:
        levers.append(LeverFinding(
            lever="reasoning_budget",
            title="Reasoning-token budget cap",
            kind="physical",
            affected_calls=reas_affected,
            saved_g_mid=reas_g_mid,
            saved_g_low=reas_g_lo,
            saved_g_high=reas_g_hi,
            saved_pct=_pct(reas_g_mid),
            saved_energy_wh=reas_wh,
            saved_usd=None,
            summary=(f"{reas_affected} calls spent {reas_trimmed_tokens:,} reasoning tokens above their effective cap ("
                     + ", ".join(f"{n} at {cap:,}" for cap, n in sorted(reas_caps_used.items())) + ")."),
            recommendation=(
                f"Set `reasoning.max_tokens={reasoning_cap}` on long prompts"
                + (f" and `reasoning.max_tokens={min(k for k in reas_caps_used):,}` on short prompts (<2k input tokens) with short answers"
                   if min(reas_caps_used) < reasoning_cap else "")
                + " (SIMPLE accuracy/J peak ~3.5-4k)."),
            details={"trimmed_tokens": reas_trimmed_tokens, "reasoning_cap": reasoning_cap,
                     "effective_caps": dict(reas_caps_used)},
        ))
    if cache_g_mid > 0:
        sw_note = (f" ({provider_switch_misses} caused by mid-session provider switches costing {provider_switch_g:.3f} g)"
                   if provider_switch_misses else "")
        levers.append(LeverFinding(
            lever="prompt_caching",
            title="Prompt caching & session stickiness",
            kind="physical",
            affected_calls=cache_affected,
            saved_g_mid=cache_g_mid,
            saved_g_low=cache_g_lo,
            saved_g_high=cache_g_hi,
            saved_pct=_pct(cache_g_mid),
            saved_energy_wh=cache_wh,
            saved_usd=None,
            summary=f"{cache_affected} multi-turn calls missed {cache_misses_tokens:,} cacheable prefix tokens{sw_note}.",
            recommendation="Enable explicit prompt caching and pin sessions with `--current-provider` + `allow_fallbacks: false` so follow-up turns stay warm.",
            details={
                "missed_tokens": cache_misses_tokens,
                "provider_switch_misses": provider_switch_misses,
                "provider_switch_g": round(provider_switch_g, 6),
            },
        ))
    if ctx_g_mid > 0:
        levers.append(LeverFinding(
            lever="context_compaction",
            title="Context compaction (KV-cache growth)",
            kind="physical",
            affected_calls=ctx_affected,
            saved_g_mid=ctx_g_mid,
            saved_g_low=ctx_g_lo,
            saved_g_high=ctx_g_hi,
            saved_pct=_pct(ctx_g_mid),
            saved_energy_wh=ctx_wh,
            saved_usd=None,
            summary=f"{ctx_affected} calls exceeded {context_cap:,} input tokens ({ctx_trimmed_tokens:,} excess context tokens driving additive KV reads).",
            recommendation=f"Compact older turns / tool outputs above {context_cap:,} tokens; KV-read energy scales linearly with attended history even when cached.",
            details={"trimmed_tokens": ctx_trimmed_tokens, "context_cap": context_cap},
        ))
    if ag_g_mid > 0:
        levers.append(LeverFinding(
            lever="agent_workflow",
            title="Agent workflow shape",
            kind="physical",
            affected_calls=ag_affected,
            saved_g_mid=ag_g_mid,
            saved_g_low=ag_g_lo,
            saved_g_high=ag_g_hi,
            saved_pct=_pct(ag_g_mid),
            saved_energy_wh=ag_wh,
            saved_usd=None,
            summary=f"{ag_sessions} sequential agent loop(s) ({ag_affected} calls): {ag_mode_note}.",
            recommendation="Parallelise independent sub-tasks into batched serving, tighten tool-loop turn caps, and add early-stop checks once tests pass.",
            details={"agent_sessions": ag_sessions, "mode": ag_mode_note},
        ))
    if batch_g_mid > 0:
        levers.append(LeverFinding(
            lever="batch_flex_tier",
            title="Async batch / flex tier",
            kind="physical",
            affected_calls=batch_affected,
            saved_g_mid=batch_g_mid,
            saved_g_low=batch_g_lo,
            saved_g_high=batch_g_hi,
            saved_pct=_pct(batch_g_mid),
            saved_energy_wh=batch_wh,
            saved_usd=round(batch_cost_saved, 6) if has_batch_cost else None,
            summary=f"{batch_affected} non-interactive / burst calls can move to async Batch/Flex APIs (higher batching + lower idle + ~50% lower cost).",
            recommendation="Queue non-urgent evals, summaries, and offline jobs to provider Batch/Flex endpoints and shift execution to cleaner grid hours.",
            details={"eligible_calls": batch_affected},
        ))

    if av_g_mid > 0:
        parts = []
        if av_repeat:
            parts.append(f"{len(av_repeat)} repeated an earlier request exactly (same model and prompt hash)")
        if av_after:
            parts.append(f"{len(av_after)} ran after their session's task had passed its acceptance check")
        levers.append(LeverFinding(
            lever="avoidable_calls",
            title="Avoidable calls (repeats and post-acceptance turns)",
            kind="physical",
            affected_calls=len(av_idx),
            saved_g_mid=av_g_mid,
            saved_g_low=av_g_lo,
            saved_g_high=av_g_hi,
            saved_pct=_pct(av_g_mid),
            saved_energy_wh=av_wh,
            saved_usd=round(av_cost, 6) if av_has_cost else None,
            summary=f"{len(av_idx)}/{len(scored)} calls look avoidable: " + "; ".join(parts) + ".",
            recommendation=("Serve exact repeats from an application-side response cache (unless the repeat is "
                            "deliberate sampling, such as best-of-n) and stop agent loops once the task's "
                            "acceptance check passes."),
            details={"repeat_calls": sorted(av_repeat), "post_acceptance_calls": sorted(av_after),
                     "calls_with_prompt_hash": n_hashed, "sessions_with_acceptance": n_acc_sessions},
        ))
    # Rank physical levers largest-first; always append attributional provider routing clearly separated at the end.
    levers.sort(key=lambda x: x.saved_g_mid, reverse=True)
    if attr_g_mid > 0:
        levers.append(LeverFinding(
            lever="provider_routing",
            title="Provider & grid routing (attributional)",
            kind="attributional",
            affected_calls=attr_affected,
            saved_g_mid=attr_g_mid,
            saved_g_low=attr_g_lo,
            saved_g_high=attr_g_hi,
            saved_pct=_pct(attr_g_mid),
            saved_energy_wh=0.0,
            saved_usd=None,
            summary=f"Upper-bound Scope 2 attribution shift if routed to clean {CLEAN_REF_ZONE} grid ({clean_i:.0f} g/kWh); does NOT cut physical joules.",
            recommendation="Use `router.py` as a final step after applying physical levers above; treat grid-shift deltas as a demand signal, not guaranteed physical abatement (capacity backfill caveat).",
            details={"reference_zone": CLEAN_REF_ZONE, "reference_intensity": clean_i},
        ))

    notes: list[str] = []
    if excluded_closed:
        n_ex = sum(excluded_closed.values())
        names = ", ".join(f"{k} ({v})" for k, v in sorted(excluded_closed.items(), key=lambda x: -x[1])[:4])
        notes.append(f"Excluded {n_ex} call(s) on closed/unlisted models (parameter counts undisclosed): {names}.")
    if tot_g_mean > tot_g_mid * 1.02:
        notes.append(
            f"Sum of call medians = {tot_g_mid:.3f} g vs. lognormal expected mean = {tot_g_mean:.3f} g "
            f"(mean = median * exp(sigma^2/2) for skewed multiplicative uncertainty)."
        )
    n_cache_unk = sum(1 for sc in scored if not sc.call.cache_observed)
    if n_cache_unk:
        msg = (f"{n_cache_unk}/{len(scored)} call(s) report no cached-token count and are scored as uncached, "
               f"an upper estimate.")
        if unk_cache_g_mid > 0:
            msg += (f" If the {unk_cache_affected} follow-up turn(s) among them reused 90% of the previous prompt, "
                    f"the footprint would be {tot_g_mid - unk_cache_g_mid:.3f} g, not {tot_g_mid:.3f} g; "
                    f"that {unk_cache_g_mid:.3f} g is not counted as a caching saving.")
        notes.append(msg)
    if not n_hashed and not n_acc_sessions:
        notes.append("Avoidable calls not checked: the logs carry no prompt hash or messages (for repeats) and no "
                     "per-call acceptance outcome with a session id (for turns after the task passed). Add "
                     "`prompt_hash` and `accepted` fields to check them.")
    if scored:
        notes.append("Energy methods used without whole-server telemetry include " +
                     ", ".join(sorted({s.energy_method for s in scored})) + ".")
    notes.append("Advisor scenarios assume unchanged task success and no extra retries or cache retention energy.")
    notes.append("Individual levers can overlap; use the stacking-safe combined physical total rather than summing levers directly.")

    return AdvisorReport(
        n_records=len(records),
        n_scored=len(scored),
        n_excluded_closed=sum(excluded_closed.values()),
        excluded_closed_models=dict(excluded_closed),
        task=task,
        min_quality=q_floor,
        serving_regime=serving_regime,
        total_tokens_in=tot_in,
        total_tokens_cached=tot_cached,
        total_tokens_out=tot_out,
        total_tokens_reasoning=tot_reas,
        total_energy_wh=tot_wh,
        total_g_mid=tot_g_mid,
        total_g_low=tot_g_lo,
        total_g_high=tot_g_hi,
        total_g_lognormal_mean=tot_g_mean,
        total_embodied_g=tot_emb,
        total_cost_usd=tot_cost,
        cost_coverage_calls=len(costs),
        n_cache_unreported=n_cache_unk,
        cache_unreported_g_mid=unk_cache_g_mid,
        load_scenarios=(tc.load_scenarios(sum(s.energy_wh_mid * s.intensity_mid / 1000.0 for s in scored), tot_wh)
                        if serving_regime == "single_node" and not any(s.hardware_class == "non_gpu" for s in scored) else []),
        combined_physical_saved_g=comb_saved_g,
        combined_physical_saved_pct=round(comb_saved_pct, 1),
        combined_physical_saved_wh=comb_saved_wh,
        attributional_grid_saved_g=attr_g_mid,
        attributional_grid_saved_pct=_pct(attr_g_mid),
        levers=levers,
        notes=notes,
    )


def format_report(rep: AdvisorReport) -> str:
    """Format an AdvisorReport for readable terminal output."""
    if rep.n_scored == 0:
        return "No open-weight catalog calls scored.\n" + "\n".join(f"  note: {n}" for n in rep.notes)
    cache_pct = (rep.total_tokens_cached / rep.total_tokens_in * 100.0) if rep.total_tokens_in else 0.0
    reas_pct = (rep.total_tokens_reasoning / rep.total_tokens_out * 100.0) if rep.total_tokens_out else 0.0
    cost_s = (f" | cost ${rep.total_cost_usd:.4f}"
              + (f" (covers {rep.cost_coverage_calls}/{rep.n_scored} calls)" if rep.cost_coverage_calls < rep.n_scored else "")
              if rep.total_cost_usd is not None else "")
    lines = [
        f"Reduction Advisor ({rep.n_scored}/{rep.n_records} open-weight calls scored, task={rep.task}, min_quality={rep.min_quality:.2f}, regime={rep.serving_regime})",
        f"  Observed footprint : {rep.total_g_mid:.3f} gCO2e (band {rep.total_g_low:.3f}-{rep.total_g_high:.3f} g; lognormal mean {rep.total_g_lognormal_mean:.3f} g) | {rep.total_energy_wh:.2f} Wh{cost_s}",
        f"  Token profile      : {rep.total_tokens_in:,} in ({cache_pct:.1f}% cached) | {rep.total_tokens_out:,} out ({reas_pct:.1f}% reasoning)",
        f"  Physical potential : -{rep.combined_physical_saved_g:.3f} gCO2e (-{rep.combined_physical_saved_pct:.1f}%, -{rep.combined_physical_saved_wh:.2f} Wh) [stacking-safe physical waterfall]",
        f"  Grid/provider shift: -{rep.attributional_grid_saved_g:.3f} gCO2e (-{rep.attributional_grid_saved_pct:.1f}%) [attributional Scope 2 only; subject to backfill]",
        *(["  By server load     : " + "; ".join(f"{c['label']} {c['usage_g_low']:.3f}-{c['usage_g_high']:.3f} g" for c in rep.load_scenarios),
           "                       Savings in percent assume the servers stay equally busy."] if rep.load_scenarios else []),
        "",
        f"{'RANK':5s} {'KIND':14s} {'LEVER':42s} {'CALLS':6s} {'SAVED g':10s} {'SAVED %':8s}",
        "-" * 90,
    ]
    for i, lv in enumerate(rep.levers, 1):
        lines.append(
            f"{i:<5d} {lv.kind:14s} {lv.title[:42]:42s} {lv.affected_calls:<6d} "
            f"{lv.saved_g_mid:9.3f}g {lv.saved_pct:7.1f}%"
        )
        if lv.lever == "model_right_sizing":
            lines.append(f"      -> Could save {lv.saved_g_low:.3f} to {lv.saved_g_high:.3f} g."
                         f" Our data confirms the other model is lower for {lv.details['calls_confirmed_lower']} of {lv.affected_calls} calls.")
        lines.append(f"      -> {lv.summary}")
        lines.append(f"         Action: {lv.recommendation}")
    if rep.levers:
        lines += ["", f"  note: {SHARE_NOTE}"]
    if rep.notes:
        lines.append("")
        for n in rep.notes:
            lines.append(f"  note: {n}")
    return "\n".join(lines)


def sample_agentic_logs() -> list[dict[str, Any]]:
    """Built-in realistic 12-call coding-agent session fixture for --demo and browser preview."""
    base_ts = 1765200000  # 2025-12-08 UTC
    rows: list[dict[str, Any]] = []
    prompt = 4000
    for turn in range(12):
        # Simulate a DeepSeek R1 coding session with long reasoning, growing context,
        # 3 uncached misses (including 2 mid-session provider switches), and 12 turns.
        ts = datetime.fromtimestamp(base_ts + turn * 25, tz=timezone.utc).isoformat()
        prov = "DeepSeek" if turn not in (4, 8) else ("Together" if turn == 4 else "Novita")
        # Cache works on turns 1..3,5..7,9..11 except turns 4,8 (provider switch) and turn 2 (miss).
        if turn in (0, 2, 4, 8):
            cached = 0
        else:
            cached = int(prompt * 0.85)
        reas = 6800 if turn in (1, 3, 5, 7, 9) else 2400
        out = reas + 450
        rows.append({
            "id": f"gen-demo-{turn:02d}",
            "session_id": "agent-fix-pr-42",
            "created_at": ts,
            "model": "deepseek/deepseek-r1",
            "provider_name": prov,
            "native_tokens_prompt": prompt,
            "native_tokens_cached": cached,
            "native_tokens_completion": out,
            "native_tokens_reasoning": reas,
            "total_cost": round((prompt - cached) * 0.55e-6 + cached * 0.14e-6 + out * 2.19e-6, 6),
            "streamed": False,
            "batch_eligible": turn >= 8,
        })
        prompt += 2600
    return rows


def _parse_quality_map(spec: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected model=score in --quality-map, got {item!r}")
        m, v = item.split("=", 1)
        out[m.strip()] = validate_quality(m.strip(), v.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Rank physical CO2e reduction levers on real OpenRouter usage logs (JSONL, JSON, or CSV)."
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    p.add_argument("path", nargs="?", help="Path to OpenRouter JSONL, JSON, or Activity CSV export (or '-' for stdin)")
    p.add_argument("--demo", action="store_true", help="Run on the built-in 12-turn coding-agent fixture")
    p.add_argument("--format", choices=["auto", "json", "jsonl", "csv"], default="auto")
    p.add_argument("--task", choices=sorted(DEFAULT_MIN_QUALITY), default="coding")
    p.add_argument("--min-quality", type=float, default=None, help="Quality floor (0-1) for model right-sizing")
    p.add_argument("--quality-map", default=None, help="Custom quality overrides: model=score,model2=score2")
    p.add_argument("--reasoning-cap", type=int, default=4000, help="Target reasoning token budget cap (default 4000)")
    p.add_argument("--context-cap", type=int, default=16000, help="Target prompt compaction ceiling (default 16000)")
    p.add_argument("--regime", choices=sorted(tc.SERVING_REGIME_BATCH), default="single_node")
    p.add_argument("--live-grid", action="store_true", help="Query live/historical grid APIs instead of annual fallback")
    p.add_argument("--include-embodied", action="store_true", help="Include amortized server embodied CO2e")
    p.add_argument("--json", action="store_true", help="Emit JSON report")
    p.add_argument("-q", "--quiet", action="store_true", help="Emit one compact headline line instead of the full table")
    args = p.parse_args(argv)

    try:
        if args.demo:
            recs = sample_agentic_logs()
        elif args.path and args.path != "-":
            recs = load_records(args.path, fmt=args.format)
        elif args.path == "-" or not sys.stdin.isatty():
            recs = parse_logs_text(sys.stdin.read(), fmt=args.format)
        else:
            p.error("Provide a log file path, pipe logs on stdin, or pass --demo.")

        rep = analyze_logs(
            recs,
            task=args.task,
            min_quality=args.min_quality,
            reasoning_cap=args.reasoning_cap,
            context_cap=args.context_cap,
            serving_regime=args.regime,
            live_grid=args.live_grid,
            include_embodied=args.include_embodied,
            quality_scores=_parse_quality_map(args.quality_map),
        )
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(asdict(rep), indent=2))
    elif args.quiet:
        top = next((lv for lv in rep.levers if lv.kind == "physical" and lv.saved_g_mid > 0), None)
        top_s = f" | top lever: {top.lever} (-{top.saved_pct:.1f}%)" if top else ""
        print(f"{rep.n_scored} calls | {rep.total_g_mid:.2f} g CO2e ({rep.total_g_low:.2f}-{rep.total_g_high:.2f} g){top_s}")
    else:
        print(format_report(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
