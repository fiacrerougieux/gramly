"""token_carbon: carbon per token for OpenRouter calls.

Wraps an OpenRouter chat completion, reads back what OpenRouter measured
(provider, tokens, generation time), estimates IT energy via a 5-tier
empirical-to-parametric hardware model (InferenceX single-GPU benchmarks +
EcoLogits decode + FLOP-based quadratic prefill & KV-cache decode scaling),
applies provider PUE classes and zone-scoped behind-the-meter gas blends,
and multiplies by grid carbon intensity for the provider's candidate zones.

Standard library only. Keys come from the macOS keychain first
(services "openrouter-api-key", "electricitymaps-api-key"), then env vars
OPENROUTER_API_KEY / ELECTRICITYMAPS_API_KEY. Without a live backend key,
a sourced annual-average table (data/annual_intensity.json) is used.
"""
from __future__ import annotations

import datetime as _dt
import functools
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import grid
    from .grid import secret
else:  # run from a checkout
    import grid
    from grid import secret

__version__ = "0.14.0"

__all__ = [
    "__version__",
    "Energy",
    "Footprint",
    "FootprintError",
    "CarbonOpenRouter",
    "footprint",
    "footprint_from_response",
    "normalize_response",
    "energy",
    "estimate_it_energy",
    "server_footprint",
    "SERVER_PROFILES",
    "METER_BOUNDARIES",
    "RACK_PROFILES",
    "NON_GPU_IDLE_FLOORS",
    "power_breakdown",
    "grid_intensity",
    "provider_key",
    "verified_direct_zones",
    "unsupported_workload",
    "provider_zones",
    "candidate_zones",
    "provider_pue",
    "provider_pue_band",
    "provider_btm",
    "provider_btm_spec",
    "blend_zone_intensity",
    "provider_procurement",
    "provider_serves",
    "cfe_intensity",
    "contract_views",
    "contract_line",
    "training_tco2e",
    "training_view",
    "training_line",
    "zone_weights",
    "weighted_zone_mean",
    "resolve_model_id",
    "model_arch",
    "model_context_profile",
    "model_kv_local",
    "kv_attended_bytes",
    "model_kv_bytes_per_tok",
    "speculative_decode_band",
    "token_energy_time_sensitivity",
    "resolve_hardware",
    "it_to_gpu_band",
    "hw_it_to_gpu_band",
    "hw_it_to_gpu_ratio",
    "dense_decode_j",
    "moe_weight_gb",
    "moe_decode_j_raw",
    "hardware_embodied_profile",
    "data_quality",
    "main",
]

OPENROUTER = "https://openrouter.ai/api/v1"
DATA = Path(__file__).parent / "data"

# --- Core energy model constants --------------------------------------------
# EcoLogits H100 decode fit (retained as Tier-5 fallback for non-GPU and <7B models)
ALPHA, BETA, GAMMA, BATCH = 1.17e-6, -1.12e-2, 4.05e-5, 64
BATCH_LOW_CONCURRENCY = 8        # interactive / low-batch sensitivity bound

# Two-term weight-read + per-token dense decode (H100 GPU-only J/out-tok, fitted to ML.ENERGY v3):
#   J_gpu(P, b_pp, B) = 0.203 * (P * b_pp) / B + 0.00566 * P
# This dense fit excludes GPU count. The legacy EcoLogits fallback still scales decode by GPU count.
DENSE_A_W_J_PER_GB = 0.203          # J per GB of weights read per decode step (H100 & B200)
DENSE_C_J_PER_B_TOK_H100 = 0.00566  # J per token per billion params (compute + baseline KV on H100)
DENSE_DEFAULT_BATCH = 64
DENSE_BATCH_BAND = (16, 256)        # (high-energy low batch, low-energy high batch)
LARGE_EP_DEFAULT_BATCH = 4096       # disaggregated large-EP production MoE fleet (e.g. DeepSeek EP144)
LARGE_EP_BATCH_BAND = (1024, 16384)
SERVING_REGIME_BATCH: dict[str, tuple[int, tuple[int, int]]] = {
    "single_node": (DENSE_DEFAULT_BATCH, DENSE_BATCH_BAND),      # B=64 (16-256), shared production API
    "interactive": (8, (2, 32)),                                 # B=8 (2-32), low-latency / lightly loaded
    "single_stream": (1, (1, 4)),                                # B=1 (1-4), dedicated single-user inference
    "agentic_single_stream": (1, (1, 2)),                        # B=1 (1-2), sequential agent + dedicated host/idle (arXiv:2609.29707)
    "large_ep": (LARGE_EP_DEFAULT_BATCH, LARGE_EP_BATCH_BAND),   # B=4096 (1024-16384), disaggregated EP fleet
}
# Dedicated single-stream agent host + tool-wait idle: whole-system IT/GPU of 1.70-5.00x, mid 2.10x.
# arXiv:2609.29707v2 finds GPU-only telemetry misses 48.4-51.0% of system energy for Qwen3.8-27B agents
# (1.94-2.04x) and 73.6-80.1% for gpt-oss-20b (3.79-5.03x), whose GPUs are mostly idle. The mid follows
# the model that fills its GPUs. Stored as an uplift on the batched H100 ratio, defined below.
AGENTIC_SINGLE_STREAM_IT_TO_GPU = (1.70, 2.10, 5.00)
# For `tool_wait_share`: reported share of wall-clock time spent outside the model is 28-62% (PASTE, arXiv:2603.18897v4),
# 13.1-67.3% with SWE-Agent and 26.2-50.3% with OpenCode (Sisyphus, arXiv:2612.31724).
# Gaudi while it waits, as a share of its power limit: (low, mid, high). The mid is the first Gaudi between steps of a
# Llama 3.1 8B run (xPU-athalon, arXiv:2604.10852, Figure 8). We have no reading for Gaudi 2 or 3, and the edges are assumed.
GAUDI_IDLE_SHARE = (0.20, 0.30, 0.45)
# What these systems draw while writing, as a share of their power limit (same paper). Their idle readings are
# NON_GPU_IDLE_FLOORS. For Groq and Tenstorrent we only have an assumed waiting figure, used as it is.
NON_GPU_WORKING_SHARE = {"Cerebras": 1.00, "SambaNova": 0.75}
SPECULATIVE_MODES: frozenset[str] = frozenset({"none", "mtp", "eagle", "draft_model"})
# Additive KV-cache decode energy coefficient (J per decimal GB of KV read per output token on H100).
# Anchored between Token-Energy Law (arXiv:2610.28576: 0.180-0.184 J/GB on GH200, 0.189-0.193 on GB300
# with separate P_tau*tau) and SIMPLE Table 7 (arXiv:2611.03330: ~0.258 J/GB, from how its decode energy
# grows with output length for the 8B model, with no separate time term).
KV_BETA_J_PER_GB = 0.22
# GPU energy per token when tensor parallelism spreads one model over twice the GPUs at the same batch (low, mid, high).
# From ML.ENERGY v3 runs at 256 requests or fewer: reports/GPU count validation.md. The mixture-of-experts band is the
# spread of the runs. The two dense models showed no clear change, so their high edge borrows the MoE mid.
GPU_DOUBLING_MOE = (1.00, 1.22, 1.47)
GPU_DOUBLING_DENSE = (0.89, 1.00, 1.22)
GPU_COUNTS = (1, 2, 4, 8)
GPU_COUNT_MAX_BATCH = 256
GPU_CHIP_PREFIXES = ("h1", "h2", "h8", "b2", "b3", "gb", "vr", "mi3", "mi4", "a100", "l4", "rtx")


def on_gpus(hardware_class: str | None) -> bool:
    """Is every chip in this class or mix a GPU, as on the servers behind our load readings?"""
    return all(chip.startswith(GPU_CHIP_PREFIXES) for chip in re.sub(r"^(class|mix):", "", hardware_class or "").split("+"))


# Token-Energy Law (arXiv:2610.28576) dense BF16 decode reference parameters: (c_J, alpha_J_GB, beta_J_GB, P_tau_W)
TOKEN_ENERGY_LAW_HOPPER = (0.013, 0.118, 0.182, 139.0)
TOKEN_ENERGY_LAW_BLACKWELL = (0.013, 0.116, 0.191, 200.0)
OPENROUTER_MODEL_SUFFIXES: frozenset[str] = frozenset({
    ":free", ":nitro", ":floor", ":exacto", ":extended", ":thinking", ":online",
})
DENSE_FIT_RESIDUAL_BAND = (0.75, 1.00, 1.35)
# The dense formula was fitted on 8B to 70B models. Below 7B we used an EcoLogits fit that gave a 1.2B model twice
# the energy of an 8B one. SweetSpot readings (1.2B to 6.7B, reports/SweetSpot GPU validation.md) show energy keeps
# falling with size on a busy GPU, so the dense formula now applies at every size.
DENSE_MIN_PARAMS_B = 0.0
MLENERGY_REF_CONTEXT = 500.0        # mid-decode chat context (~300 prompt + 0.5*400 output = 500; 700 total seq)
MLENERGY_FOLDED_IN_PER_OUT = 0.75   # ~300 prompt / ~400 output chunked prefill already folded into ML.ENERGY decode
QUANT_TO_BYTES: dict[int, float] = {4: 0.53, 6: 0.75, 8: 1.0, 16: 2.0, 32: 4.0}
# Routing-aware MoE decode residual jointly calibrated across ML.ENERGY B=64 (~2.6) and InferenceX
# single-node sweeps (~4.6) under the additive model-config KV law, with explicit residual band (0.70-1.45x).
KAPPA_MOE_GPU = 3.5
KAPPA_MOE_BAND = (0.70, 1.00, 1.45)
# Retained for backward-compatible import; unmeasured FP4-on-Hopper penalty removed because QUANT_TO_BYTES
# already models 4-bit weight reads and ML.ENERGY H100 vs B200 MXFP4 sweeps show no 1.6x Hopper cliff.
FP4_EMULATION_PENALTY_BAND = (1.00, 1.00, 1.00)

# First-principles H100 BF16 compute-bound prefill energy per active B params per token:
#   2 * 1e9 FLOPs / (0.50 MFU * 989e12 FLOP/s) * 700 W / 3600 s/h = 7.86e-7 ~= 7.9e-7 Wh
# Compute-bound prefill is invariant to GPU count (fixes 5-8x MoE prefill inflation).
PREFILL_WH_PER_B_ACTIVE_BF16 = 7.9e-7
PREFILL_MFU_BAND = (0.65, 0.50, 0.35)      # (low energy, mid, high energy) MFU
CACHE_READ_FRACTION_BAND = (0.02, 0.05, 0.10)  # cached KV read energy as fraction of e_lin
DEFAULT_L_STAR = 35_000.0                  # derived from Krupp et al. (arXiv:2610.39621) Mistral-Small beta1/beta2
DEFAULT_L_KV = 12_000.0                    # fallback KV-cache decode scaling length

# Whole-server IT power from GPU power: P_server = SERVER_BASE_W_PER_GPU * n_gpu + SERVER_GPU_SLOPE * P_gpu.
# A fixed host base (CPUs, fans, NICs, board) plus a slope for what scales with GPU draw (PSU and VRM
# losses, fan speed, CPU work per request), not one constant multiplier.
#   - slope 1.36: system W per GPU W between the first and last points (1 and 16 req/s) of a sweep on a
#     2-GPU Blackwell server (arXiv 2609.29707v1). A least-squares fit of all five points gives 1.26 and 343 W
#   - base 150 W/GPU: the intercept of that two-point line (285 W / 2 GPUs = 142 W) and the 1,200 W per 8-GPU
#     server host draw used by the parametric path (EcoLogits)
#   - v2 of that paper remeasured the server: slope 1.25-1.29, base 199-229 W/GPU (least squares). The values above stay
#     because they match a PDU on an 8-GPU H100 server to 2% (reports/Light load validation.md)
#   - GPU load 0.86 of TDP at large batch (arXiv 2603.17280), 0.70 at moderate batch, 0.95 near the cap
# Checked against audited MLPerf Inference Power wall readings for 8-GPU nodes: B200 (9.0-10.4 kW) and
# H100-NVL (4.85-5.08 kW) both fit base 1.2 kW + slope x load near 1.16 (test_calibration.py).
# Per token this is a ratio on measured GPU energy: SLOPE + BASE / (load * TDP), so low-TDP chips carry
# a larger host share. Measured fleet ratios outrank it (Google TPU 1.43, data/provider_hardware.json).
SERVER_GPU_SLOPE_BAND = (1.20, 1.35, 1.45)
SERVER_BASE_W_PER_GPU_BAND = (100.0, 150.0, 200.0)
GPU_LOAD_FRACTION_BAND = (0.95, 0.86, 0.70)    # (low energy, mid, high energy) at B>=64
# ML.ENERGY v3.0 / NeurIPS 2026 logistic fit: H100 draws 300 W (42.9% TDP) at B=1 -> 600 W (85.7% TDP) at B=128.
GPU_LOAD_FRACTION_B1_BAND = (0.55, 0.43, 0.30)
SERVER_GPU_SLOPE = SERVER_GPU_SLOPE_BAND[1]

# Cooling and rack power-delivery regimes from data/dc_power_hierarchy.json:
# - air_node: 8U/10U air-cooled HGX node (~10% PSU loss, ~7% chassis fans -> ~1.60-1.70x at 700 W)
# - liquid_orv3: ORv3 48-54V Titanium shelf + direct-to-chip cold plates (~4% shelf, ~2% aux air)
# - tpu_pod: Google TPU Pod measured fleet IT/accelerator ratio (1.43, arXiv:2508.15734)
RACK_PROFILES: dict[str, dict[str, tuple[float, float, float] | str]] = {
    "air_node": {
        "label": "Air-cooled 8-GPU node (node PSUs + high-CFM fans)",
        "slope_band": SERVER_GPU_SLOPE_BAND,
        "base_w_band": SERVER_BASE_W_PER_GPU_BAND,
        "archetype_id": "dgx_h100_air",
    },
    "liquid_orv3": {
        "label": "Direct-to-chip liquid ORv3 rack (48-54V Titanium shelves + cold plates)",
        "slope_band": (1.14, 1.25, 1.34),
        "base_w_band": (90.0, 130.0, 175.0),
        "archetype_id": "gb200_nvl72_liquid",
    },
    "tpu_pod": {
        "label": "Liquid-cooled TPU Pod with optical circuit switching (OCS)",
        "fixed_band": (1.36, 1.43, 1.50),
        "archetype_id": "google_tpu_pod",
    },
}


def gpu_load_fraction_band(batch: int = DENSE_DEFAULT_BATCH) -> tuple[float, float, float]:
    """Fraction of GPU TDP drawn (hi_load/lo_energy, mid, lo_load/hi_energy) as a function of batch size.

    Saturates from B=1 (43% TDP mid, ML.ENERGY v3.0 / NeurIPS 2026 H100 fit) to B>=64 (86% TDP mid)
    via a Hill curve with half-saturation near B=10, preserving exact B=64 calibration.
    """
    b = max(1.0, float(batch))
    if b >= float(DENSE_DEFAULT_BATCH):
        return GPU_LOAD_FRACTION_BAND
    s = (b - 1.0) / (b - 1.0 + 9.0)
    b1 = GPU_LOAD_FRACTION_B1_BAND
    b64 = GPU_LOAD_FRACTION_BAND
    return (
        round(b1[0] + s * (b64[0] - b1[0]), 4),
        round(b1[1] + s * (b64[1] - b1[1]), 4),
        round(b1[2] + s * (b64[2] - b1[2]), 4),
    )


def it_to_gpu_band(tdp_w: float, rack_profile: str | None = None,
                   batch: int = DENSE_DEFAULT_BATCH) -> tuple[float, float, float]:
    """Whole-server IT energy / GPU energy (lo, mid, hi) for an accelerator of this TDP and batch size."""
    prof_key = (rack_profile or "air_node").lower().strip()
    if prof_key not in RACK_PROFILES:
        raise ValueError(f"Unknown rack_profile {rack_profile!r}; expected one of {sorted(RACK_PROFILES)}")
    prof = RACK_PROFILES[prof_key]
    fixed = prof.get("fixed_band")
    if isinstance(fixed, tuple):
        return fixed
    tdp = max(float(tdp_w), 1.0)
    b0, b1, b2 = prof["slope_band"]  # type: ignore[misc]
    a0, a1, a2 = prof["base_w_band"]  # type: ignore[misc]
    u0, u1, u2 = gpu_load_fraction_band(batch)
    return (
        round(b0 + a0 / (u0 * tdp), 3),
        round(b1 + a1 / (u1 * tdp), 3),
        round(b2 + a2 / (u2 * tdp), 3),
    )


# GPU power while serving, as a share of its power limit: (low, mid, high) with 8 requests running, then with 256.
# ML.ENERGY v3 on H100 and B200, one vote per base model and GPU count. Mid is the mean, low and high the extremes.
# Keyed by whether one copy of the model is spread over 8 GPUs. Rebuilt by scripts/validate_server_power.py.
SERVING_POWER_SHARE = {
    False: ((0.46, 0.66, 0.90), (0.67, 0.85, 0.97)),  # 1 to 4 GPUs per copy
    True: ((0.33, 0.48, 0.66), (0.57, 0.74, 0.91)),   # 8 GPUs per copy
}
# A GPU holding a model with nothing to do. 17% is an H100, 122 of 700 W (arXiv:2605.23918, Table 2). The same table gives
# 23% for a B200, 27% for a 300 W PCIe A100 and 29% for an L40S, hence the top edge. The bottom edge is assumed.
LOADED_IDLE_SHARE = (0.12, 0.17, 0.30)


def server_power(tdp_w: float, n_gpus: int, requests_at_once: float, *, gpus_per_copy: int = 1, copies: int | None = None,
                 steady: bool = False, idle_w: float | None = None, tokens_per_s: float | None = None,
                 rack_profile: str = "air_node") -> dict:
    """Whole-server watts for an operator who knows how many requests run at once. No default estimate uses this.

    The rule: a GPU takes a big step up as soon as one request runs, then climbs more slowly as others join.
    requests_at_once is the average over time, across all copies of the model. With irregular arrivals some of that time
    is empty; pass steady=True if the number never drops to zero. copies defaults to as many as fit on the server.
    idle_w is a measured reading with the model loaded. It replaces our guess and narrows the range, but the working part
    keeps its error, so a reading can still fall outside. With tokens_per_s the result also
    splits joules per output token into standing power and the rest.
    """
    if not all(math.isfinite(x) for x in (tdp_w, requests_at_once, idle_w or 1, tokens_per_s or 1)):
        raise ValueError("Every number must be finite")
    if any(x != int(x) for x in (n_gpus, gpus_per_copy, copies or 1)):
        raise ValueError("GPUs and copies must be whole numbers")
    if rack_profile not in RACK_PROFILES:
        raise ValueError(f"Unknown rack_profile {rack_profile!r}; expected one of {sorted(RACK_PROFILES)}")
    if not 1 <= gpus_per_copy <= 8:
        raise ValueError("gpus_per_copy must be 1 to 8: we have no readings for a model spread over more")
    copies = n_gpus // gpus_per_copy if copies is None else copies
    if copies < 1 or copies * gpus_per_copy > n_gpus:
        raise ValueError("The copies need between one GPU and all the GPUs in the server")
    if tdp_w <= 0 or requests_at_once < 0 or (idle_w is not None and idle_w <= 0) or (tokens_per_s is not None and tokens_per_s <= 0):
        raise ValueError("Watts and tokens per second must be positive, and requests zero or more")
    prof = RACK_PROFILES[rack_profile]
    bases, slopes = prof.get("base_w_band"), prof.get("slope_band")
    if not isinstance(bases, tuple) or not isinstance(slopes, tuple):
        raise ValueError(f"No base and slope for rack profile {rack_profile!r}")
    each = requests_at_once / copies
    running = 1.0 if steady and each > 0 else 1 - math.exp(-each)
    climb = min(1.0, max(0.0, math.log2(max(each, 1.0) / 8) / 5))
    few, many = SERVING_POWER_SHARE[gpus_per_copy > 4]
    standing, watts = [], []
    for i in range(3):
        base, slope, idle = bases[i], slopes[i], LOADED_IDLE_SHARE[i]
        still = idle_w if idle_w is not None else base * n_gpus + slope * idle * tdp_w * n_gpus
        working = few[i] + (many[i] - few[i]) * climb
        standing.append(still)
        watts.append(still + slope * (working - idle) * running * tdp_w * copies * gpus_per_copy)
    out = {"standing_w": tuple(standing), "server_w": tuple(watts)}
    if tokens_per_s is not None:
        out["standing_j_per_token"] = tuple(w / tokens_per_s for w in standing)
        out["above_standing_j_per_token"] = tuple((w - s) / tokens_per_s for w, s in zip(watts, standing))
        out["j_per_token"] = tuple(w / tokens_per_s for w in watts)
    return out


def waiting_power_share(hardware_class: str | None = None) -> tuple[float, float, float]:
    """A whole server's power while it waits with the model loaded, over its power with one request running.

    (low, mid, high). Both sides include the host, which doesn't stop when the GPUs do. Idle GPU power is a reading, the
    host part is this estimator's server model, and the two sources of spread are combined rather than stacked.
    As a check, time and energy shares from one university cluster and three replayed traces (arXiv:2604.04745, Figure 5)
    give 0.42 to 0.59 for the GPU alone. A whole server should sit above that.
    """
    hw = (hardware_class or "").lower()
    for name, floor in NON_GPU_IDLE_FLOORS.items():
        if hw == name.lower():
            f = float(floor) / NON_GPU_WORKING_SHARE.get(name, 1.0)
            return (round(max(0.20, f - 0.10), 3), round(f, 3), round(min(0.90, f + 0.10), 3))
    spec = PROVIDER_HARDWARE.get("hardware", {}).get(hw) or {}
    profile = RACK_PROFILES[spec.get("rack_profile") or "air_node"]
    if "slope_band" not in profile:    # TPUs: no idle reading, so they take the H100's value
        spec, profile = {}, RACK_PROFILES["air_node"]
    tdp = float(spec.get("tdp_w") or 700.0)
    base, slope = float(profile["base_w_band"][1]), float(profile["slope_band"][1])
    idle = GAUDI_IDLE_SHARE if hw in {"gaudi2", "gaudi3"} else LOADED_IDLE_SHARE

    def watts(share: float) -> float:
        return base + slope * share * tdp

    work = [watts(x) for x in GPU_LOAD_FRACTION_B1_BAND]
    wait = [watts(x) for x in idle]
    mid = wait[1] / work[1]
    lo, hi = _combine_log_rss(mid, [(wait[0], wait[1], wait[2]), (1 / work[0], 1 / work[1], 1 / work[2])])
    return (round(lo, 3), round(mid, 3), round(min(hi, 1.0), 3))


def agentic_idle_duty_band(tool_wait_share: float,
                           hardware_class: str | None = None) -> tuple[float, float, float]:
    """Multiplier (lo, mid, hi) for a server kept for one agent that waits on tools for part of the time.

    1 + (waiting time / working time) * (waiting power / working power), from waiting_power_share.
    """
    w = float(tool_wait_share)
    if not (0.0 <= w < 0.99):
        raise ValueError(f"tool_wait_share must be in [0.0, 0.99), got {tool_wait_share!r}")
    ratio = w / (1.0 - w)
    return tuple(round(1.0 + ratio * x, 3) for x in waiting_power_share(hardware_class))  # type: ignore[return-value]


# H100 SXM (700 W) is the reference: the parametric and ML.ENERGY paths compute at H100 then scale.
IT_TO_GPU_RATIO_BAND = it_to_gpu_band(700.0)
IT_TO_GPU_RATIO = IT_TO_GPU_RATIO_BAND[1]
AGENTIC_SINGLE_STREAM_HOST_BAND: tuple[float, float, float] = (
    round(AGENTIC_SINGLE_STREAM_IT_TO_GPU[0] / IT_TO_GPU_RATIO, 3),
    round(AGENTIC_SINGLE_STREAM_IT_TO_GPU[1] / IT_TO_GPU_RATIO, 3),
    round(AGENTIC_SINGLE_STREAM_IT_TO_GPU[2] / IT_TO_GPU_RATIO, 3),
)

# Idle provisioned capacity overhead (applied once at the end, never stacked on B=8)
IDLE_OVERHEAD_LOW = 1.00         # busy saturated cluster (matches active benchmarks)
IDLE_OVERHEAD_MID = 1.11         # Google Aug 2025: 10% provisioned idle share (1 / 0.90)
IDLE_OVERHEAD_HIGH_B64 = 1.25    # conservative B=64 fleet headroom (never stacked on B=8)

GPU_MEM_GB, QUANT_BITS, MEM_OVERHEAD = 80, 16, 1.2
SERVER_NON_GPU_W = 8 * SERVER_BASE_W_PER_GPU_BAND[1]   # host base per 8-GPU server (1,200 W)
SERVER_EMBODIED_KG = 5700        # 8-GPU host chassis without GPUs (EcoLogits)
GPU_EMBODIED_KG = 164            # per H100 baseboard share (NVIDIA ISO 14067 HGX H100 PCF: 1,312 kg / 8)
LIFETIME_YEARS_BAND = (4.0, 5.0, 6.0)  # Amazon 5 yr, Meta 5.5 yr, CoreWeave/Google TPU LCA 6 yr; mid 5 yr
PROVIDER_LIFETIME_YEARS: dict[str, float] = {
    "Amazon Bedrock": 5.0,          # Amazon 10-K: moved subset of servers to 5 yr effective Jan 2025
    "Claude Platform on AWS": 5.0,
    "CoreWeave": 6.0,               # CoreWeave 10-Q/S-1: 6-yr straight-line depreciation for GPU servers
    "Google": 6.0,                  # Google TPU LCA (arXiv:2502.01671) & Alphabet 6-yr useful life
    "Google AI Studio": 6.0,
}
LIFETIME_S = 5 * 365 * 24 * 3600
# Racks, networking and data-centre building, as a share of the GPUs' own embodied carbon. arXiv:2608.06733 (note 52)
# says hosts, racks, networking and construction together add 25-40%. We count the host separately, so this is an
# upper estimate for the rest, and it applies to the GPUs only. Not applied where the hardware LCA already
# includes host and data centre (Google TPU cradle-to-grave, `embodied_includes_host_and_dc`).
INFRA_EMBODIED_UPLIFT_BAND = (1.25, 1.325, 1.40)
# Share of validation cases whose measured energy fell inside the modelled low-high energy range
# (reports/Model validation.md §5: ML.ENERGY mixture-of-experts H100 64.2%, B200 88.9%; dense H100 92.2%, B200 78.4%;
# InferenceX MoE 93.8%). These readings helped to set the estimate.
RANGE_COVERAGE = (0.64, 0.94)
# The same share on GPU readings that set none of the numbers: SweetSpot models of 7B and over, and the
# Tsinghua benchmark (173 of 269, reports/Range check.md).
OUTSIDE_RANGE_COVERAGE = 0.64
# Default against whole-server AC meters (reports/MLPerf power validation.md, reports/Light load validation.md).
WALL_CHECK = ("on 21 busy 8-GPU server runs across 6 systems, estimates before fleet idle averaged 3.8x the measured energy, "
              "weighting systems equally (95% interval 2.4 to 6.0x, 1/21 in band); on one lightly loaded server they were about 60x too low "
              "over a month (439 of 645 hours had no requests; about 20x in active hours)")
# Metered whole-server energy divided by the default estimate (without its idle allowance) at three loads:
# (key, label, lowest, highest, where it was measured). Each pair is the spread of readings, not a confidence
# interval, and no case is a best guess. scripts/headline_results.py --check recomputes the numbers.
LOAD_SCENARIOS = (
    ("busy", "Busy benchmark servers", 0.098, 0.69, "21 benchmark runs at full load, 6 systems"),
    ("moderate", "20 users on an H100 server", 1.2, 3.7, "one 8-GPU H100 server with 20 steady users, 8 runs"),
    ("light", "Quiet H100 server", 4.1, 30.0, "three pooled bins at 30 or more output tokens/s, 117 hours on the same server"),
)
LOAD_SCENARIO_NOTE = ("Illustrative: ranges of meter readings on a few NVIDIA servers, applied to this estimate. "
                      "We can't say how likely each one is, and together they are not an uncertainty range. "
                      "Electricity only. Nearly idle servers use far more per token.")
LIFETIME_S_LOW = 6 * 365 * 24 * 3600   # 6 yr -> lower embodied/s
LIFETIME_S_HIGH = 4 * 365 * 24 * 3600  # 4 yr -> higher embodied/s

# Legacy constant retained for callers importing it directly (dense short-context approx)
PREFILL_RATIO_BAND = (0.10, 0.12, 0.30)
PREFILL_TO_DECODE_RATIO = PREFILL_RATIO_BAND[1]

# --- Model sizes (billions: total_b, active_b). Only published figures;
# closed models are absent on purpose. Pass total_b/active_b yourself for
# anything not listed.
MODELS: dict[str, tuple[float, float]] = {
    "meta-llama/llama-3.1-8b-instruct": (8, 8),
    "meta-llama/llama-3.1-70b-instruct": (70, 70),
    "meta-llama/llama-3.1-405b-instruct": (405, 405),
    "meta-llama/llama-3.3-70b-instruct": (70, 70),
    "meta-llama/llama-4-scout": (109, 17),
    "meta-llama/llama-4-maverick": (400, 17),
    "mistralai/mixtral-8x7b-instruct": (46.7, 12.9),
    "mistralai/mixtral-8x22b-instruct": (141, 39),
    "mistralai/mistral-7b-instruct": (7.2, 7.2),      # ML.ENERGY v2 ratio check: ~0.9x Llama-8B
    "mistralai/mistral-nemo": (12.2, 12.2),           # ML.ENERGY v2 ratio check
    "mistralai/mistral-small-3.1-24b-instruct": (24, 24),
    "mistralai/mistral-large-2411": (123, 123),       # ML.ENERGY v2 ratio check: ~1.76x Llama-70B
    "deepseek/deepseek-chat": (671, 37),          # DeepSeek V3
    "deepseek/deepseek-chat-v3": (671, 37),       # returned by OpenRouter /generation for deepseek-chat
    "deepseek/deepseek-chat-v3-0324": (671, 37),
    "deepseek/deepseek-v3.1": (671, 37),
    "deepseek/deepseek-r1": (671, 37),
    "deepseek/deepseek-r1-0528": (671, 37),
    "qwen/qwen-2.5-72b-instruct": (72.7, 72.7),
    "qwen/qwen3-8b": (8.2, 8.2),                      # ML.ENERGY v3 anchored
    "qwen/qwen3-14b": (14.8, 14.8),                   # ML.ENERGY v3 anchored
    "qwen/qwen3-32b": (32.8, 32.8),
    "qwen/qwen3-30b-a3b": (30.5, 3.3),
    "qwen/qwen3-coder-30b-a3b-instruct": (30.5, 3.3),
    "qwen/qwen3-coder": (480, 35),  # OpenRouter name for Qwen3-Coder-480B-A35B-Instruct
    "qwen/qwen3-coder-480b-a35b-instruct-fp8": (480, 35),
    "qwen/qwen3-235b-a22b": (235, 22),
    "qwen/qwen3.5-397b-a17b": (397, 17),
    "google/gemma-2-9b-it": (9.2, 9.2),               # ML.ENERGY v2 ratio check
    "google/gemma-2-27b-it": (27.2, 27.2),
    "google/gemma-3-12b-it": (12.2, 12.2),            # ML.ENERGY v3 anchored
    "google/gemma-3-27b-it": (27.4, 27.4),
    "google/gemma-4-31b-it": (30.7, 30.7),            # HF model card: 30.7B dense
    "google/gemma-4-26b-a4b-it": (25.2, 3.8),         # HF model card: 25.2B total, 3.8B active
    "openai/gpt-oss-120b": (117, 5.1),
    "openai/gpt-oss-20b": (21, 3.6),
    "moonshotai/kimi-k2": (1000, 32),
    "moonshotai/kimi-k2.5": (1000, 32),
    "z-ai/glm-4.5": (355, 32),
    "z-ai/glm-5": (744, 40),
    "minimax/minimax-m2.5": (230, 10),
}

# Architecture family for Tier-3 empirical interpolation & context scaling.
MODEL_ARCH: dict[str, str] = {
    "deepseek/deepseek-chat": "mla_moe",
    "deepseek/deepseek-chat-v3": "mla_moe",
    "deepseek/deepseek-chat-v3-0324": "mla_moe",
    "deepseek/deepseek-v3.1": "mla_moe",
    "deepseek/deepseek-r1": "mla_moe",
    "deepseek/deepseek-r1-0528": "mla_moe",
    "moonshotai/kimi-k2": "mla_moe",
    "moonshotai/kimi-k2.5": "mla_moe",
    "z-ai/glm-5": "mla_moe",
    "qwen/qwen3.5-397b-a17b": "hybrid_moe",
    "openai/gpt-oss-120b": "hybrid_moe",
    "openai/gpt-oss-20b": "hybrid_moe",
    "meta-llama/llama-4-scout": "gqa_moe",
    "meta-llama/llama-4-maverick": "gqa_moe",
    "mistralai/mixtral-8x7b-instruct": "gqa_moe",
    "mistralai/mixtral-8x22b-instruct": "gqa_moe",
    "qwen/qwen3-30b-a3b": "gqa_moe",
    "qwen/qwen3-coder-30b-a3b-instruct": "gqa_moe",
    "qwen/qwen3-coder": "gqa_moe",
    "qwen/qwen3-coder-480b-a35b-instruct-fp8": "gqa_moe",
    "qwen/qwen3-235b-a22b": "gqa_moe",
    "z-ai/glm-4.5": "gqa_moe",
    "minimax/minimax-m2.5": "gqa_moe",
}

# Per-model quadratic prefill crossover L_star from published attention/FFN layer geometry
# (Mistral-Small coefficients from Krupp et al. arXiv:2610.39621; other models derived via FLOP scaling). Decode KV scaling L_kv is strictly architecture-level
# (never tuned per model) to keep InferenceX 8k/1k vs 1k/1k validation out-of-sample.
MODEL_L_STAR: dict[str, float] = {
    "deepseek/deepseek-chat": 30_000.0,
    "deepseek/deepseek-chat-v3": 30_000.0,
    "deepseek/deepseek-chat-v3-0324": 30_000.0,
    "deepseek/deepseek-v3.1": 30_000.0,
    "deepseek/deepseek-r1": 30_000.0,
    "deepseek/deepseek-r1-0528": 30_000.0,
    "moonshotai/kimi-k2": 30_000.0,
    "moonshotai/kimi-k2.5": 30_000.0,
    "z-ai/glm-5": 30_000.0,
    "qwen/qwen3.5-397b-a17b": 138_000.0,
    "openai/gpt-oss-120b": 69_000.0,
    "openai/gpt-oss-20b": 69_000.0,
    "minimax/minimax-m2.5": 45_000.0,
    "meta-llama/llama-3.1-8b-instruct": 61_000.0,
    "meta-llama/llama-3.1-70b-instruct": 108_000.0,
    "meta-llama/llama-3.3-70b-instruct": 108_000.0,
    "qwen/qwen-2.5-72b-instruct": 108_000.0,
    "meta-llama/llama-3.1-405b-instruct": 120_000.0,
    "google/gemma-3-27b-it": 669_000.0,
    "google/gemma-4-31b-it": 187_000.0,               # 30.7e9 / (10 global * 32 heads * 512 global head dim)
    "google/gemma-4-26b-a4b-it": 93_000.0,            # 3.8e9 active / (5 global * 16 heads * 512)
}

# Architecture-level defaults: (L_star, L_kv).
# Dense >=40B L_kv=4_500 anchored to TokenPowerBench dense 70B 2k->10k (~3x);
# MLA/Hybrid/GQA MoE L_kv reflect KV-cache footprint per token by attention type.
ARCH_DEFAULT_CONTEXT: dict[str, tuple[float, float]] = {
    "mla_moe": (30_000.0, 9_000.0),
    "hybrid_moe": (80_000.0, 12_000.0),
    "gqa_moe": (45_000.0, 5_000.0),
    "dense": (35_000.0, 12_000.0),
}
DENSE_LARGE_L_KV = 4_500.0  # dense models >= 40B active params (TokenPowerBench 70B)
# Minimum, scale and maximum BF16 bytes per context token for unlisted models.
FALLBACK_KV = {"gqa_moe": (65_536.0, 12_000.0, 327_680.0),
               "dense": (65_536.0, 42_000.0, 524_288.0)}
UNLISTED_SIZE_BAND = (0.65, 1.00, 1.55)

# Backward-compatible mapping of (L_star, L_kv) for known models.
MODEL_CONTEXT_PROFILE: dict[str, tuple[float, float]] = {
    m: (
        MODEL_L_STAR.get(m, ARCH_DEFAULT_CONTEXT[MODEL_ARCH.get(m, "dense" if a >= 0.99 * t else "gqa_moe")][0]),
        DENSE_LARGE_L_KV if (MODEL_ARCH.get(m, "dense" if a >= 0.99 * t else "gqa_moe") == "dense" and a >= 40.0)
        else ARCH_DEFAULT_CONTEXT[MODEL_ARCH.get(m, "dense" if a >= 0.99 * t else "gqa_moe")][1],
    )
    for m, (t, a) in MODELS.items()
}

# Verified per-model KV-cache bytes per token of context growth (BF16 = 2 bytes/element) from HF config.json:
# - GQA/MHA dense & MoE: 2 * n_global_attn_layers * n_kv_heads * d_head * 2
# - MLA MoE (DeepSeek/Kimi/GLM-5): n_layers * (kv_lora_rank + qk_rope_head_dim) * 2
# - Hybrid / sliding-window models count only global full-attention layers that grow linearly with context.
MODEL_KV_BYTES_PER_TOK: dict[str, int] = {
    "meta-llama/llama-3.1-8b-instruct": 131_072,       # 2*32*8*128*2
    "meta-llama/llama-3.1-70b-instruct": 327_680,      # 2*80*8*128*2
    "meta-llama/llama-3.1-405b-instruct": 516_096,     # 2*126*8*128*2
    "meta-llama/llama-3.3-70b-instruct": 327_680,      # 2*80*8*128*2
    "meta-llama/llama-4-scout": 49_152,                # 2*12*8*128*2 (12 global NoPE of 48 layers)
    "meta-llama/llama-4-maverick": 49_152,             # 2*12*8*128*2 (12 global NoPE of 48 layers)
    "mistralai/mixtral-8x7b-instruct": 131_072,        # 2*32*8*128*2
    "mistralai/mixtral-8x22b-instruct": 229_376,       # 2*56*8*128*2
    "mistralai/mistral-7b-instruct": 131_072,          # 2*32*8*128*2
    "mistralai/mistral-nemo": 163_840,                 # 2*40*8*128*2
    "mistralai/mistral-small-3.1-24b-instruct": 163_840,  # 2*40*8*128*2
    "mistralai/mistral-large-2411": 360_448,           # 2*88*8*128*2
    "deepseek/deepseek-chat": 70_272,                  # 61*(512+64)*2 MLA latent
    "deepseek/deepseek-chat-v3": 70_272,
    "deepseek/deepseek-chat-v3-0324": 70_272,
    "deepseek/deepseek-v3.1": 70_272,
    "deepseek/deepseek-r1": 70_272,
    "deepseek/deepseek-r1-0528": 70_272,
    "qwen/qwen-2.5-72b-instruct": 327_680,             # 2*80*8*128*2
    "qwen/qwen3-8b": 147_456,                          # 2*36*8*128*2
    "qwen/qwen3-14b": 163_840,                         # 2*40*8*128*2
    "qwen/qwen3-32b": 262_144,                         # 2*64*8*128*2
    "qwen/qwen3-30b-a3b": 98_304,                      # 2*48*4*128*2
    "qwen/qwen3-coder-30b-a3b-instruct": 98_304,        # 2*48*4*128*2
    "qwen/qwen3-coder": 253_952,                        # 2*62*8*128*2
    "qwen/qwen3-coder-480b-a35b-instruct-fp8": 253_952, # FP8 weights, BF16 KV assumption
    "qwen/qwen3-235b-a22b": 192_512,                   # 2*94*4*128*2
    "qwen/qwen3.5-397b-a17b": 30_720,                  # 2*15*2*256*2 (15 full-attn of 60; 45 Gated DeltaNet)
    "google/gemma-2-9b-it": 172_032,                   # 2*21*8*256*2 (21 global of 42; 8 KV heads per Gemma 2 report Table 1)
    "google/gemma-2-27b-it": 188_416,                  # 2*23*16*128*2 (23 global of 46 alternating 4k window)
    "google/gemma-3-12b-it": 65_536,                   # 2*8*8*256*2 (8 global of 48; 5:1 local-1024:global)
    "google/gemma-3-27b-it": 81_920,                   # 2*10*16*128*2 (10 global of 62; 5:1 local-1024:global)
    "google/gemma-4-31b-it": 81_920,                   # 2*10*4*512*2 (10 global of 60; attention_k_eq_v not credited)
    "google/gemma-4-26b-a4b-it": 20_480,               # 2*5*2*512*2 (5 global of 30; attention_k_eq_v not credited)
    "openai/gpt-oss-120b": 36_864,                     # 2*18*8*64*2 (18 full-attn of 36 alternating 128-tok window)
    "openai/gpt-oss-20b": 24_576,                      # 2*12*8*64*2 (12 full-attn of 24 alternating 128-tok window)
    "moonshotai/kimi-k2": 70_272,                      # 61*(512+64)*2 MLA latent
    "moonshotai/kimi-k2.5": 70_272,                    # 61*(512+64)*2 MLA latent
    "z-ai/glm-4.5": 376_832,                           # 2*92*8*128*2
    "z-ai/glm-5": 89_856,                              # 78*(512+64)*2 MLA latent
    "minimax/minimax-m2.5": 253_952,                   # 2*62*8*128*2
}

# Verified MoE routing metadata from primary HF config.json / model cards:
#   model -> (E_routed_experts, k_active_experts, b_exp_bytes_default, b_dense_bytes_default)
MOE_ROUTING: dict[str, tuple[int, int, float, float]] = {
    "deepseek/deepseek-chat": (256, 8, 1.0, 2.0),         # deepseek-ai/DeepSeek-V3 config.json
    "deepseek/deepseek-chat-v3": (256, 8, 1.0, 2.0),
    "deepseek/deepseek-chat-v3-0324": (256, 8, 1.0, 2.0),
    "deepseek/deepseek-v3.1": (256, 8, 1.0, 2.0),
    "deepseek/deepseek-r1": (256, 8, 1.0, 2.0),           # deepseek-ai/DeepSeek-R1-0528 config.json
    "deepseek/deepseek-r1-0528": (256, 8, 1.0, 2.0),
    "moonshotai/kimi-k2": (384, 8, 1.0, 2.0),             # moonshotai/Kimi-K2 config.json
    "moonshotai/kimi-k2.5": (384, 8, 0.53, 2.0),          # moonshotai/Kimi-K2.5 config.json (compressed-tensors)
    "z-ai/glm-5": (256, 8, 1.0, 2.0),                     # zai-org/GLM-5 config.json
    "z-ai/glm-4.5": (160, 8, 2.0, 2.0),                   # zai-org/GLM-4.5 config.json
    "qwen/qwen3.5-397b-a17b": (512, 10, 1.0, 2.0),        # Qwen/Qwen3.5-397B-A17B config.json
    "qwen/qwen3-235b-a22b": (128, 8, 2.0, 2.0),           # Qwen/Qwen3-235B-A22B-Instruct-2507 config.json
    "qwen/qwen3-30b-a3b": (128, 8, 2.0, 2.0),             # Qwen/Qwen3-30B-A3B-Instruct-2507 config.json
    "qwen/qwen3-coder-30b-a3b-instruct": (128, 8, 2.0, 2.0),
    "qwen/qwen3-coder": (160, 8, 2.0, 2.0),
    "qwen/qwen3-coder-480b-a35b-instruct-fp8": (160, 8, 1.0, 1.0),
    "minimax/minimax-m2.5": (256, 8, 1.0, 2.0),           # MiniMaxAI/MiniMax-M2.5 config.json
    "openai/gpt-oss-120b": (128, 4, 0.53, 2.0),           # openai/gpt-oss-120b config.json (mxfp4)
    "openai/gpt-oss-20b": (32, 4, 0.53, 2.0),             # openai/gpt-oss-20b config.json (mxfp4)
    "mistralai/mixtral-8x7b-instruct": (8, 2, 2.0, 2.0),  # mistralai/Mixtral-8x7B-Instruct-v0.1 config.json
    "mistralai/mixtral-8x22b-instruct": (8, 2, 2.0, 2.0), # mistralai/Mixtral-8x22B-Instruct-v0.1 config.json
    "meta-llama/llama-4-maverick": (128, 1, 1.0, 2.0),    # Llama-4-Maverick-17B-128E (top-1 router)
    "meta-llama/llama-4-scout": (16, 1, 2.0, 2.0),        # Llama-4-Scout-17B-16E (top-1 router)
    "google/gemma-4-26b-a4b-it": (128, 8, 2.0, 2.0),      # google/gemma-4-26b-a4b-it config.json (+1 shared expert, BF16)
}

# Models trained/released natively at lower precision (avoids 32-GPU FP16 inflation).
MODEL_NATIVE_QUANT: dict[str, str] = {
    "qwen/qwen3-coder-480b-a35b-instruct-fp8": "fp8",
    "deepseek/deepseek-chat": "fp8",
    "deepseek/deepseek-chat-v3": "fp8",
    "deepseek/deepseek-chat-v3-0324": "fp8",
    "deepseek/deepseek-v3.1": "fp8",
    "deepseek/deepseek-r1": "fp8",
    "deepseek/deepseek-r1-0528": "fp8",
    "moonshotai/kimi-k2": "fp8",
    "moonshotai/kimi-k2.5": "int4",      # Native QAT INT4 checkpoint; InferenceX runs FP4
    "z-ai/glm-5": "fp8",
    "qwen/qwen3.5-397b-a17b": "fp8",
    "minimax/minimax-m2.5": "fp8",
    "openai/gpt-oss-120b": "fp4",
    "openai/gpt-oss-20b": "fp4",
}

QUANT_TO_BITS: dict[str, int] = {
    "fp4": 4, "int4": 4, "nvfp4": 4, "mxfp4": 4,
    "fp6": 6,
    "fp8": 8, "int8": 8,
    "fp16": 16, "bf16": 16,
    "fp32": 32,
}

# Providers running custom non-GPU accelerators where GPU curves do not apply.
NON_GPU_PROVIDERS: dict[str, str] = {
    "Groq": "Groq LPU",
    "Cerebras": "Cerebras WSE",
    "SambaNova": "SambaNova RDU",
    "Tenstorrent": "Tenstorrent accelerator",
}

# --- External JSON reference tables -----------------------------------------
CATALOGUE = json.loads((DATA / "provider_catalogue.json").read_text(encoding="utf-8"))


def _provider_aliases(services: dict) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for key, service in services.items():
        for alias in (key, service["label"], service.get("slug", key)):
            if aliases.setdefault(alias.casefold(), key) != key:
                raise ValueError(f"Ambiguous provider alias {alias!r}")
    return aliases


PROVIDER_ALIASES = _provider_aliases(CATALOGUE["services"])
SPECIALIST_PROVIDERS = {
    key: ", ".join(service["outputs"]) for key, service in CATALOGUE["services"].items()
    if service["outputs"] and "text" not in service["outputs"]
}


def provider_key(provider: str | None) -> str | None:
    """Resolve a service label or registry slug. Never infer a host from its parent."""
    return PROVIDER_ALIASES.get((provider or "").strip().casefold(), provider)


_DB = json.loads((DATA / "provider_zones.json").read_text())
PROVIDER_ZONES: dict[str, dict] = _DB["providers"]
GROUP_WEIGHTS: dict[str, dict[str, float]] = _DB.get("group_weights", {})

_ANNUAL_DB = json.loads((DATA / "annual_intensity.json").read_text())
ANNUAL_INTENSITY: dict[str, dict] = _ANNUAL_DB["zones"]
FALLBACK_INTENSITY: dict[str, float] = {z: e["intensity"] for z, e in ANNUAL_INTENSITY.items()}

# Google hourly carbon-free energy share per Cloud region (contracts view only, never the headline).
_CFE_PATH = DATA / "google_cfe.json"
_CFE_DB = json.loads(_CFE_PATH.read_text()) if _CFE_PATH.exists() else {"_meta": {}, "regions": {}}
GOOGLE_CFE: dict[str, float] = _CFE_DB["regions"]
GOOGLE_CFE_YEAR: int | None = _CFE_DB["_meta"].get("year")
EF_GAS_LIFECYCLE = grid.FACTORS["lifecycle"]["gas"]   # floor for the intensity of a grid's non-clean generation

_IX_PATH = DATA / "inferencex_power.json"
_IX_DB = json.loads(_IX_PATH.read_text()) if _IX_PATH.exists() else {}
INFERENCEX_POWER: dict[str, dict] = _IX_DB.get("models", {})
INFERENCEX_ALIASES: dict[str, str] = _IX_DB.get("aliases", {})

_HW_PATH = DATA / "provider_hardware.json"
PROVIDER_HARDWARE: dict = json.loads(_HW_PATH.read_text()) if _HW_PATH.exists() else {}
# Chips with little or no measured energy, for hardware= only. Kept apart so the frozen benchmark inputs don't change.
PROVIDER_HARDWARE.setdefault("hardware", {}).update(
    json.loads((DATA / "opt_in_hardware.json").read_text(encoding="utf-8"))["hardware"])

_DC_PATH = DATA / "dc_power_hierarchy.json"
DC_POWER_HIERARCHY: dict = json.loads(_DC_PATH.read_text(encoding="utf-8")) if _DC_PATH.exists() else {}
_DC_ARCHETYPES: dict[str, dict] = {
    str(a["id"]): a for a in DC_POWER_HIERARCHY.get("archetypes", []) if isinstance(a, dict) and a.get("id")
}
_NON_GPU_FLOOR_KEY = {
    "cerebras_cs3": "Cerebras",
    "groq_lpu_v1": "Groq",
    "sambanova_sn40l": "SambaNova",
    "tenstorrent_galaxy": "Tenstorrent",
}
# arXiv:2604.10852 measured these two (SambaNova on the older SN30). Groq's and Tenstorrent's floors are our assumptions.
MEASURED_IDLE_PROVIDERS = frozenset({"Cerebras", "SambaNova"})
NON_GPU_IDLE_FLOORS: dict[str, float] = {
    _NON_GPU_FLOOR_KEY[str(row["id"])]: round(float(row["idle_pct"]) / 100.0, 3)
    for row in DC_POWER_HIERARCHY.get("non_gpu_idle_floors", [])
    if isinstance(row, dict) and str(row.get("id")) in _NON_GPU_FLOOR_KEY
}

# ISO/IEC 30134-2 physical meter boundaries for every Gramly energy_source.
# Point A = Utility meter (E_DC = IT x PUE); Point D = PUE Cat 3 (server AC wall input);
# NVML = GPU board module input (misses PSU/fans/host/fabric/PUE unless escalated).
METER_BOUNDARIES: dict[str, dict[str, str]] = {
    "server_ac": {
        "it_boundary": "point_d_pue3",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (measured whole-server AC wall power)",
    },
    "server_rate": {
        "it_boundary": "point_d_pue3_modeled",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (measured throughput x modelled server AC watts)",
    },
    "server_forecast": {
        "it_boundary": "point_d_pue3_modeled",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (benchmark throughput x modelled server AC watts)",
    },
    "tier1_empirical_exact": {
        "it_boundary": "point_d_pue3_modeled",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (InferenceX modelled whole-node IT)",
    },
    "tier2_empirical_scaled": {
        "it_boundary": "point_d_pue3_modeled",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (hardware-scaled InferenceX whole-node IT)",
    },
    "tier3_arch_interpolated": {
        "it_boundary": "nvml_to_point_d",
        "utility_boundary": "point_a_utility",
        "label": "NVML board telemetry escalated to Point D IT via IT/GPU model",
    },
    "tier3_moe_routing_physics": {
        "it_boundary": "nvml_to_point_d",
        "utility_boundary": "point_a_utility",
        "label": "NVML physics (MoE routing) escalated to Point D IT via IT/GPU model",
    },
    "tier3_moe_routing_large_ep": {
        "it_boundary": "nvml_to_point_d",
        "utility_boundary": "point_a_utility",
        "label": "NVML physics (large-EP fleet) escalated to Point D IT via IT/GPU model",
    },
    "tier4_parametric_hw": {
        "it_boundary": "parametric_point_d",
        "utility_boundary": "point_a_utility",
        "label": "Parametric GPU law escalated to Point D IT via IT/GPU model",
    },
    "tier5_parametric_h100_fallback": {
        "it_boundary": "parametric_point_d",
        "utility_boundary": "point_a_utility",
        "label": "Parametric H100 fallback escalated to Point D IT via IT/GPU model",
    },
}


def _tree_share_map(node: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    nid = node.get("id")
    if isinstance(nid, str):
        out[nid] = float(node.get("share_of_facility_active", 0.0))
    for child in node.get("children", []) or []:
        if isinstance(child, dict):
            out.update(_tree_share_map(child))
    return out


def _rack_profile_for_hardware(hardware_class: str | None) -> str:
    hw_key = (hardware_class or "").lower().strip()
    if hw_key.startswith("mix:"):
        racks = {PROVIDER_HARDWARE["hardware"].get(key, {}).get("rack_profile")
                 for key in hw_key[4:].split("+")}
        if len(racks) == 1 and None not in racks:
            return str(racks.pop())
    if hw_key in PROVIDER_HARDWARE.get("hardware", {}):
        rp = PROVIDER_HARDWARE["hardware"][hw_key].get("rack_profile")
        if rp in RACK_PROFILES:
            return str(rp)
    if hw_key.startswith("tpu"):
        return "tpu_pod"
    if hw_key in {"gb200", "gb300", "mi355x", "trainium3", "ascend_910c", "vr200", "maia200"}:
        return "liquid_orv3"
    return "air_node"


def pue_meter_boundary(provider: str | None, pue_source: str | None = None) -> dict[str, str | bool]:
    """Return ISO/IEC 30134-2 PUE category metadata for a provider/source."""
    p_entry = PROVIDER_ZONES.get(provider_key(provider) or "") or {}
    raw_cat = p_entry.get("pue_category")
    if pue_source == "user":
        cat = "user_supplied"
    elif isinstance(raw_cat, str) and raw_cat in {"PUE_1", "PUE_2", "PUE_3"}:
        cat = raw_cat
    else:
        cat = "undisclosed"
    has_gap = cat != "PUE_3"
    return {
        "pue_category": cat,
        "pdu_whip_gap_possible": has_gap,
        "note": (
            "ISO/IEC 30134-2 PUE category undisclosed or upstream of server receptacle (Point B/C vs Point D); "
            "2-4% floor PDU and whip losses may sit between reported PUE and server IT input."
            if has_gap else
            "PUE boundary aligned with ISO/IEC 30134-2 IT equipment input (Point D / PUE_3)."
        ),
    }


def power_breakdown(
    it_wh: float,
    pue: float,
    *,
    hardware_class: str | None = None,
    idle_overhead: float = IDLE_OVERHEAD_MID,
    meter_g: float | None = None,
    serving_regime: str = "single_node",
    provider: str | None = None,
    energy_source: str | None = None,
    pue_source: str | None = None,
    rack_profile: str | None = None,
) -> dict:
    """Decompose total utility-meter energy (Wh, and optional gCO2e) across the L0-L7 DC hierarchy.

    Backed directly by data/dc_power_hierarchy.json so shares strictly conserve:
      facility_wh + fleet_idle_wh + cluster_fabric_wh + rack_host_wh + vrm_pdn_wh + active_silicon_wh == utility_wh.
    """
    it_val = max(0.0, float(it_wh))
    pue_val = max(1.0, float(pue))
    idle_val = 1.0 if (energy_source or "").startswith("server_") else max(1.0, float(idle_overhead))
    utility_wh = it_val * pue_val
    facility_wh = utility_wh - it_val
    active_it_wh = it_val / idle_val
    fleet_idle_wh = it_val - active_it_wh

    rp = rack_profile if rack_profile in RACK_PROFILES else _rack_profile_for_hardware(hardware_class)
    arch_id = str(RACK_PROFILES[rp]["archetype_id"])
    arch: dict = _DC_ARCHETYPES.get(arch_id) or next(iter(_DC_ARCHETYPES.values()), {}) or {}
    shares = _tree_share_map(arch.get("tree", {})) if arch else {}

    fac_tot = shares.get("facility_overhead", 0.200) or 1.0
    cool_f = shares.get("cooling_plant", 0.135) / fac_tot
    elec_f = shares.get("electrical_losses", 0.055) / fac_tot
    misc_f = max(0.0, 1.0 - cool_f - elec_f)

    it_tot = shares.get("it_equipment", 0.800) or 1.0
    # A node input excludes external switches. Condition the reference shares
    # on the equipment inside that boundary, preserving the original IT Wh.
    distributed = serving_regime == "large_ep" and not (energy_source or "").startswith("server_")
    fabric = shares.get("cluster_fabric", 0.056)
    if not distributed:
        it_tot -= fabric
    l3_f = fabric / it_tot if distributed else 0.0
    psu_f = shares.get("rack_psu_conversion", 0.060) / it_tot
    fan_f = shares.get("chassis_fans", 0.052) / it_tot
    nvs_f = shares.get("nvswitch_fabric", 0.060) / it_tot
    host_f = shares.get("host_subsystems", 0.134) / it_tot
    vrm_f = shares.get("gpu_vrm_pdn", 0.061) / it_tot
    sil_f = max(0.0, 1.0 - (l3_f + psu_f + fan_f + nvs_f + host_f + vrm_f))

    sil_tot = shares.get("active_silicon", 0.377) or 1.0
    tc_f = shares.get("tensor_compute", 0.170) / sil_tot
    hbm_f = shares.get("hbm_memory", 0.102) / sil_tot
    sram_f = shares.get("on_die_sram", 0.049) / sil_tot
    serdes_f = max(0.0, 1.0 - (tc_f + hbm_f + sram_f))

    cooling_wh = facility_wh * cool_f
    electrical_losses_wh = facility_wh * elec_f
    building_misc_wh = facility_wh * misc_f

    cluster_fabric_wh = active_it_wh * l3_f
    rack_psu_wh = active_it_wh * psu_f
    chassis_fans_wh = active_it_wh * fan_f
    nvswitch_wh = active_it_wh * nvs_f
    host_subsystems_wh = active_it_wh * host_f
    rack_host_wh = rack_psu_wh + chassis_fans_wh + nvswitch_wh + host_subsystems_wh
    vrm_pdn_wh = active_it_wh * vrm_f
    active_silicon_wh = active_it_wh * sil_f

    def _r(x: float) -> float:
        return round(x, 8)

    mb = METER_BOUNDARIES.get(str(energy_source or ""), {
        "it_boundary": "point_d_pue3_modeled",
        "utility_boundary": "point_a_utility",
        "label": "Point D / PUE Cat 3 (modelled IT)",
    })
    pue_mb = pue_meter_boundary(provider, pue_source)

    out: dict = {
        "archetype_id": arch_id,
        "archetype_label": arch.get("label", arch_id),
        "rack_profile": rp,
        "serving_regime": serving_regime,
        "meter_boundary": mb,
        "pue_meter_boundary": pue_mb,
        "utility_wh": _r(utility_wh),
        "facility_wh": _r(facility_wh),
        "facility_detail_wh": {
            "cooling_plant": _r(cooling_wh),
            "electrical_losses": _r(electrical_losses_wh),
            "building_misc": _r(building_misc_wh),
        },
        "fleet_idle_wh": _r(fleet_idle_wh),
        "cluster_fabric_wh": _r(cluster_fabric_wh),
        "rack_host_wh": _r(rack_host_wh),
        "rack_host_detail_wh": {
            "rack_psu_conversion": _r(rack_psu_wh),
            "chassis_fans": _r(chassis_fans_wh),
            "nvswitch_fabric": _r(nvswitch_wh),
            "host_subsystems": _r(host_subsystems_wh),
        },
        "vrm_pdn_wh": _r(vrm_pdn_wh),
        "active_silicon_wh": _r(active_silicon_wh),
        "active_silicon_detail_wh": {
            "tensor_compute": _r(active_silicon_wh * tc_f),
            "hbm_memory": _r(active_silicon_wh * hbm_f),
            "on_die_sram": _r(active_silicon_wh * sram_f),
            "serdes_leakage": _r(active_silicon_wh * serdes_f),
        },
        "shares_of_utility": {
            "facility": round(facility_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
            "fleet_idle": round(fleet_idle_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
            "cluster_fabric": round(cluster_fabric_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
            "rack_host": round(rack_host_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
            "vrm_pdn": round(vrm_pdn_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
            "active_silicon": round(active_silicon_wh / utility_wh, 4) if utility_wh > 0 else 0.0,
        },
        "l3_fabric_note": (
            "Illustrative cluster fabric allocation from the distributed reference archetype."
            if distributed else "External cluster switches excluded from the server input."
        ),
    }
    if provider in NON_GPU_IDLE_FLOORS:
        out["non_gpu_idle_floor_pct"] = round(NON_GPU_IDLE_FLOORS[provider] * 100.0, 1)
    if meter_g is not None:
        g_val = max(0.0, float(meter_g))
        ratio = (g_val / utility_wh) if utility_wh > 0 else 0.0
        out["co2e_g"] = {
            "utility": _r(g_val),
            "facility": _r(facility_wh * ratio),
            "fleet_idle": _r(fleet_idle_wh * ratio),
            "cluster_fabric": _r(cluster_fabric_wh * ratio),
            "rack_host": _r(rack_host_wh * ratio),
            "vrm_pdn": _r(vrm_pdn_wh * ratio),
            "active_silicon": _r(active_silicon_wh * ratio),
        }
    return out

DEFAULT_CANDIDATES = list(_DB["groups"]["GLOBAL"])

# Facility-class PUE bands when provider fleet PUE is not explicitly published.
# Re-anchored to Uptime Institute Global Data Center Survey 2025 (weighted avg 1.54 across n=681;
# size-weighted 1.36) and LBNL 2024/2025 US data-centre class priors (LBNL-2001637 / LBNL-2001758).
PUE_CLASS_BANDS: dict[str, tuple[float, float, float]] = {
    "hyperscaler": (1.06, 1.12, 1.20),
    "ai_factory": (1.10, 1.18, 1.30),
    "neocloud_colo": (1.15, 1.25, 1.40),
    "chinese_hyperscale": (1.18, 1.22, 1.26),
    "retail_colo": (1.30, 1.45, 1.54),
}
DEFAULT_PUE_BAND = (1.10, 1.25, 1.54)  # high edge anchored to Uptime 2025 survey weighted average (1.54)
DEFAULT_PUE = DEFAULT_PUE_BAND[1]


_MODEL_ALIASES = {
    "qwen/qwen3-coder-480b-a35b-instruct": "qwen/qwen3-coder",
    "qwen3-coder-480b-a35b-instruct": "qwen/qwen3-coder",
    "qwen3-coder-480b-a35b-instruct-fp8": "qwen/qwen3-coder-480b-a35b-instruct-fp8",
    "qwen3-coder-30b-a3b-instruct": "qwen/qwen3-coder-30b-a3b-instruct",
}

MODEL_CAVEATS = dict.fromkeys(
    ("qwen/qwen3-coder", "qwen/qwen3-coder-480b-a35b-instruct-fp8"),
    "Qwen3 Coder 480B estimates may be low. The model does not explicitly account for communication between GPUs.",
)


def resolve_model_id(model: str) -> str:
    """Deterministically normalize an OpenRouter model slug without fuzzy matching.

    Maps exact checkpoint aliases and strips known routing suffixes (:free, :nitro, :floor, :exacto, :extended,
    :thinking, :online). Never performs fuzzy or substring matching so unknown models
    (e.g. closed models or new parameter sizes) fail explicitly instead of silently
    aliasing another model.
    """
    cleaned = (model or "").strip()
    if cleaned in MODELS:
        return cleaned
    low = cleaned.lower()
    if low in MODELS:
        return low
    for suffix in OPENROUTER_MODEL_SUFFIXES:
        if low.endswith(suffix):
            low = low[:-len(suffix)]
            break
    return _MODEL_ALIASES.get(low, low)


def unsupported_workload(model: str, provider: str | None = None,
                         workload: str | None = None) -> str | None:
    """Return a reason for withholding a text estimate, including for custom sizes."""
    if workload and workload not in ("text", "autoregressive_text"):
        return workload
    models = CATALOGUE["specialist_models"]
    return (models.get(model.strip().lower()) or models.get(resolve_model_id(model))
            or SPECIALIST_PROVIDERS.get(provider_key(provider) or ""))


def require_text(model: str, provider: str | None, workload: str | None = None) -> None:
    reason = unsupported_workload(model, provider, workload)
    if reason:
        raise ValueError(f"Unsupported workload: {reason}. The estimator covers text generation only.")


def model_arch(model: str, total_b: float, active_b: float) -> str:
    """Return architecture class: 'dense', 'mla_moe', 'hybrid_moe', or 'gqa_moe'."""
    if model in MODEL_ARCH:
        return MODEL_ARCH[model]
    return "dense" if active_b >= 0.99 * total_b else "gqa_moe"


def model_context_profile(model: str, total_b: float, active_b: float) -> tuple[float, float]:
    """Return (L_star, L_kv) context scaling lengths for a model."""
    arch = model_arch(model, total_b, active_b)
    l_star = MODEL_L_STAR.get(model, ARCH_DEFAULT_CONTEXT[arch][0])
    l_kv = DENSE_LARGE_L_KV if (arch == "dense" and active_b >= 40.0) else ARCH_DEFAULT_CONTEXT[arch][1]
    return (l_star, l_kv)


# Sliding-window (local) attention layers: (BF16 bytes per context token across local layers, window tokens).
# Local layers' attended history grows with context only until the window fills, then stays flat, so the
# decode KV-read term is global_bytes * L + local_bytes * min(L, window) (Gemma 2/3 tech reports; HF configs).
MODEL_KV_LOCAL: dict[str, tuple[float, float]] = {
    "google/gemma-2-9b-it": (172_032.0, 4096.0),      # 2*21*8*256*2 (21 local layers, 4096-token window)
    "google/gemma-2-27b-it": (188_416.0, 4096.0),     # 2*23*16*128*2 (23 local layers, 4096-token window)
    "google/gemma-3-12b-it": (327_680.0, 1024.0),     # 2*40*8*256*2 (40 local layers, 1024-token window)
    "google/gemma-3-27b-it": (425_984.0, 1024.0),     # 2*52*16*128*2 (52 local layers, 1024-token window)
    "google/gemma-4-31b-it": (819_200.0, 1024.0),     # 2*50*16*256*2 (50 local layers, 1024-token window)
    "google/gemma-4-26b-a4b-it": (204_800.0, 1024.0), # 2*25*8*256*2 (25 local layers, 1024-token window)
    "openai/gpt-oss-120b": (36_864.0, 128.0),         # 2*18*8*64*2 (18 banded layers, 128-token window)
    "openai/gpt-oss-20b": (24_576.0, 128.0),          # 2*12*8*64*2 (12 banded layers, 128-token window)
}


def model_kv_local(model: str) -> tuple[float, float]:
    """Return (local_bytes_per_tok, window) for sliding-window layers, or (0, 0) if none."""
    return MODEL_KV_LOCAL.get(model, (0.0, 0.0))


def _mean_min_window(l0: float, o: float, win: float) -> float:
    """Mean of min(L, win) for L uniform on [l0, l0 + o] (decode context trajectory)."""
    l0 = max(0.0, float(l0))
    o = max(0.0, float(o))
    if o <= 0.0:
        return min(l0, win)
    l1 = l0 + o
    if l1 <= win:
        return l0 + 0.5 * o
    if l0 >= win:
        return win
    return (0.5 * (win * win - l0 * l0) + win * (l1 - win)) / o


def kv_attended_bytes(kv_b: float, l0: float, o: float,
                      kv_local_b: float = 0.0, kv_window: float = 0.0) -> float:
    """Mean attended KV bytes per decode step: global layers grow with L, local layers cap at the window."""
    att = kv_b * (max(0.0, l0) + 0.5 * max(0.0, o))
    if kv_local_b > 0.0 and kv_window > 0.0:
        att += kv_local_b * _mean_min_window(l0, o, kv_window)
    return att


def model_kv_bytes_per_tok(model: str, total_b: float, active_b: float) -> float:
    """Return verified BF16 KV-cache bytes per token of context growth (HF config.json or arch fallback)."""
    if model in MODEL_KV_BYTES_PER_TOK:
        return float(MODEL_KV_BYTES_PER_TOK[model])
    arch = model_arch(model, total_b, active_b)
    if arch == "mla_moe":
        return 75_000.0
    if arch == "hybrid_moe":
        return 35_000.0
    # Dense GQA fallback: 42 KB * sqrt(P_b) tracks 7B..405B GQA models within ~10%
    low, scale, high = FALLBACK_KV[arch]
    size = max(active_b, 1.0) if arch == "gqa_moe" else math.sqrt(max(total_b, 1.0))
    return max(low, min(high, scale * size))


def speculative_decode_band(mode: str | None, batch: int, is_moe: bool) -> tuple[float, float, float]:
    """Return (low, mid, high) decode energy multiplier for opt-in speculative decoding (arXiv:2610.40287).

    Strictly opt-in because weak drafters (e.g. n-gram) increase energy at B=64 on 10/11 models.
    The paper reports only the best scheme per model and batch (Table 2), with CUDA graph capture on.
    Its 54% single-stream median is the best scheme per model across all 11 models, not an MTP figure.
      MTP, MoE (cells where MTP was best): B=1 saves 15-39%; B=64 saves 15-36%.
      MTP, dense: never best at B=1 (block drafters lead at 54-77%); at B=8 saves 48-62%; at B=64 25-52%.
      EAGLE3: never best in any cell, so no direct saving is reported. On the dense Qwen3 models it is
        bounded by the best scheme (54-62% at B=1), and at B=64 it costs energy on Qwen3-14B (Section 4).
        On MoE (GLM-4.7-Flash) it is bounded by the MTP head (22% at B=1, 15% at B=64).
    EAGLE bands therefore reach above 1.0x, and arXiv:2602.09113 measures a 1.30x worst case at B=1. Above B=64, bands fade toward 1.0x by B=512.
    """
    m = (mode or "none").lower().strip()
    if m not in SPECULATIVE_MODES:
        raise ValueError(f"Unknown speculative mode {mode!r}; expected one of {sorted(SPECULATIVE_MODES)}")
    if m == "none":
        return (1.0, 1.0, 1.0)
    if m == "mtp":
        b1 = (0.61, 0.70, 0.85) if is_moe else (0.40, 0.55, 0.75)
        b64 = (0.64, 0.72, 0.85) if is_moe else (0.48, 0.65, 0.85)
    elif m == "draft_model":
        # Standalone draft model (CoGA-20/DyGA-20, arXiv:2602.09113 Table 1, B=1, RTX A5000/A6000).
        # Over the 30 GPU-energy cells for its six decoder-only pairs, 1/saving runs 0.72-1.56 with
        # median 1.16; the worst whole-system cell is 1.59. It saves energy on Llama coding and maths
        # and costs energy on summarisation. No MoE or larger batch was measured, so the same band
        # is used for both.
        b1 = b64 = (0.72, 1.16, 1.59)
    else:  # eagle: EAGLE-3 costs 30% more on Llama-70B summarisation (arXiv:2602.09113, B=1)
        b1 = (0.78, 0.90, 1.30) if is_moe else (0.45, 0.65, 1.30)
        b64 = (0.85, 0.97, 1.30) if is_moe else (0.75, 0.92, 1.30)
    b = max(1.0, float(batch))
    if b <= 64.0:
        t = math.log2(b) / 6.0  # 0.0 at B=1 -> 1.0 at B=64
        return (
            round(b1[0] + t * (b64[0] - b1[0]), 4),
            round(b1[1] + t * (b64[1] - b1[1]), 4),
            round(b1[2] + t * (b64[2] - b1[2]), 4),
        )
    # Above B=64, fade the band linearly in log2(B) toward 1.0x by B=512 (compute-bound ridge)
    fade = min(1.0, (math.log2(b) - 6.0) / 3.0)
    return (
        round(b64[0] + fade * (1.0 - b64[0]), 4),
        round(b64[1] + fade * (1.0 - b64[1]), 4),
        round(b64[2] + fade * (1.0 - b64[2]), 4),
    )


def token_energy_time_sensitivity(
    streamed_tps: float | None,
    weights: dict[str, float] | None,
    gpus: float,
    batch: int,
    total_b: float,
    active_b: float,
    quant_bits: int,
    kv_bytes_per_tok: float,
    l_bar: float,
) -> tuple[float | None, float | None]:
    """Token-Energy Law (arXiv:2610.28576) realised-time P_tau*tau sensitivity check (IT J/out-tok).

    Returns (time_term_it_j, full_law_it_j). Both are None if streamed_tps is absent;
    full_law_it_j is populated for dense models where the Token-Energy Law coefficients apply.
    """
    if not streamed_tps or streamed_tps <= 0:
        return (None, None)
    hw_table = PROVIDER_HARDWARE.get("hardware", {})
    w_map = weights or {"h100": 1.0}
    c_j = alpha_j = beta_j = p_tau_w = 0.0
    for g, wt in w_map.items():
        if g in {"b200", "b300", "gb200", "gb300"}:
            c_g, a_g, b_g, pt_g = TOKEN_ENERGY_LAW_BLACKWELL
        elif g in {"h100", "h200", "h800"}:
            c_g, a_g, b_g, pt_g = TOKEN_ENERGY_LAW_HOPPER
        else:
            tdp = float((hw_table.get(g) or {}).get("tdp_w", 700.0))
            c_g, a_g, b_g, pt_g = (0.013, 0.118, 0.185, round(0.18 * tdp, 1))
        c_j += wt * c_g
        alpha_j += wt * a_g
        beta_j += wt * b_g
        p_tau_w += wt * pt_g
    tau_agg_s = 1.0 / (max(float(batch), 1.0) * float(streamed_tps))
    e_time_gpu_j = max(float(gpus), 1.0) * p_tau_w * tau_agg_s
    e_time_it_j = round(e_time_gpu_j * IT_TO_GPU_RATIO, 4)
    is_dense = active_b >= 0.99 * total_b
    if not is_dense:
        return (e_time_it_j, None)
    bpp = QUANT_TO_BYTES.get(quant_bits, quant_bits / 8.0)
    q_w = (total_b * bpp) / max(float(batch), 1.0)
    q_kv = kv_bytes_per_tok * (max(0.0, l_bar) + 1.0) / 1e9
    e_law_gpu_j = c_j + alpha_j * q_w + beta_j * q_kv + e_time_gpu_j
    return (e_time_it_j, round(e_law_gpu_j * IT_TO_GPU_RATIO, 4))


def _combine_log_rss(mid: float, factors: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Combine independent asymmetric uncertainty factors in log space via root-sum-square.

    Reduces to the exact bound when only one factor has spread; prevents multiplying
    every worst-case corner simultaneously into unrealistically wide bands.

    Zero endpoints are kept: a factor whose low is 0 (e.g. a carbon-free candidate) makes the
    combined low 0, and a factor whose mid is 0 but high is positive keeps a positive high
    (that factor's high, times the other factors' upward spread).
    """
    s_lo = 0.0
    s_hi = 0.0
    zero_low = False
    abs_hi = 1.0
    has_zero_mid = False
    for lo, m, hi in factors:
        if m > 0:
            abs_hi *= m
            if lo <= 0:
                zero_low = True
            elif lo < m:
                s_lo += math.log(m / lo) ** 2
            if hi > m:
                s_hi += math.log(hi / m) ** 2
        else:
            has_zero_mid = True
            abs_hi *= max(hi, 0.0)
    if mid <= 0:
        return (0.0, abs_hi * math.exp(math.sqrt(s_hi)) if has_zero_mid else 0.0)
    return (0.0 if zero_low else mid * math.exp(-math.sqrt(s_lo)), mid * math.exp(math.sqrt(s_hi)))


def _interp_curve(curve: list[list[float]], target_tps: float) -> float:
    """Linear interpolation on a sorted Pareto curve [[tok_s, j_per_out], ...], clamped to endpoints."""
    if len(curve) == 1 or target_tps <= curve[0][0]:
        return float(curve[0][1])
    if target_tps >= curve[-1][0]:
        return float(curve[-1][1])
    for i in range(len(curve) - 1):
        x0, y0 = curve[i]
        x1, y1 = curve[i + 1]
        if x0 <= target_tps <= x1:
            t = (target_tps - x0) / max(x1 - x0, 1e-9)
            return float(y0 + t * (y1 - y0))
    return float(curve[-1][1])


def provider_pue_band(provider: str | None, zones: list[str] | None = None) -> tuple[tuple[float, float, float], str]:
    """Return ((low, mid, high), source) PUE band for a provider, scoped to zones when available.

    Published fleet PUEs carry a non-zero empirical band rather than zero-width points;
    per-region/campus overrides (pue_by_zone) apply when matching candidate zones are supplied.
    """
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    if not e:
        return DEFAULT_PUE_BAND, "default_band"

    # Determine provider fleet/class fallback band
    if e.get("pue_alternative"):
        # Keep the unknown-facility midpoint. No evidence for an AWS traffic share.
        low, _, high = PROVIDER_ZONES[e["pue_alternative"]]["pue_band"]
        return (min(low, DEFAULT_PUE_BAND[0]), DEFAULT_PUE, max(high, DEFAULT_PUE_BAND[2])), "scenario_union"
    if e.get("pue_band"):
        b = e["pue_band"]
        base_band = (float(b[0]), float(b[1]), float(b[2]))
        base_src = "published"
    elif e.get("pue") is not None:
        p = float(e["pue"])
        base_band = (round(max(1.02, p - 0.03), 3), p, round(p + 0.03, 3))
        base_src = "published"
    elif e.get("pue_class") in PUE_CLASS_BANDS:
        cls = e["pue_class"]
        base_band = PUE_CLASS_BANDS[cls]
        base_src = f"class:{cls}"
    else:
        base_band = DEFAULT_PUE_BAND
        base_src = "default_band"

    by_zone = e.get("pue_by_zone")
    if zones and by_zone:
        matched_any = False
        bands: list[tuple[float, float, float]] = []
        for z in zones:
            zb = by_zone.get(z)
            if zb is not None:
                matched_any = True
                bands.append((float(zb[0]), float(zb[1]), float(zb[2])))
            else:
                bands.append(base_band)
        if matched_any:
            lo = min(b[0] for b in bands)
            mid = round(statistics.fmean(b[1] for b in bands), 4)
            hi = max(b[2] for b in bands)
            src = "published_region" if base_src == "published" else "facility_scoped"
            return (lo, mid, hi), src

    return base_band, base_src


def provider_pue(provider: str | None, zones: list[str] | None = None) -> float:
    """Published or class-mid PUE for a provider (optionally zone-scoped), else DEFAULT_PUE."""
    return provider_pue_band(provider, zones=zones)[0][1]


def provider_btm_spec(provider: str | None) -> dict | None:
    """Return structured zone-scoped behind-the-meter gas blend config if reported."""
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    if not e:
        return None
    if e.get("btm"):
        return e["btm"]
    return None


def provider_btm(provider: str | None) -> bool:
    """True if behind-the-meter fossil power is reported for this provider."""
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    return bool(e and (e.get("btm") or e.get("btm_power")))


def _dated_btm_f_range(btm_spec: dict, zone: str, at_iso: str | None) -> tuple[float, float]:
    """Resolve (f_lo, f_hi) behind-the-meter gas share, honoring dated onsite_gen phases when present."""
    f_lo, f_hi = btm_spec["f_btm"]
    if not at_iso or not btm_spec.get("onsite_gen"):
        return (float(f_lo), float(f_hi))
    day = str(at_iso).strip()[:10]
    if len(day) != 10 or day[4] != "-":
        return (float(f_lo), float(f_hi))
    for plant in btm_spec["onsite_gen"]:
        if plant.get("zone") and plant["zone"] != zone:
            continue
        for ph in plant.get("phases") or []:
            start = ph.get("start_date") or "0000-01-01"
            end = ph.get("end_date") or "9999-12-31"
            if start <= day <= end and ph.get("f_btm"):
                return (float(ph["f_btm"][0]), float(ph["f_btm"][1]))
    return (float(f_lo), float(f_hi))


def blend_zone_intensity(grid_entry: dict, btm_spec: dict | None,
                         at_iso: str | None = None) -> tuple[float, float, float]:
    """Return (low, mid, high) gCO2e/kWh for a single grid zone, applying dated BTM gas blend if scoped to this zone."""
    i_grid = float(grid_entry["carbonIntensity"])
    zone = grid_entry.get("zone")
    if not btm_spec or not isinstance(zone, str) or zone not in set(btm_spec.get("zones") or []):
        return (i_grid, i_grid, i_grid)
    basis_s = grid_entry.get("basis") or ""
    is_direct = "direct" in basis_s and "lifecycle" not in basis_s
    ef_lo, ef_mid, ef_hi = btm_spec["ef_direct"] if is_direct else btm_spec["ef_lifecycle"]
    f_lo, f_hi = _dated_btm_f_range(btm_spec, zone, at_iso or grid_entry.get("datetime"))
    f_mid = 0.5 * (f_lo + f_hi)
    c_mid = f_mid * ef_mid + (1.0 - f_mid) * i_grid
    # Bilinear in (share, factor): the extremes lie on the four corners, not only the two diagonals.
    corners = [f * ef + (1.0 - f) * i_grid for f in (f_lo, f_hi) for ef in (ef_lo, ef_hi)]
    return (min(*corners, c_mid), c_mid, max(*corners, c_mid))


# --- Provider renewable contracts (accounting overlay; never the headline) ---
def provider_procurement(provider: str | None) -> dict | None:
    """Renewable-contract disclosure block from provider_zones.json, if any."""
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    return (e or {}).get("procurement")


def provider_serves(provider: str | None, endpoint_tag: str | None,
                    model: str) -> tuple[bool | None, str | None, str | None]:
    """(served, note, as_of) from the provider's dated `serves` catalogue for the tag's region.

    served is None when the provider or tag has no checked catalogue.
    """
    sv = (PROVIDER_ZONES.get(provider_key(provider) or "") or {}).get("serves")
    if not sv or not endpoint_tag or "/" not in endpoint_tag:
        return None, None, None
    for seg in (s.lower() for s in endpoint_tag.split("/")[1:]):
        cat = sv.get(seg)
        if isinstance(cat, dict):
            return model in cat.get("models", []), cat.get("notes", {}).get(model), sv.get("as_of")
    return None, None, None


def cfe_intensity(i_lb: float, cfe: float) -> tuple[float, float]:
    """(low, mid) gCO2e/kWh for load hourly-matched at carbon-free share `cfe` on a grid of physical intensity `i_lb`.

    low = (1 - cfe) * i_lb: Cloud Carbon Footprint's form, a lower bound because `cfe` already counts the
    grid's own clean share. mid = (1 - cfe) * I_nonclean with I_nonclean floored at lifecycle gas
    (unmatched hours are served by fossil plants), capped at the physical value.
    """
    c = min(1.0, max(0.0, cfe))
    lo = (1.0 - c) * i_lb
    mid = min(i_lb, (1.0 - c) * max(i_lb, EF_GAS_LIFECYCLE))
    return (lo, max(lo, mid))


def contract_views(provider: str | None, zone_grid: list[tuple[str, dict]],
                   energy_wh: tuple[float, float, float], btm_spec: dict | None = None,
                   at_iso: str | None = None) -> dict | None:
    """What the provider's renewable contracts would claim for this load. Accounting only.

    zone_grid: (raw candidate zone, grid entry) pairs. The hourly-CFE band is numeric only when every
    candidate is a Google Cloud region with a published CFE share; other providers get their claim as text.
    """
    proc = provider_procurement(provider)
    if not proc:
        return None
    out = {"matching": proc.get("matching"), "claim": proc.get("claim"), "source": proc.get("source"),
           "report_year": proc.get("report_year"), "unbundled_recs": proc.get("unbundled_recs"),
           "via_host": proc.get("via_host"), "hourly_cfe": None}
    valid = [(z, g) for z, g in zone_grid if g.get("carbonIntensity") is not None]
    regions: list[str] = [z.split(":", 1)[1] for z, _ in valid if ":" in z]
    # Every original candidate must be a disclosed Google region with intensity data; a band over the
    # survivors alone would drop the unresolved candidates silently.
    all_ok = (len(valid) == len(zone_grid) and len(regions) == len(valid)
              and all(z.startswith("gcp:") for z, _ in zone_grid))
    if (proc.get("hourly_cfe") == "google" and valid and all_ok and all(r in GOOGLE_CFE for r in regions)):
        los, mids = [], []
        for (z, g), r in zip(valid, regions):
            lo, mid = cfe_intensity(float(g["carbonIntensity"]), GOOGLE_CFE[r])
            los.append(blend_zone_intensity({**g, "carbonIntensity": lo}, btm_spec, at_iso)[0])
            mids.append(blend_zone_intensity({**g, "carbonIntensity": mid}, btm_spec, at_iso)[1])
        i_lo, i_mid, i_hi = min(los), statistics.fmean(mids), max(mids)
        e_lo, e_mid, e_hi = energy_wh
        g_mid = i_mid * e_mid / 1000
        g_lo, g_hi = _combine_log_rss(g_mid, [(e_lo, e_mid, e_hi), (i_lo, i_mid, i_hi)])
        out["hourly_cfe"] = {
            "g_low": g_lo, "g_mid": g_mid, "g_high": g_hi,
            "intensity": (i_lo, i_mid, i_hi),
            "cfe": {r: GOOGLE_CFE[r] for r in regions},
            "year": GOOGLE_CFE_YEAR,
            "source": "https://github.com/GoogleCloudPlatform/region-carbon-info",
        }
    return out


def training_line(tv: dict | None) -> str:
    """One labelled CLI line for amortised training (separate from the estimate)."""
    if not tv:
        return "amortised training: no model-level training figure published for this model"
    n = tv["lifetime_tokens"]
    return (f"amortised training (separate line, not in the total): {tv['g_mid']*1000:.2g} mg "
            f"(band {tv['g_low']*1000:.2g}-{tv['g_high']*1000:.2g} mg) for {tv['tokens']} tokens; "
            f"{tv['trainer']} final run {tv['tco2e_final_run']:,.0f} tCO2e ({tv['scope']}); "
            f"lifetime {n[0]:.0e}-{n[2]:.0e} tokens assumed")


def contract_line(cv: dict | None) -> str | None:
    """One labelled line for the CLI; the physical estimate is never replaced."""
    if not cv:
        return None
    yr = f"{cv['report_year']} report" if cv.get("report_year") else "undated"
    if cv.get("hourly_cfe"):
        h = cv["hourly_cfe"]
        cfe = ", ".join(f"{r} {c:.0%}" for r, c in h["cfe"].items())
        return (f"provider contracts (market-based claim, outside SCI; not physical): hourly-matched {h['g_low']*1000:.3f}–{h['g_high']*1000:.3f} mg "
                f"(mid {h['g_mid']*1000:.3f}); Google CFE {cfe} ({h['year']}), incrementality not tested")
    if cv.get("matching") in ("none", "unknown"):
        return f"provider contracts: {cv['claim']} (as of {cv.get('report_year') or 'unknown'})"
    return f"provider contracts (market-based claim, outside SCI; not physical): {cv['claim']} ({cv['matching']} matching; {yr})"


def _expand(zones: list[str]) -> list[str]:
    out: list[str] = []
    for z in zones:
        for x in (_DB["groups"][z[1:]] if z.startswith("@") else [z]):
            if x not in out:
                out.append(x)
    return out


def zone_weights(resolved_zones: list[str], provider: str | None = None) -> dict[str, float] | None:
    """Operating-capacity or provider-metered midpoint weights for a resolved candidate zone list.

    Returns {zone: weight} when either the provider's metered zone_weights or a matching macro
    group in provider_zones.json covers every resolved zone with positive weight; else None.
    Weights shift only i_mid and never narrow the [i_lo, i_hi] min-max candidate envelope.
    """
    if len(resolved_zones) <= 1:
        return None
    zset = set(resolved_zones)
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    pw = e.get("zone_weights") if e else None
    if pw and all((z in pw and pw[z] > 0) for z in zset):
        return {z: float(pw[z]) for z in zset}
    for gname, gzones in _DB.get("groups", {}).items():
        if zset == set(gzones) and gname in GROUP_WEIGHTS:
            gw = GROUP_WEIGHTS[gname]
            if all((z in gw and gw[z] > 0) for z in zset):
                return {z: float(gw[z]) for z in zset}
    return None


def weighted_zone_mean(resolved_zones: list[str], values: list[float],
                       weights: dict[str, float] | None) -> tuple[float, bool]:
    """Capacity-weighted mean over resolved_zones when weights cover every zone, else unweighted fmean."""
    if not values:
        return 0.0, False
    if weights and len(resolved_zones) == len(values):
        ws = [weights.get(z, 0.0) for z in resolved_zones]
        tot = sum(ws)
        if tot > 0 and all(w > 0 for w in ws):
            return sum(w * v for w, v in zip(ws, values)) / tot, True
    return statistics.fmean(values), False


# Hosts serve most open models above this size in 8 bits or fewer, and most smaller ones in 16 (data/served_precision.json).
SERVED_16BIT_MAX_B = 10.0


def assumed_precision(model: str | None) -> tuple[str | None, str, int, bool]:
    """(name, source, bits, widen high bound to 16-bit) when nobody states the serving precision.

    The maker's own format comes first. Other open models above SERVED_16BIT_MAX_B get 8 bits, the middle of what hosts
    report. Small models and models we have no size for, which includes every closed one, stay at 16.
    """
    native = MODEL_NATIVE_QUANT.get(model or "")
    if native:
        return native, "model_native", QUANT_TO_BITS[native], QUANT_TO_BITS[native] < QUANT_BITS
    if model in MODELS and MODELS[model][0] > SERVED_16BIT_MAX_B:
        return "fp8", "typical_host", QUANT_TO_BITS["fp8"], True
    return None, "default_16bit", QUANT_BITS, False


def known_precision(value: object) -> str | None:
    """A precision name we have a size for, or None. For logs and endpoint lists, where a new name must not stop the estimate."""
    name = str(value or "").strip().lower()
    return name if name in QUANT_TO_BITS else None


def _quant_from_tag(endpoint_tag: str | None) -> str | None:
    if not endpoint_tag or "/" not in endpoint_tag:
        return None
    for seg in endpoint_tag.split("/")[1:]:
        if seg.lower() in QUANT_TO_BITS:
            return seg.lower()
    return None


def _in_service(e: dict, zones: list[str], at_iso: str | None) -> list[str]:
    """Drop zones whose dated capacity (zone_dates) was not yet, or no longer, serving at at_iso.

    No call time keeps every zone. If no listed zone was serving at at_iso the result is empty: the
    provider's location at that time is unknown, and provider_zones reports no hit.
    """
    dates = e.get("zone_dates") or {}
    day = str(at_iso or "")[:10]
    if not dates or len(day) != 10:
        return zones
    kept = [z for z in zones
            if (dates.get(z, {}).get("start_date") or "0000-01-01") <= day <= (dates.get(z, {}).get("end_date") or "9999-12-31")]
    return kept


def provider_zones(provider: str | None, endpoint_tag: str | None = None,
                   data_region: str | None = None, at_iso: str | None = None) -> tuple[list[str], str] | None:
    """Candidate zones and confidence for a provider (at_iso: the call's time, for dated zones).

    None when the provider is not listed, or when none of its listed sites was serving at at_iso.
    """
    e = PROVIDER_ZONES.get(provider_key(provider) or "")
    if not e:
        return None
    tags = e.get("tags", {})
    if endpoint_tag and "/" in endpoint_tag:
        segs = [s.lower() for s in endpoint_tag.split("/")[1:]]
        hits = [s for s in segs if s in tags]
        if hits:
            chosen = next((h for h in hits if h != "global"), hits[0])
            raw_z = tags[chosen]
            base_conf = "unknown" if raw_z == ["@GLOBAL"] else e["confidence"]
            live = _in_service(e, raw_z, at_iso)
            return (_expand(live), f"{base_conf} (endpoint tag {endpoint_tag})") if live else None
    if data_region in e.get("data_region", {}):
        raw_z = e["data_region"][data_region]
        base_conf = "unknown" if raw_z == ["@GLOBAL"] else e["confidence"]
        live = _in_service(e, raw_z, at_iso)
        return (_expand(live), f"{base_conf} (data_region {data_region})") if live else None
    raw_z = e["zones"]
    base_conf = "unknown" if raw_z == ["@GLOBAL"] else e["confidence"]
    live = _in_service(e, raw_z, at_iso)
    return (_expand(live), base_conf) if live else None


def _http(url: str, headers: dict, body: dict | None = None, timeout=60) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={**headers, "Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def grid_intensity(zone: str, at_iso: str | None = None) -> dict:
    """gCO2e/kWh for a zone (or cloud region) at at_iso: live backends first, then sourced annual fallback."""
    try:
        resolved = grid.resolve_zone(zone)
    except KeyError:
        return {"zone": zone, "carbonIntensity": None, "basis": None,
                "source": "unresolved-cloud-region", "datetime": None}
    live = grid.intensity(resolved, at_iso)
    if live:
        return live
    ann = ANNUAL_INTENSITY.get(resolved)
    if ann:
        return {"zone": resolved, "carbonIntensity": ann["intensity"], "basis": ann["basis"],
                "source": f"fallback-{ann['source']}-{ann['year']}", "datetime": None}
    return {"zone": resolved, "carbonIntensity": None, "basis": None,
            "source": "fallback-missing", "datetime": None}


# --- Hardware resolution & 5-tier empirical-to-parametric energy lookup ------
def _hw_mult(gpu_family: str, is_moe: bool, quant_bits: int = QUANT_BITS) -> tuple[float, float, float]:
    """Return (low, mid, high) H100-relative energy multiplier for a GPU family.

    Weight-byte savings from <=4-bit quantization enter via QUANT_TO_BYTES; no unmeasured
    Hopper FP4 emulation cliff is stacked on top.
    """
    spec = PROVIDER_HARDWARE.get("hardware", {}).get(gpu_family)
    if not spec:
        return (1.0, 1.0, 1.0)
    arr = spec["mult_moe"] if is_moe else spec["mult_dense"]
    lo, mid, hi = float(arr[0]), float(arr[1]), float(arr[2])
    return (lo, mid, hi)


def _weights_from_spec(spec: str | dict[str, float]) -> dict[str, float]:
    if isinstance(spec, str):
        return {spec.lower(): 1.0}
    tot = sum(spec.values()) or 1.0
    return {k.lower(): float(v) / tot for k, v in spec.items()}


def resolve_hardware(provider: str | None, model: str, total_b: float, active_b: float,
                     hardware: str | None = None, quant_bits: int = QUANT_BITS) -> dict:
    """Resolve target GPU family (or weighted fleet mix) and H100-relative multiplier band."""
    provider = provider_key(provider)
    is_moe = active_b < 0.99 * total_b
    is_large_moe = is_moe and total_b >= 100.0
    hw_specs = PROVIDER_HARDWARE.get("hardware", {})

    if hardware:
        g = hardware.lower().strip()
        if g not in hw_specs:
            raise ValueError(f"Unknown hardware {hardware!r}; expected one of {sorted(hw_specs)}")
        mult = _hw_mult(g, is_moe, quant_bits=quant_bits)
        return {
            "hardware_class": g,
            "weights": {g: 1.0},
            "mult_band": mult,
            "hardware_source": "user",
            "is_non_gpu": False,
        }

    if provider in NON_GPU_PROVIDERS:
        prof = PROVIDER_HARDWARE.get("non_gpu_profiles", {}).get(provider, {})
        mb = prof.get("mult_band", [0.50, 1.00, 5.00])
        return {
            "hardware_class": "non_gpu",
            "weights": {"h100": 1.0},
            "mult_band": (float(mb[0]), float(mb[1]), float(mb[2])),
            "hardware_source": prof.get("hardware_source", "non_gpu_unmeasured_h100_proxy"),
            "is_non_gpu": True,
        }

    # Evidenced (provider, model) override
    for ov in PROVIDER_HARDWARE.get("provider_model_overrides", []):
        if ov.get("provider") == provider and model in ov.get("models", []):
            weights = _weights_from_spec(ov["hardware"])
            return _pack_hw(weights, is_moe, "provider_model_override", quant_bits=quant_bits)

    # Google also serves open models on GPUs. Borrow the existing TPU prior only for Gemini.
    if provider in {"Google", "Google Vertex", "Google Vertex AI", "Vertex AI"} and model.startswith("google/gemini-"):
        fleet = PROVIDER_HARDWARE["provider_defaults"]["Google AI Studio"]
        spec = fleet["large_moe"] if is_large_moe else fleet["dense_or_small"]
        return _pack_hw(_weights_from_spec(spec), is_moe, "gemini_tpu_assumption", quant_bits=quant_bits)

    # Provider-class default
    pdef = PROVIDER_HARDWARE.get("provider_defaults", {}).get(provider or "")
    if pdef:
        spec = pdef["large_moe"] if is_large_moe else pdef["dense_or_small"]
        weights = _weights_from_spec(spec)
        return _pack_hw(weights, is_moe, "provider_default", quant_bits=quant_bits)

    # Dated global fallback blend
    gf = PROVIDER_HARDWARE.get("global_fallback", {})
    spec = (gf.get("large_moe") if is_large_moe else gf.get("dense_or_small")) or "h100"
    as_of = gf.get("as_of", "2026-12-04")
    weights = _weights_from_spec(spec)
    return _pack_hw(weights, is_moe, f"global_blend_{as_of}", quant_bits=quant_bits)


def _pack_hw(weights: dict[str, float], is_moe: bool, source: str, quant_bits: int = QUANT_BITS) -> dict:
    if len(weights) == 1:
        g = next(iter(weights))
        cls = g
        mult = _hw_mult(g, is_moe, quant_bits=quant_bits)
    else:
        cls = "mix:" + "+".join(sorted(weights))
        lo = sum(w * _hw_mult(g, is_moe, quant_bits=quant_bits)[0] for g, w in weights.items())
        mid = sum(w * _hw_mult(g, is_moe, quant_bits=quant_bits)[1] for g, w in weights.items())
        hi = sum(w * _hw_mult(g, is_moe, quant_bits=quant_bits)[2] for g, w in weights.items())
        mult = (round(lo, 4), round(mid, 4), round(hi, 4))
    return {
        "hardware_class": cls,
        "weights": weights,
        "mult_band": mult,
        "hardware_source": source,
        "is_non_gpu": False,
    }


def _canonical_ix_model(model: str) -> str | None:
    if model in INFERENCEX_POWER:
        return model
    target = INFERENCEX_ALIASES.get(model)
    return target if target in INFERENCEX_POWER else None


def hw_it_to_gpu_band(gpu_family: str | None, batch: int = DENSE_DEFAULT_BATCH) -> tuple[float, float, float]:
    """Whole-server IT / GPU energy (lo, mid, hi) for a hardware family at a given batch size.

    A measured fleet ratio in data/provider_hardware.json (`it_to_gpu_ratio`, Google TPUs) wins, with
    the rack profile spread around it; otherwise the base-plus-slope model at the family's TDP.
    """
    spec = PROVIDER_HARDWARE.get("hardware", {}).get((gpu_family or "").lower()) if gpu_family else None
    if not spec:
        return it_to_gpu_band(700.0, "air_node", batch=batch)
    band = it_to_gpu_band(float(spec.get("tdp_w") or 700.0), spec.get("rack_profile"), batch=batch)
    if spec.get("it_to_gpu_ratio"):
        mid = float(spec["it_to_gpu_ratio"])
        return (round(mid * band[0] / band[1], 3), mid, round(mid * band[2] / band[1], 3))
    return band


def hw_it_to_gpu_ratio(gpu_family: str | None, batch: int = DENSE_DEFAULT_BATCH) -> float:
    """Mid whole-server IT / GPU energy ratio for a hardware family (see hw_it_to_gpu_band)."""
    return hw_it_to_gpu_band(gpu_family, batch=batch)[1]


def _agentic_tool_wait_bands(tool_wait_share: float, hardware_class: str | None, provider: str | None = None) -> tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """(B=1 host uplift over B=64, tool-wait idle uplift, their product) for an agent on its own server."""
    b1, b64 = hw_it_to_gpu_band(hardware_class, batch=1), hw_it_to_gpu_band(hardware_class)
    host = (round(b1[0] / b64[0], 3), round(b1[1] / b64[1], 3), round(b1[2] / b64[2], 3))
    # Groq, Cerebras, SambaNova and Tenstorrent share one hardware class, so look them up by name.
    duty = agentic_idle_duty_band(tool_wait_share, provider_key(provider) if hardware_class == "non_gpu" else hardware_class)
    return host, duty, (round(host[0] * duty[0], 3), round(host[1] * duty[1], 3), round(host[2] * duty[2], 3))


Z90 = 1.645  # standard-normal quantile of a 5-95% interval


def _row_it_j(row: dict) -> tuple[float, float, float, str, float | None]:
    """Return (lo, mid, hi, basis_label, speed) in IT J/out-tok (no PUE, no idle).

    The middle is the reading at 64 requests at once, the load we assume, or the median where the sweep
    does not reach it. The range still covers the whole sweep, as a provider's load is unknown. The p25-p75 spread (p10/p90 if absent) is widened to a
    nominal 5-95% interval for this component. Where a row is GPU-only,
    applies the per-system it_to_gpu_ratio from data/provider_hardware.json.
    """
    # Measured GPU energy plus this estimator's server model wherever a row has it; InferenceX's
    # modelled node power only for rows with no GPU measurement.
    use_it = row.get("gpu_j_p50") is None and row.get("it_j_p50") is not None
    mult_mid = 1.0 if use_it else hw_it_to_gpu_ratio(row.get("gpu_family"))
    pref = "it_j_" if use_it else "gpu_j_"
    p50 = float(row[f"{pref}p50"]) * mult_mid
    has_iqr = row.get(f"{pref}p25") is not None and row.get(f"{pref}p75") is not None
    p_lo = float(row[f"{pref}p25"] if has_iqr else row[f"{pref}p10"]) * mult_mid
    p_hi = float(row[f"{pref}p75"] if has_iqr else row[f"{pref}p90"]) * mult_mid
    # Other factors include scenario bounds, so the combined range has no calibrated coverage.
    # Widen the measured quantiles to that coverage in log space (lognormal assumption):
    # p25/p75 sit 0.6745 sigma from the median, p10/p90 sit 1.2816 sigma.
    k = Z90 / (0.6745 if has_iqr else 1.2816)
    lo = p50 * (min(p_lo, p50) / p50) ** k if p50 > 0 and p_lo > 0 else min(p_lo, p50)
    hi = p50 * (max(p_hi, p50) / p50) ** k if p50 > 0 else max(p_hi, p50)
    basis_label = "it_modeled" if use_it else f"gpu_measured_x{mult_mid:.2f}"
    at_load = row.get(f"{pref}at_{BATCH}")
    mid = float(at_load) * mult_mid if at_load else p50
    med_tps = (row.get(f"interactivity_tok_s_at_{BATCH}") if at_load else None) or row.get("interactivity_tok_s_p50")
    return (min(lo, mid), mid, max(hi, mid), basis_label, round(float(med_tps), 1) if med_tps else None)


def _streamed_speed_sensitivity_j(row: dict, streamed_tps: float | None) -> float | None:
    """Optional informational IT J/out-tok from the binned median curve for streamed calls only."""
    if not streamed_tps or streamed_tps <= 0:
        return None
    use_it = row.get("gpu_j_p50") is None and row.get("it_j_p50") is not None
    curve = row.get("curve_it") if use_it else row.get("curve_gpu")
    if not curve or len(curve) < 2:
        return None
    mult = 1.0 if use_it else hw_it_to_gpu_ratio(row.get("gpu_family"))
    clamped = max(float(curve[0][0]), min(float(curve[-1][0]), float(streamed_tps)))
    return round(_interp_curve(curve, clamped) * mult, 3)


# The MI325X runs 4-bit weights in software, and its 8-bit Qwen3.5 run reads 2.6 times the H100's where our factor for
# the chip is 1.2. Its rows stand for that chip only.
IX_CHIPS_NOT_TRANSFERRED = frozenset({"mi325x"})


def _pick_ix_row(rows: list[dict], gpu_family: str | None, scenario: str,
                 q_bits: int, strict_precision: bool, *,
                 target_hw_mid: float | None = None,
                 target_fp4: bool | None = None,
                 is_moe: bool = True) -> dict | None:
    """Pick the best single-GPU measured InferenceX row matching gpu_family (if given), scenario, and precision."""
    cands = [r for r in rows if r.get("basis") != "gpu_tdp_provisioned"]
    if not cands:
        return None
    if gpu_family is not None:
        cands = [r for r in cands if r["gpu_family"] == gpu_family]
    else:
        cands = [r for r in cands if r["gpu_family"] not in IX_CHIPS_NOT_TRANSFERRED]
    if not cands:
        return None
    # A chip's reading at the assumed precision comes first, even at the other prompt length: 4-bit can halve the energy.
    # That holds for a chip we borrow from too, or the precision would change with the length of the prompt.
    exact = {r["gpu_family"] for r in cands if QUANT_TO_BITS.get(r["precision"], 16) == q_bits}
    cands = [r for r in cands if r["gpu_family"] not in exact or QUANT_TO_BITS.get(r["precision"], 16) == q_bits]
    # Prefer requested scenario, else fall back to the other scenario
    sc_cands = [r for r in cands if r["scenario"] == scenario]
    cands = sc_cands or cands

    # Precision matching: exact if user/OpenRouter reported precision; otherwise prefer exact
    # precision except in Tier-2 transfer to an FP4-native GPU where nearest GPU family wins.
    prec_match = [r for r in cands if QUANT_TO_BITS.get(r["precision"], 16) == q_bits]
    if strict_precision:
        if not prec_match:
            return None
        cands = prec_match
    elif gpu_family is not None and prec_match:
        cands = prec_match
    elif target_fp4 is False and prec_match:
        cands = prec_match

    hw_table = PROVIDER_HARDWARE.get("hardware", {})

    def rank_key(r: dict):
        g = r["gpu_family"]
        # An opt-in chip's row answers for that chip only, never as the source for another one.
        known_gpu = 1 if g in hw_table and not hw_table[g].get("opt_in") else 0
        has_it = 1 if r["basis"] in {"both", "it_modeled"} else 0
        row_bits = QUANT_TO_BITS.get(r["precision"], 16)
        exact_p = 1 if row_bits == q_bits else 0
        if target_hw_mid is not None and known_gpu:
            src_mid = _hw_mult(g, is_moe)[1]
            # Prefer nearest hardware efficiency class so e.g. GB200 transfers from B200, H800 from H200
            prox = -abs(math.log(max(src_mid, 1e-6) / max(target_hw_mid, 1e-6)))
            fp4_ok = 1 if (target_fp4 is None or target_fp4 or row_bits >= 8) else 0
            return (known_gpu, fp4_ok, round(prox, 4), exact_p, has_it, r.get("n_points", 0))
        return (known_gpu, exact_p, has_it, r.get("n_points", 0))

    return max(cands, key=rank_key)


def _pred_duration_s(active_b: float, out_tokens: int, uncached_in_tokens: int,
                     cached_in_tokens: int, quant_bits: int, l_star: float) -> float:
    """Conservative EcoLogits + FLOP-based prefill request duration bound (seconds)."""
    dec_s = max(0, out_tokens) * (6.78e-4 * active_b + 3.12e-4 * BATCH + 1.94e-2)
    u = max(0, uncached_in_tokens)
    c = max(0, cached_in_tokens)
    ctx_pre_mult = (1.0 + (2.0 * c + u) / l_star) if (u > 0 and l_star > 0) else 1.0
    # Conservative single-GPU H100 prefill time at 35% MFU (prevents clipping real long-prefill calls)
    prec_scale = 1.0 if quant_bits >= 16 else 0.5
    pre_s = u * ctx_pre_mult * (2.0 * active_b * 1e9 * prec_scale) / (PREFILL_MFU_BAND[2] * 989e12)
    return dec_s + pre_s


# ----------------------------------------------------------------------------
@dataclass
class Energy:
    gpus: int
    active_b: float
    gen_time_s: float
    gpu_wh: float
    server_wh: float
    embodied_g: float
    quant_bits: int = QUANT_BITS
    prefill_wh: float = 0.0
    decode_wh: float = 0.0
    batch: int = BATCH
    idle_overhead: float = 1.0
    cache_read_wh: float = 0.0
    context_prefill_mult: float = 1.0
    context_decode_mult: float = 1.0


def dense_decode_j(total_b: float, quant_bits: int = QUANT_BITS, batch: float = DENSE_DEFAULT_BATCH) -> float:
    """H100 GPU-only dense decode energy (J/out-tok): weight-read (a_w*P*bpp/B) + per-token (c*P)."""
    bpp = QUANT_TO_BYTES.get(quant_bits, quant_bits / 8.0)
    return (DENSE_A_W_J_PER_GB * total_b * bpp) / max(float(batch), 1.0) + DENSE_C_J_PER_B_TOK_H100 * total_b


def moe_weight_gb(total_b: float, active_b: float, num_experts: int, active_experts: int,
                  b_exp: float, b_dense: float, batch: float = DENSE_DEFAULT_BATCH,
                  mode: str = "skewed") -> float:
    """Effective weight GB read per MoE decode step using coupon-collector expert coverage.

    mode='skewed' uses a repo-fitted power law B_eff = 1.44 * B^0.62 fitted to the Qwen3-30B-A3B ShareGPT coverage table in arXiv:2510.08055;
    mode='uniform' uses B_eff = B (upper routing-coverage bound).
    """
    denom = max(num_experts - active_experts, 1)
    p_exp = max(0.0, (total_b - active_b) * num_experts / denom)
    p_dense = max(0.0, total_b - p_exp)
    b_eff = (1.44 * (max(float(batch), 1.0) ** 0.62)) if mode == "skewed" else max(float(batch), 1.0)
    cov = 1.0 - (1.0 - min(active_experts / max(num_experts, 1), 1.0)) ** b_eff
    return p_dense * b_dense + cov * p_exp * b_exp


def moe_decode_j_raw(total_b: float, active_b: float, routing: tuple[int, int, float, float],
                     quant_bits: int | None = None, batch: float = DENSE_DEFAULT_BATCH,
                     mode: str = "skewed") -> float:
    """Raw two-term MoE GPU decode energy (J/out-tok, before kappa_moe): weight read + per-token."""
    e_cnt, k_cnt, b_exp_def, b_den_def = routing
    if quant_bits is not None:
        b_exp = QUANT_TO_BYTES.get(quant_bits, quant_bits / 8.0)
        b_den = 2.0 if quant_bits <= 4 else b_exp
    else:
        b_exp, b_den = b_exp_def, b_den_def
    gb_step = moe_weight_gb(total_b, active_b, e_cnt, k_cnt, b_exp, b_den, batch=batch, mode=mode)
    return (DENSE_A_W_J_PER_GB * gb_step) / max(float(batch), 1.0) + DENSE_C_J_PER_B_TOK_H100 * active_b


def _embodied_profile_detailed(
    total_b: float,
    quant_bits: int,
    weights: dict[str, float] | None = None,
    *,
    provider: str | None = None,
    is_non_gpu: bool = False,
) -> dict:
    """Detailed embodied carbon profile honoring NVIDIA PCF, Google TPU LCA (server_embodied_kg=0),
    provider accounting lifetimes (5-6 yr), and explicit non-GPU proxy bands."""
    if is_non_gpu and provider in PROVIDER_HARDWARE.get("non_gpu_profiles", {}):
        prof = PROVIDER_HARDWARE["non_gpu_profiles"][provider]
        band = prof.get("embodied_kg_per_slot_band")
        if band and len(band) == 3:
            mem_req = MEM_OVERHEAD * total_b * quant_bits / 8.0
            slots = 2 ** math.ceil(math.log2(max(1, math.ceil(mem_req / GPU_MEM_GB))))
            # The uplift is a share of GPU emissions, and these bands cover whole systems, so none is added.
            return {
                "gpus": float(slots),
                "emb_kg_low": slots * float(band[0]),
                "emb_kg_mid": slots * float(band[1]),
                "emb_kg_high": slots * float(band[2]),
                "infra_kg_mid": 0.0,
                "lifetime_years": LIFETIME_YEARS_BAND[1],
                "embodied_basis": prof.get("embodied_status", "unreported_proxy"),
            }
    hw_table = PROVIDER_HARDWARE.get("hardware", {})
    w_map = weights or {"h100": 1.0}
    mem_req = MEM_OVERHEAD * total_b * quant_bits / 8.0
    avg_gpus = 0.0
    emb_kg = 0.0
    infra_base_kg = 0.0
    bases: set[str] = set()
    hw_life_yrs: list[float] = []
    for g, wt in w_map.items():
        spec = hw_table.get(g) or {}
        mem_gb = float(spec.get("mem_gb", GPU_MEM_GB))
        gpu_kg = float(spec.get("gpu_embodied_kg", GPU_EMBODIED_KG))
        # Honor server_embodied_kg == 0 explicitly (Google TPU LCA already includes host + DC).
        srv_kg = float(spec["server_embodied_kg"]) if "server_embodied_kg" in spec else float(SERVER_EMBODIED_KG)
        gpus_g = 2 ** math.ceil(math.log2(max(1, math.ceil(mem_req / mem_gb))))
        avg_gpus += wt * gpus_g
        emb_kg += wt * ((gpus_g / 8.0) * srv_kg + gpus_g * gpu_kg)
        if not spec.get("embodied_includes_host_and_dc"):
            infra_base_kg += wt * gpus_g * gpu_kg
        bases.add(str(spec.get("embodied_basis", "primary_pcf")))
        if spec.get("lifetime_years"):
            hw_life_yrs.append(float(spec["lifetime_years"]))
    if hw_life_yrs:
        life_yr = statistics.median(hw_life_yrs)
    elif provider in PROVIDER_LIFETIME_YEARS:
        life_yr = PROVIDER_LIFETIME_YEARS[provider]
    else:
        life_yr = LIFETIME_YEARS_BAND[1]
    u_lo, u_mid, u_hi = INFRA_EMBODIED_UPLIFT_BAND
    return {
        "gpus": avg_gpus,
        "emb_kg_low": emb_kg + infra_base_kg * (u_lo - 1.0),
        "emb_kg_mid": emb_kg + infra_base_kg * (u_mid - 1.0),
        "emb_kg_high": emb_kg + infra_base_kg * (u_hi - 1.0),
        "infra_kg_mid": infra_base_kg * (u_mid - 1.0),
        "lifetime_years": life_yr,
        "embodied_basis": next(iter(bases)) if len(bases) == 1 else "mixed_" + "+".join(sorted(bases)),
    }


@functools.lru_cache(maxsize=512)
def _check_gpu_count(gpus: int, model: str, total_b: float, active_b: float, serving_regime: str,
                     batch: int | None) -> None:
    """Reject GPU counts the measurements cannot speak to. Needs no provider, so chat() can call it before paying."""
    if isinstance(gpus, bool) or gpus not in GPU_COUNTS:
        raise ValueError(f"gpus must be one of {GPU_COUNTS}, the GPUs one copy of the model is split across, got {gpus!r}")
    if serving_regime == "large_ep" or (batch or 1) > GPU_COUNT_MAX_BATCH:
        raise ValueError(f"gpus was only tested up to {GPU_COUNT_MAX_BATCH} requests at once")
    canon = _canonical_ix_model(model)
    if canon and any(r["basis"] != "gpu_tdp_provisioned" for r in INFERENCEX_POWER[canon]["rows"]):
        raise ValueError(f"gpus is not available for {model}: its InferenceX readings do not record how many GPUs were used")
    if active_b < 0.99 * total_b and model not in MOE_ROUTING:
        raise ValueError(f"gpus is not available for {model}: its expert layout is not in the estimator")


def gpu_count_band(is_moe: bool, gpus: int, smallest: float) -> tuple[float, float, float]:
    """Energy multiplier (low, mid, high) for splitting over `gpus` rather than the fewest that hold the model."""
    if smallest not in GPU_COUNTS:
        raise ValueError("gpus needs one GPU type and a model that fits in one eight-GPU server; pass hardware=")
    if gpus < smallest:
        raise ValueError(f"the model needs at least {smallest:.0f} of these GPUs at this precision, got gpus={gpus}")
    doublings = math.log2(gpus / smallest)
    lo, mid, hi = GPU_DOUBLING_MOE if is_moe else GPU_DOUBLING_DENSE
    return lo ** doublings, mid ** doublings, hi ** doublings


def implied_gpu_power(total_b: float, active_b: float, quant_bits: int, batch: int,
                      l_star: float, l_kv: float, kv_bytes_per_tok: float | None,
                      routing: tuple | None) -> tuple[float, float]:
    """(watts implied by modelled energy and step time, GPU power limit) for 500 in / 500 out on H100s.

    Above the limit, the modelled energy and speed cannot both be right. Neither is a measurement.
    """
    step_s = 6.78e-4 * active_b + 3.12e-4 * batch + 1.94e-2
    e = energy(total_b, active_b, 500, 500 * step_s, quant_bits=quant_bits, uncached_in_tokens=500, batch=batch,
               l_star=l_star, l_kv=l_kv, routing=routing, kv_bytes_per_tok=kv_bytes_per_tok)
    if routing is not None:
        # EcoLogits' dense latency ignores routed-expert reads, so hold the step to what HBM3 can deliver.
        experts, chosen, _, _ = routing
        b_exp = QUANT_TO_BYTES.get(quant_bits, quant_bits / 8.0)
        b_den = 2.0 if quant_bits <= 4 else b_exp
        gb_step = moe_weight_gb(total_b, active_b, experts, chosen, b_exp, b_den, batch=batch, mode="skewed")
        step_s = max(step_s, gb_step * KAPPA_MOE_GPU / (e.gpus * 3350.0))
    watts = batch * (e.decode_wh * 3600.0 / 500.0) / step_s
    return watts, e.gpus * float(PROVIDER_HARDWARE["hardware"]["h100"]["tdp_w"])


def hardware_embodied_profile(total_b: float, quant_bits: int,
                              weights: dict[str, float] | None = None) -> tuple[float, float]:
    """Return weighted (gpu_count, embodied_kg) sized for target hardware HBM and PCF/LCA footprints."""
    d = _embodied_profile_detailed(total_b, quant_bits, weights)
    return d["gpus"], d["emb_kg_mid"]


def energy(total_b: float, active_b: float, out_tokens: int, gen_time_s: float,
           quant_bits: int = QUANT_BITS, uncached_in_tokens: int = 0,
           cached_in_tokens: int = 0, batch: int = BATCH,
           prefill_mfu: float = PREFILL_MFU_BAND[1],
           cache_read_fraction: float = CACHE_READ_FRACTION_BAND[1],
           l_star: float = DEFAULT_L_STAR, l_kv: float = DEFAULT_L_KV,
           idle_overhead: float = 1.0, use_ecologits_decode: bool = False,
           routing: tuple[int, int, float, float] | None = None,
           routing_mode: str = "skewed",
           gpu_mem_gb: float = GPU_MEM_GB,
           gpu_embodied_kg: float = GPU_EMBODIED_KG,
           server_embodied_kg: float = SERVER_EMBODIED_KG,
           lifetime_s: float = LIFETIME_S,
           kv_bytes_per_tok: float | None = None,
           kv_local_bytes_per_tok: float = 0.0,
           kv_window: float = 0.0,
           infra_uplift: float = INFRA_EMBODIED_UPLIFT_BAND[1]) -> Energy:
    """H100 baseline energy: two-term dense/MoE decode + additive KV law + FLOP prefill + host."""
    u = max(0, uncached_in_tokens)
    c = max(0, cached_in_tokens)
    o = max(0, out_tokens)
    is_dense = active_b >= 0.99 * total_b

    # Context geometry: quadratic prefill crossover L_star + additive batch-independent decode KV bytes
    ctx_pre_mult = (1.0 + (2.0 * c + u) / l_star) if (u > 0 and l_star > 0) else 1.0
    kv_b = float(kv_bytes_per_tok) if kv_bytes_per_tok is not None else model_kv_bytes_per_tok("", total_b, active_b)
    # Attended KV bytes (global layers grow with context; sliding-window layers cap at their window)
    kv_att = kv_attended_bytes(kv_b, c + u, o, kv_local_bytes_per_tok, kv_window)
    kv_att_ref = kv_attended_bytes(kv_b, MLENERGY_REF_CONTEXT, 0.0, kv_local_bytes_per_tok, kv_window)

    # GPU count from total weights (drives host fallback & embodied carbon)
    mem = MEM_OVERHEAD * total_b * quant_bits / 8
    gpus = 2 ** math.ceil(math.log2(max(1, math.ceil(mem / gpu_mem_gb))))

    # Decode energy: additive, batch-independent KV term (arXiv:2610.28576 / arXiv:2611.03330)
    # Centered at MLENERGY_REF_CONTEXT=500 for ML.ENERGY-calibrated dense & MoE tiers so short-chat
    # fits are preserved while long-context & reasoning traces scale physically with model K_KV * L_bar.
    use_mlenergy_dense = is_dense and total_b >= DENSE_MIN_PARAMS_B and not use_ecologits_decode
    use_routing_moe = (not is_dense) and (routing is not None) and (not use_ecologits_decode)
    if use_mlenergy_dense:
        base_dec_j = dense_decode_j(total_b, quant_bits, batch)
        kv_delta_j = KV_BETA_J_PER_GB * (kv_att - kv_att_ref) / 1e9
        dec_j = max(0.85 * base_dec_j, base_dec_j + kv_delta_j)
        ctx_dec_mult = (dec_j / base_dec_j) if base_dec_j > 0 else 1.0
        e_decode_total = o * dec_j / 3600.0
    elif use_routing_moe and routing is not None:
        base_dec_j = KAPPA_MOE_GPU * moe_decode_j_raw(
            total_b, active_b, routing, quant_bits=quant_bits, batch=batch, mode=routing_mode
        )
        kv_delta_j = KV_BETA_J_PER_GB * (kv_att - kv_att_ref) / 1e9
        dec_j = max(0.85 * base_dec_j, base_dec_j + kv_delta_j)
        ctx_dec_mult = (dec_j / base_dec_j) if base_dec_j > 0 else 1.0
        e_decode_total = o * dec_j / 3600.0
    else:
        f_e = ALPHA * math.exp(BETA * batch) * active_b + GAMMA          # Wh/decode-token/GPU
        base_dec_j = gpus * f_e * 3600.0
        kv_add_j = KV_BETA_J_PER_GB * max(0.0, kv_att) / 1e9
        dec_j = base_dec_j + kv_add_j
        ctx_dec_mult = (dec_j / base_dec_j) if base_dec_j > 0 else 1.0
        e_decode_total = o * dec_j / 3600.0

    # Compute-bound FLOP prefill + cache read (invariant to GPU count)
    prec_scale = 1.0 if quant_bits >= 16 else 0.5
    mfu_scale = PREFILL_MFU_BAND[1] / max(prefill_mfu, 1e-6)
    e_lin = PREFILL_WH_PER_B_ACTIVE_BF16 * active_b * prec_scale * mfu_scale
    if use_mlenergy_dense:
        # ML.ENERGY v3 chunked-prefill steady state already folds ~0.75 prompt tok/out-tok into dense_decode_j;
        # charge only excess linear prefill above that baseline plus full quadratic attention and cache reads.
        u_folded = min(float(u), MLENERGY_FOLDED_IN_PER_OUT * float(o))
        quad_tokens = (((c + u) ** 2 - c ** 2) / l_star) if (l_star > 0 and u > 0) else 0.0
        e_pre_compute = e_lin * (max(0.0, float(u) - u_folded) + quad_tokens)
    else:
        e_pre_compute = e_lin * u * ctx_pre_mult
    e_cache_read = e_lin * cache_read_fraction * c
    e_prefill_total = e_pre_compute + e_cache_read

    e_gpu_total = e_decode_total + e_prefill_total
    if use_mlenergy_dense or use_routing_moe:
        # Measured GPU energy: base-plus-slope server model as a ratio at H100 batched load
        # (independent of API queue latency)
        e_server = e_gpu_total * IT_TO_GPU_RATIO * idle_overhead
    else:
        # Parametric path: host base for the request's share of the server's time, plus the slope on GPU energy
        e_rest = (gen_time_s / 3600) * SERVER_NON_GPU_W * (gpus / 8) / batch
        e_server = (e_rest + SERVER_GPU_SLOPE * e_gpu_total) * idle_overhead
    embodied_kg = (gpus / 8) * server_embodied_kg + gpus * gpu_embodied_kg * infra_uplift
    emb_g = gen_time_s / (batch * lifetime_s) * embodied_kg * 1000 * idle_overhead
    return Energy(
        gpus, active_b, gen_time_s, e_gpu_total, e_server, emb_g, quant_bits,
        prefill_wh=e_prefill_total, decode_wh=e_decode_total, batch=batch,
        idle_overhead=idle_overhead, cache_read_wh=e_cache_read,
        context_prefill_mult=ctx_pre_mult, context_decode_mult=ctx_dec_mult,
    )


def _transfer_empirical_row(row: dict, ref_tot_b: float, ref_act_b: float,
                            req_tot_b: float, req_act_b: float,
                            l_star: float, l_kv: float,
                            t_out: int, t_in_uncached: int, t_cached: int, gen_s: float,
                            scale_mid: float,
                            routing: tuple[int, int, float, float] | None = None,
                            batch: int = BATCH,
                            kv_bytes_per_tok: float | None = None,
                            kv_local: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float, float, float, str, float | None]:
    """Transfer an empirical InferenceX single-GPU row to an arbitrary (U, C, O, batch) request.

    Returns (act_lo, act_mid, act_hi, prefill_act_mid, basis_label, median_tps) in Wh (no idle/PUE).
    """
    u_ref, o_ref = (1000, 1000) if row["scenario"] == "1k/1k" else (8000, 1000)
    row_q_bits = QUANT_TO_BITS.get(row["precision"], 8)
    ref_gen_s = _pred_duration_s(ref_act_b, o_ref, u_ref, 0, row_q_bits, l_star)

    e_ref = energy(ref_tot_b, ref_act_b, o_ref, ref_gen_s, quant_bits=row_q_bits,
                   uncached_in_tokens=u_ref, cached_in_tokens=0, batch=BATCH,
                   l_star=l_star, l_kv=l_kv, idle_overhead=1.0, routing=routing,
                   kv_bytes_per_tok=kv_bytes_per_tok,
                   kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
    e_act = energy(req_tot_b, req_act_b, t_out, gen_s, quant_bits=row_q_bits,
                   uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached, batch=batch,
                   l_star=l_star, l_kv=l_kv, idle_overhead=1.0, routing=routing,
                   kv_bytes_per_tok=kv_bytes_per_tok,
                   kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
    transfer = (e_act.server_wh / e_ref.server_wh) if e_ref.server_wh > 0 else (max(t_out, 1) / o_ref)

    j_lo, j_mid, j_hi, basis_label, op_tps = _row_it_j(row)
    act_lo = (j_lo * o_ref / 3600.0) * transfer * scale_mid
    act_mid = (j_mid * o_ref / 3600.0) * transfer * scale_mid
    act_hi = (j_hi * o_ref / 3600.0) * transfer * scale_mid
    # Prefill share on the same whole-node basis as act_mid: host overhead is allocated pro rata to
    # GPU prefill/decode energy, so a prefill-only request has share 1.0 (no decode to discount).
    prefill_share = (e_act.prefill_wh / e_act.gpu_wh) if e_act.gpu_wh > 0 else 0.0
    return act_lo, act_mid, act_hi, act_mid * prefill_share, basis_label, op_tps


# The profile is an explicit assertion about a loaded, single eight-GPU node.
# Request timing and provider fleet priors cannot establish that operating point.
SERVER_PROFILES = json.loads((DATA / "server_profiles.json").read_text(encoding="utf-8"))
ENERGY_METHODS = {
    "server_ac": "Measured server power and throughput",
    "server_rate": "Measured throughput with modelled server power",
    "server_forecast": "Experimental benchmark throughput",
    "tier1_empirical_exact": "Matched InferenceX benchmark",
    "tier2_empirical_scaled": "Hardware-scaled InferenceX benchmark",
    "tier3_arch_interpolated": "Similar architecture benchmark",
    "tier3_moe_routing_physics": "Modelled expert routing",
    "tier3_moe_routing_large_ep": "Modelled fleet expert routing",
    "tier4_parametric_hw": "Hardware and model estimate",
    "tier5_parametric_h100_fallback": "Hardware proxy estimate",
}
# Explicit sensitivity scenarios, not statistical prediction intervals. Meter
# readings are taken as supplied, with no assumption about instrument accuracy.
SERVER_SPREAD = {"server_forecast": 2.0, "server_rate": 1.25, "server_ac": 1.0}


def _profile(key: str) -> dict:
    if key not in SERVER_PROFILES:
        raise ValueError(f"Unknown eight-GPU server profile {key!r}")
    return SERVER_PROFILES[key]


def _server_energy(key: str, aggregate_tps: float | None, ac_w: float | None,
                   provider: str | None) -> dict:
    x = _profile(key)
    for value in (aggregate_tps, ac_w):
        if value is not None and (not _finite(value) or value <= 0):
            raise ValueError("Server readings must be finite and positive")
    if ac_w is not None and aggregate_tps is None:
        raise ValueError("AC watts require aggregate output tokens/s from the same window")
    source = "server_ac" if ac_w is not None else "server_rate" if aggregate_tps is not None else "server_forecast"
    watts = x["watts"] if ac_w is None else ac_w
    rate = x["output_tps"] if aggregate_tps is None else aggregate_tps
    seconds = x["output"] / rate
    wh = watts * seconds / 3600
    spread = SERVER_SPREAD[source]
    if not (0 < wh < math.inf and math.isfinite(wh * spread) and 0 < seconds < math.inf):
        raise ValueError("Server readings outside numerical range")
    # Amortise all eight boards and the host over the same share of node time.
    gpu = "h100" if x["gpu"] == "h100_nvl" else x["gpu"]
    emb = _embodied_profile_detailed(x["total"], x["bits"], {gpu: 1.0}, provider=provider)
    scale = 8 / emb["gpus"]
    life = emb["lifetime_years"] * 365 * 86400
    rate_spread = spread if aggregate_tps is None else 1.0
    kg = scale * emb["emb_kg_mid"]
    return {
        "it_wh_low": wh / spread, "it_wh_mid": wh, "it_wh_high": wh * spread,
        "energy_source": source, "energy_method": ENERGY_METHODS[source],
        "energy_basis": "whole_server_ac", "energy_tier": 0,
        "server": {"profile": key, "aggregate_tps": rate, "ac_w": watts, "cap_w": x["cap_w"],
                   "mode": x["mode"], "it_sensitivity_factor": spread, "embodied_gpu": gpu},
        "embodied_g_low": seconds / rate_spread * scale * emb["emb_kg_low"] * 1000 / max(life, LIFETIME_S_LOW),
        "embodied_g_mid": seconds * kg * 1000 / life,
        "embodied_g_high": seconds * rate_spread * scale * emb["emb_kg_high"] * 1000 / min(life, LIFETIME_S_HIGH),
        "hw_gpus": 8, "embodied_kg": round(kg, 1),
        "embodied_infra_kg": round(scale * emb["infra_kg_mid"], 1),
        "embodied_basis": emb["embodied_basis"], "embodied_lifetime_years": emb["lifetime_years"],
        "hardware_class": x["gpu"], "hardware_source": "user", "hardware_multiplier": None,
        "serving_regime": "single_node", "batch": x["batch"], "speculative_mode": "none",
        "speculative_mult": 1.0, "context_prefill_mult": 1.0, "context_decode_mult": 1.0,
        "prefill_it_wh": None, "cache_read_share_of_prefill": None, "kv_bytes_per_tok": None,
        "inferencex_row": None, "inferencex_run_id": None, "inferencex_scenario": None,
        "operating_tps": None, "streamed_speed_sensitivity_j": None,
        "token_energy_time_j": None, "token_energy_law_j": None,
    }


def estimate_it_energy(model: str, provider: str | None, total_b: float, active_b: float,
                       t_out: int, t_in_uncached: int, t_cached: int, gen_s: float,
                       q_bits: int, quant_source: str, widen_quant: bool,
                       *, user_sized: bool = False, hardware: str | None = None,
                       apply_idle: bool = True, streamed_tps: float | None = None,
                       is_unlisted_model: bool = False, size_scenario: bool = False,
                       serving_regime: str = "single_node",
                       batch: int | None = None,
                       speculative: str | None = None,
                       server_profile: str | None = None, aggregate_tps: float | None = None,
                       ac_w: float | None = None,
                       tool_wait_share: float | None = None, gpus: int | None = None) -> dict:
    """Explicit loaded server profile, otherwise the 5-tier empirical-to-parametric IT energy estimator (Wh, excl. PUE) with log-RSS uncertainty.

    serving_regime:
      - 'single_node' (default): InferenceX / vLLM single-node serving (B=64, band 16-256).
      - 'interactive': low-latency / lightly loaded serving (B=8, band 2-32).
      - 'single_stream': dedicated single-user inference (B=1, band 1-4).
      - 'agentic_single_stream': dedicated sequential agent server (B=1, band 1-2) with
        explicit unamortized host CPU/DRAM + tool-wait idle uplift (arXiv:2609.29707).
      - 'large_ep': disaggregated large Expert-Parallel fleet (B=4096, band 1024-16384),
        calibrated to match DeepSeek Day-6 EP144 fleet disclosure order of magnitude.

    batch: optional explicit integer concurrency override (overrides serving_regime's default B).
    speculative: strictly opt-in speculative decoding mode ('none', 'mtp', 'eagle', 'draft_model'; arXiv:2610.40287, arXiv:2602.09113).
    tool_wait_share: optional share of wall-clock time an agent spends in tools (agentic_single_stream only).
    gpus: optional number of GPUs one copy of the model is split across with tensor parallelism. Scales energy from
        the fewest GPUs that hold the model (reports/GPU count validation.md). Hardware emissions scale with the
        count at the same request time, so they run high if the extra GPUs also made the reply faster.
    """
    require_text(model, provider)
    provider = provider_key(provider)
    if serving_regime not in SERVING_REGIME_BATCH:
        raise ValueError(
            f"Unknown serving_regime {serving_regime!r}; expected one of {sorted(SERVING_REGIME_BATCH)}"
        )
    if batch is not None and batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch!r}")
    if tool_wait_share is not None and serving_regime != "agentic_single_stream":
        raise ValueError("tool_wait_share requires serving_regime='agentic_single_stream'")
    if gpus is not None:
        if server_profile is not None:
            raise ValueError("Request conflicts with the selected eight-GPU server profile")
        _check_gpu_count(gpus, model, total_b, active_b, serving_regime, batch)
    spec_mode = (speculative or "none").lower().strip()
    if spec_mode not in SPECULATIVE_MODES:
        raise ValueError(f"Unknown speculative mode {speculative!r}; expected one of {sorted(SPECULATIVE_MODES)}")
    if server_profile is not None:
        x = _profile(server_profile)
        if ((model, total_b, active_b, t_in_uncached, t_out, q_bits) !=
                (x["model"], x["total"], x["active"], x["prompt"], x["output"], x["bits"])
                or hardware != x["gpu"] or t_cached or serving_regime != "single_node"
                or spec_mode != "none" or batch not in (None, x["batch"]) or widen_quant
                or quant_source != "user" or provider in NON_GPU_PROVIDERS):
            raise ValueError("Request conflicts with the selected eight-GPU server profile")
        return _server_energy(server_profile, aggregate_tps, ac_w, provider)
    if aggregate_tps is not None or ac_w is not None:
        raise ValueError("Server readings require an explicit server_profile")
    l_star, l_kv = model_context_profile(model, total_b, active_b)
    kv_bytes = model_kv_bytes_per_tok(model, total_b, active_b)
    kv_local = model_kv_local(model)
    hw = resolve_hardware(provider, model, total_b, active_b, hardware=hardware, quant_bits=q_bits)
    is_moe = active_b < 0.99 * total_b
    routing = MOE_ROUTING.get(model) if is_moe else None
    hw_lo, hw_mid, hw_hi = hw["mult_band"]
    weights = hw["weights"]

    # Always compute H100 parametric baseline (gives embodied carbon, context multipliers, and Tier 3/4/5).
    use_two_term_dense = (not is_moe) and (total_b >= DENSE_MIN_PARAMS_B)
    use_routing_moe = is_moe and (routing is not None)
    use_eco = (not is_moe) and (total_b < DENSE_MIN_PARAMS_B)
    reg_b_mid, (reg_b_hi_e, reg_b_lo_e) = SERVING_REGIME_BATCH[serving_regime]
    if batch is not None:
        b_mid = int(batch)
        b_hi_energy = max(1, b_mid // 2)
        b_lo_energy = min(max(b_mid * 2, b_mid), 256 if b_mid <= 256 else b_mid * 2)
    elif use_two_term_dense or use_routing_moe:
        b_mid = reg_b_mid
        b_lo_energy, b_hi_energy = reg_b_lo_e, reg_b_hi_e
    else:
        low_reg = serving_regime in {"interactive", "single_stream", "agentic_single_stream"}
        b_mid = reg_b_mid if low_reg else BATCH
        b_lo_energy = reg_b_lo_e if low_reg else BATCH
        b_hi_energy = reg_b_hi_e if low_reg else BATCH_LOW_CONCURRENCY
    e_lo_h100 = energy(total_b, active_b, t_out, gen_s, quant_bits=q_bits,
                       uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached,
                       batch=b_lo_energy, prefill_mfu=PREFILL_MFU_BAND[0],
                       cache_read_fraction=CACHE_READ_FRACTION_BAND[0],
                       l_star=l_star, l_kv=l_kv, idle_overhead=1.0,
                       use_ecologits_decode=use_eco, routing=routing, routing_mode="skewed",
                       kv_bytes_per_tok=kv_bytes,
                       kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
    e_mid_h100 = energy(total_b, active_b, t_out, gen_s, quant_bits=q_bits,
                        uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached,
                        batch=b_mid, prefill_mfu=PREFILL_MFU_BAND[1],
                        cache_read_fraction=CACHE_READ_FRACTION_BAND[1],
                        l_star=l_star, l_kv=l_kv, idle_overhead=1.0,
                        use_ecologits_decode=use_eco, routing=routing, routing_mode="skewed",
                        kv_bytes_per_tok=kv_bytes,
                       kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
    e_hi_b8_h100 = energy(total_b, active_b, t_out, gen_s, quant_bits=q_bits,
                          uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached,
                          batch=b_hi_energy, prefill_mfu=PREFILL_MFU_BAND[2],
                          cache_read_fraction=CACHE_READ_FRACTION_BAND[2],
                          l_star=l_star, l_kv=l_kv, idle_overhead=1.0,
                          use_ecologits_decode=use_eco, routing=routing, routing_mode="skewed",
                          kv_bytes_per_tok=kv_bytes,
                       kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
    e_hi_uniform_h100 = (
        energy(total_b, active_b, t_out, gen_s, quant_bits=q_bits,
               uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached,
               batch=b_mid, prefill_mfu=PREFILL_MFU_BAND[1],
               cache_read_fraction=CACHE_READ_FRACTION_BAND[1],
               l_star=l_star, l_kv=l_kv, idle_overhead=1.0,
               use_ecologits_decode=False, routing=routing, routing_mode="uniform",
               kv_bytes_per_tok=kv_bytes,
                       kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
        if use_routing_moe else None
    )
    e_mid_16b_h100 = (
        energy(total_b, active_b, t_out, gen_s, quant_bits=QUANT_BITS,
               uncached_in_tokens=t_in_uncached, cached_in_tokens=t_cached,
               batch=b_mid, prefill_mfu=PREFILL_MFU_BAND[1],
               cache_read_fraction=CACHE_READ_FRACTION_BAND[1],
               l_star=l_star, l_kv=l_kv, idle_overhead=1.0,
               use_ecologits_decode=use_eco, routing=routing, routing_mode="skewed",
               kv_bytes_per_tok=kv_bytes,
                       kv_local_bytes_per_tok=kv_local[0], kv_window=kv_local[1])
        if widen_quant else None
    )
    # Hardware-specific embodied carbon: NVIDIA ISO 14067 PCFs, component-extrapolated GPUs,
    # Google TPU cradle-to-grave LCA (server_embodied_kg=0, 6 yr), and explicit non-GPU proxy bands.
    emb_prof = _embodied_profile_detailed(
        total_b, q_bits, weights, provider=provider, is_non_gpu=hw["is_non_gpu"],
    )
    hw_gpus = emb_prof["gpus"]
    hw_emb_kg = emb_prof["emb_kg_mid"]
    hw_life_s = emb_prof["lifetime_years"] * 365.0 * 24.0 * 3600.0
    emb_prof_16 = (
        _embodied_profile_detailed(total_b, QUANT_BITS, weights, provider=provider, is_non_gpu=hw["is_non_gpu"])
        if widen_quant else emb_prof
    )
    idle_lo_f = IDLE_OVERHEAD_LOW if apply_idle else 1.0
    idle_mid_f = IDLE_OVERHEAD_MID if apply_idle else 1.0
    idle_hi_f = IDLE_OVERHEAD_HIGH_B64 if apply_idle else 1.0
    emb_lo = (gen_s / (b_lo_energy * max(LIFETIME_S_LOW, hw_life_s))) * emb_prof["emb_kg_low"] * 1000.0 * idle_lo_f
    emb_mid = (gen_s / (b_mid * hw_life_s)) * hw_emb_kg * 1000.0 * idle_mid_f
    emb_hi_batch = (gen_s / (b_hi_energy * LIFETIME_S_HIGH)) * emb_prof["emb_kg_high"] * 1000.0
    emb_hi_idle = (gen_s / (b_mid * LIFETIME_S_HIGH)) * emb_prof["emb_kg_high"] * 1000.0 * idle_hi_f
    emb_hi_16 = ((gen_s / (b_mid * LIFETIME_S_HIGH)) * emb_prof_16["emb_kg_high"] * 1000.0 * idle_mid_f) if widen_quant else 0.0
    emb_hi = max(emb_hi_batch, emb_hi_idle, emb_hi_16)
    count_band = None
    if gpus is not None:
        if hw["is_non_gpu"] or not all(g.startswith(GPU_CHIP_PREFIXES) for g in weights):
            raise ValueError("gpus applies to GPUs only")
        if len(weights) != 1:
            raise ValueError("gpus needs one GPU type, not a fleet average. Pass hardware=")
        count_band = gpu_count_band(is_moe, gpus, hw_gpus)
        # A necessary condition only. Even without workspace, unshared resident
        # contexts and weights must fit. Count cached prefixes and windowed KV.
        capacity = gpus * float(PROVIDER_HARDWARE["hardware"][next(iter(weights))]["mem_gb"])
        peak_kv = kv_attended_bytes(kv_bytes, t_in_uncached + t_cached + t_out, 0, *kv_local) / 1e9
        required = total_b * q_bits / 8 + b_mid * peak_kv
        if required > capacity:
            raise ValueError(f"Weights and unshared KV cache need {required:.1f} GB at batch {b_mid}, "
                             f"exceeding {capacity:g} GB. Reduce batch or context, or increase gpus.")
        extra_chips = gpus / hw_gpus
        emb_lo, emb_mid, emb_hi, hw_emb_kg = (x * extra_chips for x in (emb_lo, emb_mid, emb_hi, hw_emb_kg))
        emb_prof = {**emb_prof, "infra_kg_mid": emb_prof["infra_kg_mid"] * extra_chips}
        hw_gpus = float(gpus)

    strict_prec = quant_source in {"user", "openrouter", "endpoint_tag"}

    tier = 5 if (hw["is_non_gpu"] or ((not is_moe) and total_b < DENSE_MIN_PARAMS_B)) else 4
    energy_source = "tier5_parametric_h100_fallback" if tier == 5 else "tier4_parametric_hw"
    energy_basis = "parametric_it"
    matched_row: dict | None = None
    operating_tps: float | None = None
    streamed_sens_j: float | None = None
    act_lo = act_mid = act_hi = prefill_act_mid = 0.0
    rss_factors: list[tuple[float, float, float]] = []

    canon = _canonical_ix_model(model)
    hw_table = PROVIDER_HARDWARE.get("hardware", {})
    target_fp4 = all(bool((hw_table.get(g) or {}).get("fp4_native")) for g in weights) if weights else None

    def _empirical(scenario: str) -> dict | None:
        """Tier 1, Tier 2 or arch-interpolated Tier 3 from InferenceX rows for one scenario."""
        if canon and not hw["is_non_gpu"] and serving_regime != "large_ep":
            ref_tot_b, ref_act_b = MODELS.get(canon, (total_b, active_b))
            ix_entry = INFERENCEX_POWER[canon]
            rows = ix_entry.get("rows", [])
            exact_hits: dict[str, dict] = {}
            for g in weights:
                hit = _pick_ix_row(rows, g, scenario, q_bits, strict_prec, is_moe=is_moe)
                if hit:
                    exact_hits[g] = hit
            if len(exact_hits) == len(weights):
                lo = mid = hi = pre = 0.0
                bases = set()
                op = None
                for g, w in weights.items():
                    lo_g, mid_g, hi_g, pre_g, b_g, op_tps = _transfer_empirical_row(
                        exact_hits[g], ref_tot_b, ref_act_b, total_b, active_b, l_star, l_kv,
                        t_out, t_in_uncached, t_cached, gen_s, 1.0, routing=routing, batch=b_mid,
                        kv_bytes_per_tok=kv_bytes, kv_local=kv_local,
                    )
                    lo += w * lo_g
                    mid += w * mid_g
                    hi += w * hi_g
                    pre += w * pre_g
                    bases.add(b_g)
                    if op is None and op_tps is not None:
                        op = op_tps
                top_g = max(weights, key=lambda k: weights[k])
                extra = [IT_TO_GPU_RATIO_BAND] if any("gpu_measured" in b for b in bases) else []
                return {
                    "tier": 1, "source": "tier1_empirical_exact",
                    "basis": next(iter(bases)) if len(bases) == 1 else "mixed_it_and_gpu_measured",
                    "row": {**exact_hits[top_g], "ix_model": ix_entry["ix_model"]},
                    "streamed": (_streamed_speed_sensitivity_j(exact_hits[top_g], streamed_tps)
                                 if len(weights) == 1 and streamed_tps else None),
                    "band": (lo, mid, hi), "pre": pre, "op": op, "extra": extra,
                }
            src_row = _pick_ix_row(
                rows, None, scenario, q_bits, strict_prec,
                target_hw_mid=hw_mid, target_fp4=target_fp4, is_moe=is_moe,
            )
            # If precision was reported and no row matches, use the parametric
            # estimate at that precision. A different bit width is not a measurement.
            if src_row and src_row["gpu_family"] in hw_table and not hw_table[src_row["gpu_family"]].get("opt_in"):
                src_q = QUANT_TO_BITS.get(src_row["precision"], q_bits)
                src_m = _hw_mult(src_row["gpu_family"], is_moe, quant_bits=src_q)
                lo, mid, hi, pre, basis, op = _transfer_empirical_row(
                    src_row, ref_tot_b, ref_act_b, total_b, active_b, l_star, l_kv,
                    t_out, t_in_uncached, t_cached, gen_s, hw_mid / src_m[1], routing=routing, batch=b_mid,
                    kv_bytes_per_tok=kv_bytes, kv_local=kv_local,
                )
                extra = [(hw_lo, hw_mid, hw_hi), src_m]
                if "gpu_measured" in basis:
                    extra.append(IT_TO_GPU_RATIO_BAND)
                return {
                    "tier": 2, "source": "tier2_empirical_scaled", "basis": basis,
                    "row": {**src_row, "ix_model": ix_entry["ix_model"]}, "streamed": None,
                    "band": (lo, mid, hi), "pre": pre, "op": op, "extra": extra,
                }
        # Unmeasured MoE without verified routing config: interpolate from the nearest same-arch anchor.
        if (user_sized or hw["is_non_gpu"] or not is_moe or use_routing_moe
                or serving_regime == "large_ep"):
            return None
        arch = model_arch(model, total_b, active_b)
        arch_anchors = []
        for anc_m, anc_entry in INFERENCEX_POWER.items():
            if anc_m not in MODELS:
                continue
            a_tot, a_act = MODELS[anc_m]
            if model_arch(anc_m, a_tot, a_act) != arch:
                continue
            anc_row = _pick_ix_row(anc_entry.get("rows", []), next(iter(weights)), scenario, q_bits, strict_prec, is_moe=True)
            if not anc_row:
                anc_row = _pick_ix_row(
                    anc_entry.get("rows", []), None, scenario, q_bits, strict_prec,
                    target_hw_mid=hw_mid, target_fp4=target_fp4, is_moe=True,
                )
            if anc_row and anc_row["gpu_family"] in hw_table:
                dist = abs(math.log(max(active_b, 0.5) / max(a_act, 0.5))) + 0.5 * abs(math.log(total_b / a_tot))
                arch_anchors.append((dist, anc_m, anc_entry["ix_model"], a_tot, a_act, anc_row))
        if not arch_anchors:
            return None
        arch_anchors.sort(key=lambda x: x[0])
        _, anc_m, anc_ix, a_tot, a_act, anc_row = arch_anchors[0]
        param_scale = 0.7 * (active_b / a_act) + 0.3 * (total_b / a_tot)
        anc_q = QUANT_TO_BITS.get(anc_row["precision"], q_bits)
        src_m = _hw_mult(anc_row["gpu_family"], True, quant_bits=anc_q)
        lo, mid, hi, pre, basis, op = _transfer_empirical_row(
            anc_row, total_b, active_b, total_b, active_b, l_star, l_kv,
            t_out, t_in_uncached, t_cached, gen_s, param_scale * (hw_mid / src_m[1]), routing=routing, batch=b_mid,
            kv_bytes_per_tok=kv_bytes, kv_local=kv_local,
        )
        extra = [(0.75, 1.00, 1.35), (hw_lo, hw_mid, hw_hi)]  # cross-model interpolation uncertainty
        if "gpu_measured" in basis:
            extra.append(IT_TO_GPU_RATIO_BAND)
        return {
            "tier": 3, "source": "tier3_arch_interpolated", "basis": basis,
            "row": {**anc_row, "ix_model": f"{anc_ix} (arch proxy)"}, "streamed": None,
            "band": (lo, mid, hi), "pre": pre, "op": op, "extra": extra,
        }

    # InferenceX measures two input lengths (1k and 8k). Blend the two transfers log-linearly in
    # input length between them, so the estimate is continuous in prompt length (no curve switch).
    n_in = t_in_uncached + t_cached
    w8 = min(1.0, max(0.0, math.log(max(n_in, 1) / 1000.0) / math.log(8.0)))
    emp_1k = _empirical("1k/1k")
    emp_8k = _empirical("8k/1k")
    emp: dict[str, Any] | None
    if emp_1k and emp_8k and emp_1k["tier"] == emp_8k["tier"]:
        emp = emp_8k if w8 >= 0.5 else emp_1k
        # Both transfers share the same physics shape in input length, so their ratio is a level
        # difference between the two measurements. If the 8k sweep sits below the 1k sweep, a blend
        # would make extra input look like it saves energy: use one level (their mean) for both.
        wb = w8 if emp_8k["band"][1] >= emp_1k["band"][1] else 0.5

        def _blend(a: float, b: float) -> float:
            return (1.0 - wb) * a + wb * b

        band = tuple(_blend(a, b) for a, b in zip(emp_1k["band"], emp_8k["band"]))
        pre_b = _blend(emp_1k["pre"], emp_8k["pre"])
        emp = {**emp, "band": band, "pre": pre_b, "scenario_weight_8k": round(wb, 4)}
    else:
        candidates = [e for e in (emp_1k, emp_8k) if e]
        emp = min(candidates, key=lambda e: e["tier"]) if candidates else None
    if emp:
        tier = emp["tier"]
        energy_source = emp["source"]
        energy_basis = emp["basis"]
        matched_row = emp["row"]
        if "scenario_weight_8k" in emp and matched_row is not None:
            matched_row = {**matched_row, "scenario_weight_8k": emp["scenario_weight_8k"]}
        operating_tps = emp["op"]
        streamed_sens_j = emp["streamed"]
        act_lo, act_mid, act_hi = emp["band"]
        prefill_act_mid = emp["pre"]
        rss_factors.append((act_lo, act_mid, act_hi))
        rss_factors.extend(emp["extra"])

    # --- Tier 3: unmeasured MoE with verified routing config -> routing-aware physics ---
    if tier >= 4 and not user_sized and not hw["is_non_gpu"] and is_moe and use_routing_moe:
        # Verified HF config.json MoE routing architecture: evaluate directly with the
        # jointly calibrated routing-aware physics (avoids inheriting mismatched-interactivity
        # sweep bias from a different InferenceX model; halves unseen ML.ENERGY MoE error).
        tier = 3
        energy_source = (
            "tier3_moe_routing_large_ep" if serving_regime == "large_ep" else "tier3_moe_routing_physics"
        )
        energy_basis = "parametric_it"

    # --- Tier 3 (routing physics) / Tier 4 / Tier 5 parametric evaluation ---
    idle_mid = IDLE_OVERHEAD_MID if apply_idle else 1.0
    use_parametric_eval = tier >= 4 or energy_source in {"tier3_moe_routing_physics", "tier3_moe_routing_large_ep"}
    if use_parametric_eval:
        active_mid = e_mid_h100.server_wh * hw_mid
        it_mid = active_mid * idle_mid
        # Same whole-node IT basis as it_mid (host overhead allocated pro rata to GPU prefill/decode).
        pre_frac = (e_mid_h100.prefill_wh / e_mid_h100.gpu_wh) if e_mid_h100.gpu_wh > 0 else 0.0
        prefill_it_mid = it_mid * pre_frac
        # Parametric operational spread (batch/MFU/quant) + fit/routing residual + hardware + idle via log-RSS
        rss_factors.append((e_lo_h100.server_wh, e_mid_h100.server_wh, e_hi_b8_h100.server_wh))
        if e_mid_16b_h100 and e_mid_h100.server_wh > 0:
            # Unreported precision: the host may serve 16-bit, whatever its load.
            rss_factors.append((1.0, 1.0, max(1.0, e_mid_16b_h100.server_wh / e_mid_h100.server_wh)))
        if use_two_term_dense:
            rss_factors.append(DENSE_FIT_RESIDUAL_BAND)
        if use_routing_moe:
            rss_factors.append(KAPPA_MOE_BAND)
        if use_two_term_dense or use_routing_moe:
            rss_factors.append(IT_TO_GPU_RATIO_BAND)
        if e_hi_uniform_h100 and e_mid_h100.server_wh > 0 and e_hi_uniform_h100.server_wh > e_mid_h100.server_wh:
            rss_factors.append((1.0, 1.0, e_hi_uniform_h100.server_wh / e_mid_h100.server_wh))
        rss_factors.append((hw_lo, hw_mid, hw_hi))
        if apply_idle:
            rss_factors.append((IDLE_OVERHEAD_LOW, IDLE_OVERHEAD_MID, IDLE_OVERHEAD_HIGH_B64))
    else:
        it_mid = act_mid * idle_mid
        prefill_it_mid = prefill_act_mid * idle_mid
        if apply_idle:
            rss_factors.append((IDLE_OVERHEAD_LOW, IDLE_OVERHEAD_MID, IDLE_OVERHEAD_HIGH_B64))
        if widen_quant:
            # Unreported serving precision on native <16-bit model widens high toward 16-bit via RSS
            rss_factors.append((1.0, 1.0, 1.8 if q_bits >= 8 else 2.5))

    # A tier sweep supplies its own size spread outside this conditional estimate.
    if is_unlisted_model and not size_scenario:
        rss_factors.append(UNLISTED_SIZE_BAND)

    # Dedicated agentic single-stream host CPU/DRAM + tool-wait idle uplift (arXiv:2609.29707).
    # When tool_wait_share is supplied explicitly, stack the duty-cycle x idle-floor multiplier
    # ON TOP OF the unamortized B=1 active host share (it_to_gpu_band at B=1 vs B=64), never replacing it.
    if serving_regime == "agentic_single_stream":
        if tool_wait_share is not None:
            ag_band = _agentic_tool_wait_bands(tool_wait_share, hw["hardware_class"], provider)[2]
        else:
            ag_band = AGENTIC_SINGLE_STREAM_HOST_BAND
        it_mid *= ag_band[1]
        prefill_it_mid *= ag_band[1]
        rss_factors.append(ag_band)

    if count_band:
        it_mid *= count_band[1]
        prefill_it_mid *= count_band[1]
        rss_factors.append(count_band)

    # Strictly opt-in speculative decoding multiplier (applies to decode energy only; arXiv:2610.40287)
    spec_band = speculative_decode_band(spec_mode, b_mid, is_moe)
    spec_mult_mid = 1.0
    if spec_mode != "none" and it_mid > 0:
        pre_share = min(1.0, max(0.0, prefill_it_mid / it_mid))
        dec_share = 1.0 - pre_share
        eff_spec = (
            pre_share + dec_share * spec_band[0],
            pre_share + dec_share * spec_band[1],
            pre_share + dec_share * spec_band[2],
        )
        spec_mult_mid = round(spec_band[1], 4)
        it_mid *= eff_spec[1]
        rss_factors.append(eff_spec)

    it_lo, it_hi = _combine_log_rss(it_mid, rss_factors)
    it_lo = min(it_lo, it_mid)
    it_hi = max(it_hi, it_mid)

    power_share = None
    # The speed behind this check assumes the fewest GPUs, so it says nothing about a chosen count.
    if use_parametric_eval and use_routing_moe and routing is not None and serving_regime != "large_ep" and gpus is None:
        watts, limit = implied_gpu_power(total_b, active_b, q_bits, b_mid, l_star, l_kv, kv_bytes, tuple(routing))
        power_share = round(watts / limit, 3)

    te_time_j, te_law_j = token_energy_time_sensitivity(
        streamed_tps, weights, hw_gpus, b_mid, total_b, active_b, q_bits, kv_bytes,
        t_cached + t_in_uncached + 0.5 * t_out,
    )

    return {
        "it_wh_low": it_lo,
        "it_wh_mid": it_mid,
        "it_wh_high": it_hi,
        "prefill_it_wh": prefill_it_mid,
        "cache_read_share_of_prefill": (e_mid_h100.cache_read_wh / e_mid_h100.prefill_wh
                                        if e_mid_h100.prefill_wh > 0 else 0.0),
        "embodied_g_low": emb_lo,
        "embodied_g_mid": emb_mid,
        "embodied_g_high": emb_hi,
        "hw_gpus": round(hw_gpus, 2),
        "gpu_count_mult": round(count_band[1], 4) if count_band else 1.0,
        "embodied_kg": round(hw_emb_kg, 1),
        "embodied_infra_kg": round(emb_prof.get("infra_kg_mid", 0.0), 1),
        "embodied_basis": emb_prof["embodied_basis"],
        "embodied_lifetime_years": emb_prof["lifetime_years"],
        "energy_tier": tier,
        "energy_source": energy_source,
        "energy_method": ("Legacy EcoLogits fallback (GPU-count scaled)"
                          if use_parametric_eval and not (use_two_term_dense or use_routing_moe)
                          else ENERGY_METHODS[energy_source]),
        "energy_basis": energy_basis,
        "hardware_class": hw["hardware_class"],
        "hardware_source": hw["hardware_source"],
        "hardware_multiplier": hw_mid,
        "hardware_mult_band": hw["mult_band"],
        "inferencex_row": matched_row,
        "inferencex_run_id": matched_row.get("run_id") if matched_row else None,
        "inferencex_scenario": matched_row.get("scenario") if matched_row else None,
        "operating_tps": operating_tps,
        "streamed_speed_sensitivity_j": streamed_sens_j,
        "token_energy_time_j": te_time_j,
        "token_energy_law_j": te_law_j,
        "kv_bytes_per_tok": int(round(kv_bytes)),
        "speculative_mode": spec_mode,
        "speculative_mult": spec_mult_mid,
        "context_prefill_mult": round(e_mid_h100.context_prefill_mult, 3),
        "context_decode_mult": round(e_mid_h100.context_decode_mult, 3),
        "serving_regime": serving_regime,
        "batch": b_mid,
        "implied_gpu_power_share": power_share,
    }


TRAINING = json.loads((DATA / "training.json").read_text())


def training_tco2e(entry: dict) -> float:
    """Final-run location-based tCO2e: disclosed, or GPU-hours x kW x PUE x kg/kWh."""
    if entry.get("tco2e") is not None:
        return float(entry["tco2e"])
    return entry["gpu_hours"] * entry["kw"] * entry["pue"] * entry["kg_per_kwh"] / 1000.0


def training_view(model: str, tokens: int) -> dict | None:
    """Amortised training for one request: a separate line, never added to usage_g_* or embodied_g.

    Same for every host of a model (training is divided by global lifetime tokens). None when the
    model's maker publishes no model-level training compute or emissions (all closed models).
    """
    models = TRAINING["models"]
    key = model if model in models else resolve_model_id(model)
    entry = models.get(key)
    if entry is None or tokens <= 0:
        return None
    base = models[entry["same_as"]] if "same_as" in entry else entry
    meta = TRAINING["_meta"]
    t = training_tco2e(base)
    n_lo, n_mid, n_hi = meta["lifetime_tokens"][entry["class"]]
    d_lo, d_mid, d_hi = (1.0, 1.0, 1.0) if base.get("full_development") else meta["dev_mult"]
    emb = 0.0 if base.get("full_development") else base.get("gpu_hours", 0) * meta["embodied_kg_per_gpu_hour"] / 1000.0
    t_lo, t_mid, t_hi = t * d_lo, t * d_mid + emb, t * meta["tdp_to_facility_high"] * d_hi + emb
    g = lambda tt, n: tt * 1e6 / n * tokens  # noqa: E731  (tonnes -> grams)
    return {
        "g_low": g(t_lo, n_hi), "g_mid": g(t_mid, n_mid), "g_high": g(t_hi, n_lo),
        "tco2e_final_run": round(t, 1), "tco2e_band": [round(t_lo, 1), round(t_mid, 1), round(t_hi, 1)],
        "lifetime_tokens": [n_lo, n_mid, n_hi], "class": entry["class"], "trainer": base["trainer"],
        "basis": base["basis"], "scope": entry.get("scope_note") or base.get("scope", ""),
        "src": base.get("src"), "tokens": tokens,
        "boundary": "separate line: outside the SCI Consumer score and never summed into usage_g_* or embodied_g",
    }


def _sig3(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def load_scenarios(usage_g: float, energy_wh: float, idle_overhead: float = IDLE_OVERHEAD_MID) -> list[dict]:
    """Electricity and its CO2e if the server were busy, moderately or lightly loaded.

    The readings already include idle power, so the default's idle allowance is removed first.
    """
    return [{"key": key, "label": label, "measured_on": where,
             "energy_wh_low": energy_wh / idle_overhead * lo, "energy_wh_high": energy_wh / idle_overhead * hi,
             "usage_g_low": usage_g / idle_overhead * lo, "usage_g_high": usage_g / idle_overhead * hi}
            for key, label, lo, hi, where in LOAD_SCENARIOS]


def load_check(lower_g: float, higher_g: float) -> dict | None:
    """Would the lower of two estimates still be lower if its server were quieter than the other one?

    `flip_ratio` is how many times more energy per token the lower one would need, from load alone, to lose its lead.
    """
    if not (lower_g > 0 and higher_g > 0):
        return None
    ratio = higher_g / lower_g
    cases = {key: (lo, hi) for key, _, lo, hi, _ in LOAD_SCENARIOS}
    moderate = cases["moderate"][1] / cases["moderate"][0]
    widest = cases["light"][1] / cases["busy"][0]
    return {"flip_ratio": round(ratio, 2), "moderate_spread": round(moderate, 2), "widest_spread": round(widest),
            "holds_at_moderate_load": ratio > moderate, "holds_quiet_against_busy": ratio > widest}


@dataclass
class Footprint:
    model: str
    provider: str | None
    tokens_in: int
    tokens_out: int
    energy_wh: float                      # central meter Wh (1.11x idle, mid PUE)
    zones: list[dict] = field(default_factory=list)
    usage_g_low: float = 0.0              # cleanest zone, low energy band
    usage_g_high: float = 0.0             # dirtiest zone, high energy band
    usage_g_mid: float = 0.0
    embodied_g: float = 0.0
    # None when the call produced no output tokens (prefill-only or cancelled): no per-output metric.
    g_per_out_token_mid: float | None = 0.0
    g_per_out_token_low: float | None = 0.0
    g_per_out_token_high: float | None = 0.0
    location_confidence: str = "unknown"
    notes: list[str] = field(default_factory=list)
    tokens_in_uncached: int = 0
    tokens_in_cached: int = 0
    tokens_in_cache_write: int = 0
    pue: float = DEFAULT_PUE
    energy_wh_low: float = 0.0            # busy saturated, 1.00x idle, low PUE
    energy_wh_high: float = 0.0           # high concurrency/idle/quant candidate, high PUE
    prefill_wh: float | None = 0.0        # meter-level prefill+cache-read share (incl. mid PUE & idle)
    inferencex_benchmark: dict | None = None
    pue_band: tuple[float, float, float] = DEFAULT_PUE_BAND
    idle_overhead: float = IDLE_OVERHEAD_MID
    provenance: dict = field(default_factory=dict)
    contract_views: dict | None = None    # provider renewable claims (accounting overlay; never changes usage_g_*)
    tokens_reasoning: int = 0
    token_split_g: dict = field(default_factory=dict)   # mid grams by token type (energy-share allocation)
    g_per_mtok: dict = field(default_factory=dict)      # {"input"|"output": (low, mid, high)} gCO2e per million tokens
    grid_factor: dict = field(default_factory=dict)     # emission-factor provenance (basis, sources, years, losses)
    data_quality: dict = field(default_factory=dict)    # 1 (measured for this case) .. 5 (rough default) per input
    training: dict | None = None          # amortised training, separate line (never in usage_g_* / embodied_g)
    power_breakdown: dict | None = None   # L0-L7 physical power hierarchy breakdown (conserving Wh & operational gCO2e)
    embodied_g_low: float = 0.0           # longer service life, lower infrastructure share, busier server
    embodied_g_high: float = 0.0          # shorter service life, higher infrastructure share, quieter server

    def load_scenarios(self) -> list[dict]:
        """Busy, moderate and light cases, or nothing where the caller fixed the load or the chip is not a GPU."""
        p = self.provenance
        if (p.get("server") or p.get("serving_regime") != "single_node" or p.get("batch") != DENSE_DEFAULT_BATCH
                or p.get("speculative_mode") != "none" or not on_gpus(p.get("hardware_class"))):
            return []
        return load_scenarios(self.usage_g_mid, self.energy_wh, self.idle_overhead)

    def summary(self) -> str:
        z = ", ".join(f"{x['zone']}={x['carbonIntensity']:.0f} ({x['source'].split()[0]})" for x in self.zones
                      if x['carbonIntensity'] is not None)
        cache_s = f" ({self.tokens_in_cached} cached)" if self.tokens_in_cached else ""
        pue_s = (f"PUE {self.pue:.2f}" if self.pue_band[0] == self.pue_band[2]
                 else f"PUE {self.pue_band[0]:.2f}–{self.pue_band[2]:.2f} (mid {self.pue:.2f})")
        e_rng = (f" (band {self.energy_wh_low*1000:.2f}–{self.energy_wh_high*1000:.2f} mWh, {pue_s})"
                 if self.energy_wh_high > self.energy_wh_low else f" ({pue_s})")
        ix_line = ""
        if self.inferencex_benchmark:
            ix = self.inferencex_benchmark
            lo_j, mid_j, hi_j, b_lbl, _ = _row_it_j(ix)
            at = f"at {BATCH} requests" if ix.get(f"gpu_j_at_{BATCH}") or ix.get(f"it_j_at_{BATCH}") else "p50"
            sens_j = self.provenance.get("streamed_speed_sensitivity_j")
            sens_s = f", streamed-speed sens {sens_j:.2f}" if sens_j else ""
            ix_line = (f"\n  PowerX empirical ({ix['ix_model']}, {ix['gpu_family']} {ix['precision']}, "
                       f"{ix['scenario']}, {b_lbl}): "
                       f"{lo_j:.2f}–{hi_j:.2f} J/out-tok ({at} {mid_j:.2f}{sens_s}, n={ix['n_points']})")
        est_tag = " [estimated size]" if self.provenance.get("model_size_source") == "user_estimated" else ""
        prov_line = ""
        if self.provenance:
            pr = self.provenance
            pct = round(pr.get("grid_live_share", 0.0) * 100)
            q_bits = pr.get("quant_bits", QUANT_BITS)
            q_tag = f"{q_bits}b→16b high" if pr.get("quant_widened_to_16bit") else f"{q_bits}b"
            hw_s = f"{pr.get('hardware_class', '?')} ({pr.get('hardware_source', '?')})"
            ix_ref = " +PowerX ref" if self.inferencex_benchmark else ""
            prov_line = (f"\n  provenance: grid {pr.get('grid_live_zones', 0)}/{pr.get('grid_total_zones', 0)} "
                         f"live ({pct}%), PUE {pr.get('pue_source')}, quant {pr.get('quant_source')} ({q_tag}), "
                         f"hw {hw_s}, energy T{pr.get('energy_tier', '?')}:{pr.get('energy_source')}{ix_ref}")
        split_line = ""
        if self.token_split_g:
            ts = self.token_split_g
            parts = [("prompt", ts.get("input_uncached", 0.0)), ("cached prompt", ts.get("input_cached", 0.0)),
                     ("output", ts.get("output", 0.0)), ("reasoning", ts.get("reasoning", 0.0))]
            split_line = ("\n  by token type (mid): "
                          + ", ".join(f"{k} {v*1000:.3f} mg" for k, v in parts if v > 0 or k == "output"))
            mt = [f"{k} {v[0]:.2f}–{v[2]:.2f} g (mid {v[1]:.2f})" for k, v in self.g_per_mtok.items() if v]
            if mt:
                split_line += "\n  per million tokens: " + ", ".join(mt)
        gf_line = ""
        if self.grid_factor:
            gf = self.grid_factor
            gf_line = (f"\n  grid factor: {gf['basis']}, location-based, "
                       f"{', '.join(gf['sources'])}; grid transmission losses {gf['td_losses']}")
        dq_line = ""
        if self.data_quality:
            dq_line = ("\n  data quality (1 measured – 5 rough default): "
                       + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in self.data_quality.items()))
        regime = self.provenance.get("serving_regime") or "single_node"
        regime_label = {
            "single_node": "single-node B=16–256 (default B=64)",
            "interactive": "interactive B=8 (4–16)",
            "single_stream": "single-stream B=1",
            "agentic_single_stream": "dedicated single-stream B=1 + host/idle",
            "large_ep": "disaggregated EP fleet B=4096 (1024–16384)",
        }.get(regime, regime)
        load_line = ""
        if cases := self.load_scenarios():
            load_line = "  server load unknown, so electricity could be (at our middle grid and cooling figures):\n" + "".join(
                f"    {c['label']:<26} {_sig3(c['usage_g_low']*1000)}–{_sig3(c['usage_g_high']*1000)} mg CO2e "
                f"(based on {c['measured_on']})\n" for c in cases)
        cov = (f"  [regime: {regime_label}; energy range held the measured value in {RANGE_COVERAGE[0]*100:.0f}–{RANGE_COVERAGE[1]*100:.0f}% "
               f"of in-sample GPU cases by group, {OUTSIDE_RANGE_COVERAGE*100:.0f}% of other GPU readings, 1/21 in separate AC wall tests]")
        if self.provenance.get("server"):
            cov = "  [server sensitivity only, no calibrated coverage or meter error model]"
        elif self.provenance.get("range_coverage") is None:
            cov = f"  {self.provenance.get('energy_method')}. Scenario range without validated coverage."
        elif self.provenance.get("energy_method"):
            cov = f"  {self.provenance['energy_method']}. No matched whole-server run.\n" + cov
        return (f"{self.model}{est_tag} via {self.provider or 'unspecified provider'}: {self.tokens_out} out / {self.tokens_in} in{cache_s} tokens\n"
                f"{load_line}"
                f"  {'default model: ' if load_line else ''}energy {self.energy_wh*1000:.2f} mWh{e_rng}  |  grid gCO2e/kWh: {z}\n"
                f"  usage, location-based {self.usage_g_low*1000:.3f}–{self.usage_g_high*1000:.3f} mg (mid {self.usage_g_mid*1000:.3f})"
                f"  + embodied {self.embodied_g*1000:.3f} mg\n"
                + (f"  ≈ {self.g_per_out_token_low*1e6:.2f}–{self.g_per_out_token_high*1e6:.2f} µgCO2e/out-token"
                   f" (mid {self.g_per_out_token_mid*1e6:.2f})"
                   if (self.g_per_out_token_mid is not None
                       and self.g_per_out_token_low is not None
                       and self.g_per_out_token_high is not None)
                   else "  no output tokens: per-output-token figure not defined")
                + f"  [location: {self.location_confidence}]\n"
                f"{cov}{split_line}{gf_line}{dq_line}{prov_line}{ix_line}"
                + "".join(f"\n  note: {n}" for n in self.notes))


_DQ_PUE = {"published_region": 1, "published": 2, "facility_scoped": 2, "user": 2, "default_band": 4}
_DQ_TIER = {1: 2, 2: 2, 3: 3, 4: 3, 5: 4}
_DQ_EMBODIED = {"primary_pcf": 2, "primary_lca_all_in": 2, "component_extrapolated": 3, "unreported_proxy": 4}


def data_quality(provenance: dict, location_confidence: str) -> dict[str, int]:
    """Judgement scores per input, 1 = measured for this case .. 5 = rough default.

    Loosely after the ecoinvent pedigree matrix and the data-quality indicators ITU-T L.1801 asks to
    report; they describe the inputs, they do not change the range.
    """
    live = provenance.get("grid_live_share", 0.0)
    freshness_q = 1 if live >= 1.0 else (2 if live >= 0.5 else 3)
    lc = location_confidence.lower()
    if lc == "user-specified" or "pinned" in lc:
        loc_q = 1
    elif "unknown" in lc:
        loc_q = 5
    elif "region" in lc:
        loc_q = 2
    else:
        loc_q = 3
    # A live reading for a zone the request may not have used is not a measurement of this case:
    # the grid score is the worse of data freshness and location certainty.
    grid_q = max(freshness_q, loc_q)
    if provenance.get("grid_missing_zones"):
        grid_q = 5
    pue_src = str(provenance.get("pue_source", "default_band"))
    hw_src = str(provenance.get("hardware_source", ""))
    if hw_src in {"user", "provider_model_override"}:
        hw_q = 2
    elif hw_src == "provider_default":
        hw_q = 3
    else:
        hw_q = 4
    emb_basis = str(provenance.get("embodied_basis", ""))
    emb_q = max((_DQ_EMBODIED.get(b, 3) for b in emb_basis.removeprefix("mixed_").split("+")), default=3)
    size_q = {"published": 1, "benchmark_profile": 2, "user_override": 2}.get(provenance.get("model_size_source", ""), 4)
    raw_tier = provenance.get("energy_tier")
    return {
        "energy": {"server_ac": 1, "server_rate": 2, "server_forecast": 3}.get(
            str(provenance.get("energy_source")), _DQ_TIER.get(raw_tier, 4) if isinstance(raw_tier, int) else 4),
        "grid": min(grid_q, 5),
        "location": loc_q,
        "PUE": 3 if pue_src.startswith("class:") else _DQ_PUE.get(pue_src, 4),
        "hardware": hw_q,
        "model_size": size_q,
        "embodied": emb_q,
    }


def _grid_factor_provenance(valid_grid: list[dict]) -> dict:
    """Basis, source and year of the emission factors behind a footprint."""
    bases: set[str] = set()
    srcs: set[str] = set()
    for g in valid_grid:
        b = g.get("basis") or ""
        bases.add("direct" if ("direct" in b and "lifecycle" not in b) else "lifecycle")
        src = str(g.get("source") or "unknown")
        if src.startswith("fallback-"):
            parts = src.split("-")
            name, year = parts[1], (parts[2] if len(parts) > 2 else "?")
            srcs.add(f"{name} {year} annual")
        else:
            status = "forecast" if ("forecast" in src.lower() or g.get("is_forecast")) else "actual"
            srcs.add(f"{src} {status} at {g.get('datetime') or '?'}")
    return {
        "basis": next(iter(bases)) if len(bases) == 1 else "mixed lifecycle/direct",
        "sources": sorted(srcs),
        "accounting": "location-based",
        "td_losses": "excluded",
    }


def verified_direct_zones(provider: str, scope: str) -> list[str]:
    """For a confirmed direct execution policy on an eligible model, including retries.

    Pass the result as footprint(zones=...). Never infer a policy from a route label,
    a requested region, or an unconfirmed attempt.
    """
    entry = PROVIDER_ZONES.get(provider_key(provider) or "", {})
    if not scope or entry.get("direct_scope") != scope:
        raise ValueError("Unsupported direct execution scope")
    return _expand(["@" + scope])


def _meter_bands(it: tuple[float, float, float], pue: tuple[float, float, float],
                 intensity: tuple[float, float, float], alternative: str | None
                 ) -> tuple[float, float, float, float, float, float]:
    """Combine each facility scenario separately, then retain the outer limits.

    Taking just the union of PUE inputs loses the lower tail when the midpoint
    changes because the log-RSS interval is centred on that midpoint.
    """
    wh = it[1] * pue[1]
    wh_lo, wh_hi = _combine_log_rss(wh, [it, pue])
    mid = intensity[1] * wh / 1000
    lo, hi = _combine_log_rss(mid, [(wh_lo, wh, wh_hi), intensity])
    if alternative:
        other = provider_pue_band(alternative)[0]
        a, _, b, c, _, d = _meter_bands(it, other, intensity, None)
        wh_lo, wh_hi = min(wh_lo, a), max(wh_hi, b)
        lo, hi = min(lo, c), max(hi, d)
    return wh_lo, wh, wh_hi, lo, mid, hi


def candidate_zones(provider: str | None, endpoint_tag: str | None = None,
                    data_region: str | None = None, at_iso: str | None = None,
                    *, endpoint_region: str | None = None
                    ) -> tuple[list[str], str | None]:
    """The one location resolver every entry point uses: (zones, provider-table confidence).

    A recognised endpoint region, then the tag, data region and provider's listed sites, each filtered to the
    sites serving at at_iso. With no match the zones are DEFAULT_CANDIDATES and the confidence is None.
    footprint(), the router and the advisor all call this, so one call resolves to one place.
    """
    hit = provider_zones(provider, endpoint_tag, data_region, at_iso)
    # Accept only exact cloud region codes already documented for this provider.
    # A broad routing boundary cannot establish a specific execution region.
    if endpoint_region:
        tags = PROVIDER_ZONES.get(provider_key(provider) or "", {}).get("tags", {})
        for code, sites in tags.items():
            if len(sites) != 1 or not sites[0].endswith(":" + code):
                continue
            if endpoint_region not in (code, sites[0]):
                continue
            observed = provider_zones(provider, "observed/" + code, None, at_iso)
            if observed and observed[0] == sites:
                constraints = [tags[s] for s in (endpoint_tag or "").lower().split("/")[1:]
                               if s in tags and s != "global"]
                boundary = {"us": "us", "europe": "eu", "eu": "eu"}.get(data_region or "")
                # A provider default (e.g. Ireland) is not the full European boundary.
                area = "us" if code.startswith("us-") else "eu" if code.startswith(("eu-", "europe-")) or code == "swedencentral" else None
                if (boundary and area and area != boundary) or any(sites[0] not in allowed for allowed in constraints):
                    raise ValueError("Conflicting endpoint_region and routing metadata")
                return list(sites), f"reported endpoint_region {code}"
    if hit:
        return list(hit[0]), hit[1]
    return list(DEFAULT_CANDIDATES), None


def footprint(gen: dict, total_b: float | None = None, active_b: float | None = None,
              *args, offline: bool | None = None, **kwargs) -> Footprint:
    """Build a footprint from an OpenRouter /generation record.

    offline=True uses only data/annual_intensity.json and the cached cloud-region map (no network);
    offline=False forces online lookups even when GPT_OFFLINE is set; None follows GPT_OFFLINE.
    size_scenario=True conditions on one size when combining an explicit low/mid/high sweep.
    Every other argument is passed to _footprint() unchanged.
    """
    if offline is None:
        return _footprint(gen, total_b, active_b, *args, **kwargs)
    with grid.offline_mode(offline):
        return _footprint(gen, total_b, active_b, *args, **kwargs)


_RESP_DATE_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|latest)$")
_RESP_ANTHROPIC_VER = re.compile(r"(?<=-)(\d{1,2})-(\d{1,2})(?=-|$)")
_OPENAI_BARE_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-", "codex")


def _as_dict(obj) -> dict | None:
    """Convert a dict or SDK response object (Pydantic/dataclass/SimpleNamespace) into a plain dict."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    for method in ("model_dump", "to_dict"):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, dict):
                    return out
            except TypeError:
                pass
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return None


def _resp_iso(ts) -> str | None:
    if ts in (None, ""):
        return None
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        t = float(ts)
        if t > 1e11:
            t /= 1000.0
        return _dt.datetime.fromtimestamp(t, tz=_dt.timezone.utc).isoformat()
    s = str(ts).strip()
    if not s:
        return None
    dt = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc).isoformat()


def _resp_int(val) -> int:
    if val is None or isinstance(val, bool):
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def _resp_model_slug(raw: str, default_maker: str | None = None) -> str:
    s = re.sub(r"\[[^\]]*\]$", "", (raw or "").strip().lower())
    if s.startswith("models/"):
        s = s[len("models/"):]
    if not s:
        return ""
    if "/" in s:
        return resolve_model_id(s)
    s = _RESP_DATE_SUFFIX.sub("", s)
    maker = default_maker
    if not maker:
        if s.startswith("claude"):
            maker = "anthropic"
        elif s.startswith(_OPENAI_BARE_PREFIXES):
            maker = "openai"
        elif s.startswith("gemini"):
            maker = "google"
    if maker == "anthropic":
        s = _RESP_ANTHROPIC_VER.sub(r"\1.\2", s)
    return resolve_model_id(f"{maker}/{s}" if maker else s)


def normalize_response(response, *, provider: str | None = None, model: str | None = None,
                       created_at: str | int | float | None = None) -> tuple[dict, dict]:
    """Normalise an OpenAI, Anthropic, Google GenAI or OpenRouter response into (gen, usage) for footprint().

    Accepts either plain JSON dicts or Python SDK response objects (duck-typed; no SDK dependencies).
    Anthropic input_tokens exclude cache reads and writes, so they are added back into native_tokens_prompt;
    Gemini thoughts_token_count is added into native_tokens_completion and recorded as reasoning tokens.
    """
    d = _as_dict(response)
    if not isinstance(d, dict):
        raise ValueError("response must be a dict or SDK response object")

    require_text(str(model or d.get("model") or ""), provider or d.get("provider_name")
                 or d.get("provider"), d.get("workload"))
    # OpenRouter /generation record passed straight through.
    if any(k in d for k in ("native_tokens_prompt", "tokens_prompt", "native_tokens_completion", "tokens_completion")):
        gen = dict(d)
        if model:
            gen["model"] = _resp_model_slug(model)
        elif gen.get("model"):
            gen["model"] = _resp_model_slug(str(gen["model"]))
        if provider is not None:
            gen["provider_name"] = provider
        ts = _resp_iso(created_at if created_at is not None else gen.get("created_at"))
        if ts:
            gen["created_at"] = ts
        if not gen.get("model"):
            raise ValueError("response is missing a model name; pass model=...")
        return gen, {}

    raw_model = model or d.get("model") or d.get("model_version") or d.get("modelVersion") or ""
    ts = _resp_iso(created_at if created_at is not None else (d.get("created_at") or d.get("created")))

    # Google GenAI / Gemini (google-genai SDK or REST JSON).
    gm = _as_dict(d.get("usage_metadata") if d.get("usage_metadata") is not None else d.get("usageMetadata"))
    if isinstance(gm, dict) and any(
        k in gm for k in ("prompt_token_count", "promptTokenCount", "candidates_token_count", "candidatesTokenCount")
    ):
        prompt = (_resp_int(gm.get("prompt_token_count") or gm.get("promptTokenCount"))
                  + _resp_int(gm.get("tool_use_prompt_token_count") or gm.get("toolUsePromptTokenCount")))
        cached = min(_resp_int(gm.get("cached_content_token_count") or gm.get("cachedContentTokenCount")), prompt)
        thoughts = _resp_int(gm.get("thoughts_token_count") or gm.get("thoughtsTokenCount"))
        out = _resp_int(gm.get("candidates_token_count") or gm.get("candidatesTokenCount")) + thoughts
        slug = _resp_model_slug(str(raw_model), "google")
        if not slug:
            raise ValueError("Gemini response is missing model_version/model; pass model=...")
        gen = {
            "model": slug,
            "provider_name": provider if provider is not None else "Google",
            "native_tokens_prompt": prompt,
            "native_tokens_cached": cached,
            "native_tokens_completion": out,
            "native_tokens_reasoning": min(thoughts, out),
        }
        if ts:
            gen["created_at"] = ts
        return gen, {}

    u = _as_dict(d.get("usage"))
    if not isinstance(u, dict):
        raise ValueError("response has no usage or usage_metadata block")

    low_model = str(raw_model).strip().lower()
    is_anthropic = (
        d.get("type") == "message"
        or "cache_read_input_tokens" in u
        or "cache_creation_input_tokens" in u
        or (low_model.startswith(("claude", "anthropic/")) and "input_tokens" in u)
    )
    if is_anthropic:
        cache_read = _resp_int(u.get("cache_read_input_tokens"))
        cache_write = _resp_int(u.get("cache_creation_input_tokens"))
        prompt = _resp_int(u.get("input_tokens")) + cache_read + cache_write
        out = _resp_int(u.get("output_tokens"))
        out_det = _as_dict(u.get("output_tokens_details")) or {}
        reasoning = min(_resp_int(out_det.get("thinking_tokens") or out_det.get("reasoning_tokens")), out)
        slug = _resp_model_slug(str(raw_model), "anthropic")
        if not slug:
            raise ValueError("Anthropic response is missing model; pass model=...")
        gen = {
            "model": slug,
            "provider_name": provider if provider is not None else "Anthropic",
            "native_tokens_prompt": prompt,
            "native_tokens_cached": min(cache_read, prompt),
            "native_tokens_completion": out,
            "native_tokens_reasoning": reasoning,
        }
        if ts:
            gen["created_at"] = ts
        return gen, {"prompt_tokens_details": {"cache_write_tokens": cache_write}}

    # OpenAI Responses API (input_tokens / output_tokens) or Chat Completions (prompt_tokens / completion_tokens).
    if "input_tokens" in u or "output_tokens" in u:
        prompt = _resp_int(u.get("input_tokens"))
        out = _resp_int(u.get("output_tokens"))
        in_det = _as_dict(u.get("input_tokens_details")) or {}
        out_det = _as_dict(u.get("output_tokens_details")) or {}
        cached = min(_resp_int(in_det.get("cached_tokens")), prompt)
        cache_write = _resp_int(in_det.get("cache_write_tokens"))
        reasoning = min(_resp_int(out_det.get("reasoning_tokens")), out)
    elif "prompt_tokens" in u or "completion_tokens" in u:
        prompt = _resp_int(u.get("prompt_tokens"))
        out = _resp_int(u.get("completion_tokens"))
        in_det = _as_dict(u.get("prompt_tokens_details")) or {}
        out_det = _as_dict(u.get("completion_tokens_details")) or {}
        cached = min(_resp_int(in_det.get("cached_tokens")), prompt)
        cache_write = _resp_int(in_det.get("cache_write_tokens"))
        reasoning = min(_resp_int(out_det.get("reasoning_tokens")), out)
    else:
        raise ValueError("unrecognised usage schema; expected OpenAI, Anthropic, Gemini or OpenRouter token fields")

    slug = _resp_model_slug(str(raw_model))
    if not slug:
        raise ValueError("response is missing model; pass model=...")
    inferred_provider = provider
    if inferred_provider is None:
        inferred_provider = d.get("provider_name") or d.get("provider")
        if inferred_provider is None and slug.startswith("openai/"):
            inferred_provider = "OpenAI"
    gen = {
        "model": slug,
        "provider_name": inferred_provider,
        "native_tokens_prompt": prompt,
        "native_tokens_cached": cached,
        "native_tokens_completion": out,
        "native_tokens_reasoning": reasoning,
    }
    if ts:
        gen["created_at"] = ts
    for region_key in ("endpoint_region", "data_region"):
        if d.get(region_key):
            gen[region_key] = d[region_key]
    usage_extra = {"prompt_tokens_details": {"cache_write_tokens": cache_write}} if cache_write else {}
    return gen, usage_extra


def footprint_from_response(response, total_b: float | None = None, active_b: float | None = None,
                            *args, provider: str | None = None, model: str | None = None,
                            created_at: str | int | float | None = None,
                            offline: bool | None = None, **kwargs) -> Footprint:
    """Estimate the carbon footprint directly from an OpenAI, Anthropic, Google GenAI or OpenRouter response.

    Open-weight models in MODELS work without extra arguments. Closed models (Claude, GPT, Gemini) have no
    published parameter counts, so pass total_b= and active_b=, or call report.estimate_response() for the
    stated tier-band range used by the usage report.
    """
    gen, extra_usage = normalize_response(response, provider=provider, model=model, created_at=created_at)
    if extra_usage and "usage" not in kwargs:
        kwargs["usage"] = extra_usage
    return footprint(gen, total_b, active_b, *args, offline=offline, **kwargs)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_physical(*, total_b, active_b, pue, batch) -> None:
    """Reject inputs no real deployment can have, before they reach the physical model."""
    if not _finite(total_b) or total_b <= 0:
        raise ValueError(f"total_b must be a positive number of billions of parameters, got {total_b!r}")
    if not _finite(active_b) or active_b <= 0:
        raise ValueError(f"active_b must be a positive number of billions of parameters, got {active_b!r}")
    if active_b > total_b:
        raise ValueError(f"active_b ({active_b}) cannot exceed total_b ({total_b})")
    if pue is not None and (not _finite(pue) or pue < 1.0):
        raise ValueError(f"PUE must be a finite number of at least 1.0 (facility energy / IT energy), got {pue!r}")
    if batch is not None and (not _finite(batch) or batch < 1):
        raise ValueError(f"batch must be at least 1, got {batch!r}")


def _check_time(at) -> None:
    """A request time must be an ISO 8601 timestamp: a garbled one would silently pick the wrong grid hour."""
    if at is None:
        return
    try:
        _dt.datetime.fromisoformat(str(at).replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"created_at must be an ISO 8601 timestamp, got {at!r}") from None


def server_footprint(profile: str, *, aggregate_tps: float | None = None, ac_w: float | None = None,
                     zones: list[str] | None = None, pue: float | None = None,
                     provider: str | None = None, offline: bool = True) -> Footprint:
    """One representative request on a loaded eight-GPU server.

    Supply only whole-node readings covering the same workload and time window.
    Provider describes the facility scenario. Never pass single-stream decode speed.
    """
    x = _profile(profile)
    gen = {"model": x["model"], "provider_name": provider, "tokens_prompt": x["prompt"],
           "tokens_completion": x["output"]}
    return footprint(gen, server_profile=profile, aggregate_tps=aggregate_tps, ac_w=ac_w,
                     zones=zones, pue=pue, offline=offline)


def _footprint(gen: dict, total_b: float | None = None, active_b: float | None = None,
              zones: list[str] | None = None, pue: float | None = None,
              endpoint_tag: str | None = None, quantization: str | None = None,
              usage: dict | None = None, hardware: str | None = None,
              serving_regime: str = "single_node",
              batch: int | None = None,
              speculative: str | None = None, server_profile: str | None = None,
              aggregate_tps: float | None = None, ac_w: float | None = None,
              *, size_scenario: bool = False, tool_wait_share: float | None = None,
              gpus: int | None = None) -> Footprint:
    """Build a footprint from an OpenRouter /generation record."""
    raw_model = gen["model"]
    model = resolve_model_id(raw_model)
    provider = provider_key(gen.get("provider_name"))
    require_text(model, provider, gen.get("workload"))
    notes = []
    if raw_model != model:
        notes.append(f"normalized OpenRouter model slug {raw_model!r} -> {model!r}")
    if model in MODEL_CAVEATS:
        notes.append(MODEL_CAVEATS[model])
    is_unlisted_model = model not in MODELS
    user_sized = (total_b is not None) or (active_b is not None)
    model_size_source = "user_estimated" if is_unlisted_model else ("user_override" if user_sized else "published")
    if server_profile is not None:
        x = _profile(server_profile)
        precision = f"fp{x['bits']}"
        for q in (quantization, gen.get("quantization"), _quant_from_tag(endpoint_tag)):
            if q and str(q).lower() not in ("unknown", precision):
                raise ValueError("Precision conflicts with the selected server profile")
        quantization = precision
        hardware = x["gpu"] if hardware is None else hardware
        total_b = x["total"] if total_b is None else total_b
        active_b = x["active"] if active_b is None else active_b
        model_size_source = "benchmark_profile"
    if total_b is None:
        if is_unlisted_model:
            raise ValueError(f"No parameter count for {raw_model!r}; pass total_b= and active_b=.")
        total_b, default_active = MODELS[model]
        if active_b is None:
            active_b = default_active
    if active_b is None:
        active_b = total_b
    usage = usage or {}
    _check_physical(total_b=total_b, active_b=active_b, pue=pue, batch=batch)
    _check_time(gen.get("created_at"))

    def _first(*vals):
        for v in vals:
            if v is not None:
                return int(v)
        return 0

    # Generation metadata first; the chat response's usage block when the metadata lacks counts.
    t_in = _first(gen.get("native_tokens_prompt"), gen.get("tokens_prompt"), usage.get("prompt_tokens"))
    t_out = _first(gen.get("native_tokens_completion"), gen.get("tokens_completion"), usage.get("completion_tokens"))
    p_det = usage.get("prompt_tokens_details") or {}
    c_det = usage.get("completion_tokens_details") or {}
    t_cached = gen.get("native_tokens_cached")
    if t_cached is None:
        t_cached = p_det.get("cached_tokens") or 0
    if t_cached > t_in:
        notes.append(f"cached tokens ({t_cached}) exceed prompt tokens ({t_in}); capped at the prompt length")
        t_cached = t_in
    t_cache_write = p_det.get("cache_write_tokens") or 0
    for name, n in (("prompt tokens", t_in), ("completion tokens", t_out), ("cached tokens", t_cached),
                    ("cache-write tokens", t_cache_write)):
        if not _finite(n) or n < 0:
            raise ValueError(f"{name} must be a non-negative number, got {n!r}")
    t_in_uncached = max(0, t_in - t_cached)

    # Quantization: explicit > generation record > endpoint tag > what we assume for the model.
    if quantization is not None:
        quantization = str(quantization).strip().lower()
        if quantization in ("", "unknown"):
            quantization = None
        elif quantization not in QUANT_TO_BITS:
            raise ValueError(f"Unknown quantization {quantization!r}; use one of {', '.join(QUANT_TO_BITS)}")
    gen_q = str(gen.get("quantization") or "").strip().lower()
    if gen_q and gen_q not in QUANT_TO_BITS:
        if gen_q != "unknown":
            notes.append(f"reported precision {gen_q!r} is not one we know; treated as unreported")
        gen_q = ""
    tag_q = _quant_from_tag(endpoint_tag)
    widen_quant = False
    q_str: str | None
    if quantization:
        q_str, quant_source = quantization, "user"
    elif gen_q:
        q_str, quant_source = gen_q, "openrouter"
    elif tag_q:
        q_str, quant_source = tag_q, "endpoint_tag"
    else:
        q_str, quant_source, _, widen_quant = assumed_precision(model)
    q_bits = QUANT_TO_BITS.get((q_str or "").lower(), QUANT_BITS)
    if widen_quant and q_str:
        why = "native" if quant_source == "model_native" else "typical host"
        notes.append(f"serving precision unreported; low/mid sized for {why} {q_str.upper()} ({q_bits}-bit), high allows 16-bit sizing")
    elif q_bits != QUANT_BITS and q_str and server_profile is None:
        notes.append(f"GPU count sized for reported {q_str.upper()} ({q_bits}-bit) weights ({quant_source})")

    # Empirical OpenRouter probes:
    # - streamed=False: `latency == generation_time == total server ms` (never sum).
    # - streamed=True:  `latency` is TTFT and `generation_time` is decode duration (sum them).
    l_star, _ = model_context_profile(model, total_b, active_b)
    lat_ms = max(0, gen.get("latency") or 0)
    gen_ms = max(0, gen.get("generation_time") or 0)
    is_streamed = gen.get("streamed") is True
    if is_streamed and lat_ms and gen_ms:
        # Bound TTFT separately: unused decode budget must not absorb a long queue.
        first_token_s = _pred_duration_s(active_b, 1, t_in_uncached, t_cached, q_bits, l_star)
        if server_profile is None and lat_ms / 1000 > first_token_s:
            notes.append(f"Time to first token capped at EcoLogits bound ({first_token_s:.3f} s) for occupancy. "
                         "This assumes prefill plus one token and can clip slow service.")
        gen_s = min(lat_ms / 1000, first_token_s) + gen_ms / 1000
    else:
        gen_s = max(gen_ms, lat_ms) / 1000 if (gen_ms or lat_ms) else 0
    pred_s = _pred_duration_s(active_b, t_out, t_in_uncached, t_cached, q_bits, l_star)
    # Observed decode speed is only meaningful on streamed calls (where generation_time excludes TTFT/queueing)
    # and is reported purely as sensitivity in provenance rather than shifting the core estimate.
    streamed_tps: float | None = None
    if server_profile is not None:
        gen_s = 0.0  # Never use individual response timing for a loaded node.
    elif not gen_s:
        gen_s = pred_s
        notes.append("no generation_time from OpenRouter; used EcoLogits fallback fit")
    elif pred_s > 0 and gen_s > pred_s:
        notes.append(f"measured duration ({gen_s:.2f} s) capped at EcoLogits bound ({pred_s:.2f} s) to exclude queue stall")
        gen_s = pred_s
    elif is_streamed and gen_ms > 0 and t_out >= 16:
        streamed_tps = t_out / (gen_ms / 1000.0)
    if server_profile is None and (gen_ms or lat_ms):
        notes.append("Response time is a proxy for hardware occupancy. Queuing and network delay can inflate embodied emissions.")
    raw_reason = gen.get("native_tokens_reasoning")
    if raw_reason is None:
        raw_reason = c_det.get("reasoning_tokens")
    t_reason = max(0, min(int(raw_reason or 0), t_out))
    if raw_reason:
        notes.append(f"{raw_reason} reasoning tokens reported (included in completion tokens)")

    if zones:
        conf = "user-specified"
    elif (hit := candidate_zones(provider, endpoint_tag, gen.get("data_region"), gen.get("created_at"),
                                 endpoint_region=gen.get("endpoint_region")))[1]:
        zones, hit_conf = hit
        conf = f"provider table: {hit_conf}"
        served, s_note, s_asof = provider_serves(provider, endpoint_tag, model)
        if served is False:
            notes.append(f"{endpoint_tag} does not offer {model} pay-per-token (catalogue as of {s_asof}"
                         f"{'; ' + s_note if s_note else ''}); figure shows what it would emit if it did")
        elif served and s_note:
            notes.append(f"{endpoint_tag}: {s_note}")
    else:
        zones, conf = DEFAULT_CANDIDATES, "unknown – range over default candidates"

    if pue is not None:
        pue_band, pue_source = (float(pue), float(pue), float(pue)), "user"
    else:
        pue_band, pue_source = provider_pue_band(provider, zones=zones)
    used_pue = pue_band[1]

    def estimate_prefix(fresh: int, reused: int) -> dict:
        return estimate_it_energy(
            model, provider, total_b, active_b, t_out, fresh, reused, gen_s,
            q_bits, quant_source, widen_quant, user_sized=user_sized, hardware=hardware,
            streamed_tps=streamed_tps, is_unlisted_model=is_unlisted_model, size_scenario=size_scenario,
            serving_regime=serving_regime, batch=batch, speculative=speculative,
            server_profile=server_profile, aggregate_tps=aggregate_tps, ac_w=ac_w,
            tool_wait_share=tool_wait_share, gpus=gpus,
        )

    est = estimate_prefix(t_in_uncached, t_cached)

    at = gen.get("created_at")
    raw_grid_vals = [grid_intensity(z, at) for z in zones]
    # Deduplicate resolved grid zones (e.g. azure:eastus and azure:eastus2 both resolve to US-MIDA-PJM)
    grid_vals: list[dict] = []
    seen_z: dict[str, int] = {}
    for g in raw_grid_vals:
        zk = g["zone"]
        if zk in seen_z:
            idx = seen_z[zk]
            if grid_vals[idx]["carbonIntensity"] is None and g["carbonIntensity"] is not None:
                grid_vals[idx] = g
        else:
            seen_z[zk] = len(grid_vals)
            grid_vals.append(g)
    valid_grid = [g for g in grid_vals if g["carbonIntensity"] is not None]
    missing = [g["zone"] for g in grid_vals if g["carbonIntensity"] is None]
    entry = PROVIDER_ZONES.get(provider or "", {})
    if conf != "user-specified" and entry.get("unresolved_region"):
        missing.append(entry["unresolved_region"])
    if missing:
        notes.append(f"no data for {', '.join(missing)} (add an EIA/ENTSO-E key or cache data_centers.json); "
                     "range widened to the span of the annual dataset, since the request may have run there")
    if not valid_grid:
        raise RuntimeError("No grid intensity available for any candidate zone.")

    # Zone-scoped behind-the-meter gas blend
    btm_spec = provider_btm_spec(provider)
    btm_zones_set = set((btm_spec or {}).get("zones") or [])
    blended_lows: list[float] = []
    blended_mids: list[float] = []
    blended_highs: list[float] = []
    btm_applied_zones: list[str] = []
    for g in valid_grid:
        z_lo, z_mid, z_hi = blend_zone_intensity(g, btm_spec, at_iso=at)
        blended_lows.append(z_lo)
        blended_mids.append(z_mid)
        blended_highs.append(z_hi)
        if g["zone"] in btm_zones_set and _dated_btm_f_range(btm_spec or {}, g["zone"], at)[1] > 0:
            btm_applied_zones.append(g["zone"])

    live_n = sum(1 for g in valid_grid if not g["source"].startswith("fallback"))
    if live_n < len(valid_grid):
        notes.append("some zones use annual-average fallback (data/annual_intensity.json), not live data")
    bases = {("direct" if ("direct" in (g.get("basis") or "") and "lifecycle" not in (g.get("basis") or ""))
              else "lifecycle")
             for g in valid_grid if g.get("basis")}
    if len(bases) > 1:
        notes.append("candidate zones mix lifecycle and direct/operational emission factors")
    grid_accounting = sorted({g["accounting"] for g in valid_grid if g.get("accounting")})
    if {"production", "consumption"}.issubset(grid_accounting):
        notes.append("Candidate zones mix production and consumption grid accounting.")
    lags = [g["lag_minutes"] for g in valid_grid if g.get("lag_minutes") is not None]
    if lags and max(lags) > 90:
        notes.append(f"freshest grid data is up to {max(lags)} min older than the request")

    i_lo = min(blended_lows)
    zw = zone_weights([g["zone"] for g in grid_vals], provider)
    i_mid, used_zone_weights = weighted_zone_mean([g["zone"] for g in valid_grid], blended_mids, zw)
    i_hi = max(blended_highs)
    if used_zone_weights:
        notes.append("grid midpoint weighted by operating-capacity prior (range spans full min-max candidate envelope)")
    if missing or (conf != "user-specified" and entry.get("annual_span")):
        # A zone with no figure could be anywhere in the observed range; it must not narrow the band.
        span = [a["intensity"] for a in ANNUAL_INTENSITY.values()] or [i_lo, i_hi]
        i_lo, i_hi = min(i_lo, min(span)), max(i_hi, max(span))
    if conf != "user-specified" and entry.get("annual_span"):
        notes.append("Unconfirmed placement. The range includes all annual factors, not a physical bound.")
    alternative = entry.get("pue_alternative") if pue is None else None
    if alternative:
        notes.append("Workspace infrastructure uncertain. Interval includes AWS and unknown facility scenarios.")
    e_req_low, e_req, e_req_high, lo, mid, hi = _meter_bands(
        (est["it_wh_low"], est["it_wh_mid"], est["it_wh_high"]), pue_band, (i_lo, i_mid, i_hi), alternative)
    denom = t_out if t_out > 0 else None

    if is_unlisted_model and server_profile is None:
        if size_scenario:
            notes.append("Closed model with assumed size from a low/mid/high scenario sweep.")
        else:
            notes.append("closed/unlisted model: parameter counts are user-estimated (widened -35%/+55% size band via log-RSS)")
    if btm_applied_zones and btm_spec is not None:
        f_lo, f_hi = btm_spec["f_btm"]
        notes.append(
            f"{provider} has reported behind-the-meter gas generation ({btm_spec.get('fuel', 'gas')}); "
            f"blended {int(f_lo*100)}–{int(f_hi*100)}% BTM intensity on {', '.join(sorted(set(btm_applied_zones)))}"
        )
    elif provider_btm(provider):
        notes.append(f"{provider} has reported behind-the-meter gas generation on some sites (none of the selected candidate zones affected)")
    if provider in NON_GPU_PROVIDERS:
        prof = PROVIDER_HARDWARE.get("non_gpu_profiles", {}).get(provider, {})
        chip_lbl = prof.get("label", NON_GPU_PROVIDERS[provider])
        mb = est["hardware_mult_band"]
        idle_floor = NON_GPU_IDLE_FLOORS.get(provider)
        floor_src = "measured idle" if provider in MEASURED_IDLE_PROVIDERS else "assumed idle"
        floor_ref = " (arXiv:2604.10852)" if provider in MEASURED_IDLE_PROVIDERS else ""
        floor_s = (f"; {floor_src} power floor ~{int(round(idle_floor * 100))}% TDP{floor_ref} "
                   f"raises off-peak sensitivity beyond the 10% GPU/TPU fleet idle assumption"
                   if idle_floor is not None else "")
        notes.append(
            f"{provider} runs {chip_lbl}; no audited MLPerf Power / InferenceX batched curve exists "
            f"(evidenced {mb[0]:.2f}-{mb[2]:.2f}x H100 proxy, mid {mb[1]:.2f}x{floor_s}; see reports/Non-GPU accelerators.md)"
        )
    power_share = est.get("implied_gpu_power_share")
    if power_share and power_share > 1:
        notes.append(f"Reference check (500 in, 500 out on H100): modelled energy and speed imply {power_share:.0%} of the GPUs' power limit "
                     f"at batch {est['batch']}, which a server cannot sustain. The energy is probably too high.")
    if active_b > 200 and est["energy_tier"] >= 4:
        notes.append("active params >200B: outside EcoLogits fit range")
    # Recurrent state restoration is unknown. GPT-OSS also has the hybrid_moe
    # label, but alternates sliding and global attention without DeltaNet.
    cache_reuse = None
    if t_cached and model == "qwen/qwen3.5-397b-a17b":
        cold = estimate_prefix(t_in, 0)
        cold_wh = cold["it_wh_mid"] * used_pue
        cold_g = cold_wh * i_mid / 1000
        cache_reuse = {
            "reported_cached_tokens": t_cached,
            "restored_prefix_tokens": None,
            "assumed_skipped_tokens": t_cached,
            "full_recompute": {
                "skipped_tokens": 0,
                "energy_wh": cold_wh,
                "usage_g_mid": cold_g,
                "above_energy_range": cold_wh > e_req_high,
            },
        }
        notes.append(
            f"Recurrent state reuse unknown. The estimate assumes {t_cached} reported cached tokens "
            f"skip prefill. Recomputing the full prompt would give {_sig3(cold_wh)} Wh and "
            f"{_sig3(cold_g * 1000)} mg CO2e from electricity at the same load and grid mix."
        )
    elif t_cached:
        notes.append(f"{t_cached}/{t_in} input tokens served from cache (KV read + cross-attention only; excluded from linear prefill)")
    if est["context_prefill_mult"] > 1.25 or est["context_decode_mult"] > 1.25:
        notes.append(
            f"long-context scaling applied: prefill {est['context_prefill_mult']:.2f}x (quadratic attention), "
            f"decode {est['context_decode_mult']:.2f}x (KV-cache footprint)"
        )
    if serving_regime == "large_ep":
        notes.append("serving regime: disaggregated large-EP fleet (B=4096, band 1024-16384; matches DeepSeek EP144 disclosure scale)")
    elif serving_regime == "agentic_single_stream":
        if tool_wait_share is not None:
            host_b1, duty, ag_b = _agentic_tool_wait_bands(tool_wait_share, est["hardware_class"], provider)
            notes.append(
                f"serving regime: dedicated single-stream agent (B=1, tool_wait_share={tool_wait_share:.0%}) "
                f"with B=1 host uplift ({host_b1[1]:.2f}x) x waiting power ({duty[1]:.2f}x) = "
                f"{ag_b[1]:.2f}x mid ({ag_b[0]:.2f}-{ag_b[2]:.2f}x; waiting power is the whole server, one request at a time: arXiv:2605.23918, 2604.10852)"
            )
        else:
            notes.append(
                "serving regime: dedicated single-stream agent (B=1, band 1-2) with unamortized host CPU/DRAM + tool-wait idle uplift "
                "({1:.2f}x mid, {0:.2f}-{2:.2f}x over batched IT/GPU; arXiv:2609.29707v2; reported tool-wait shares run from 12% to 67% of the time: arXiv:2608.00101, 2603.18897, 2612.31724)".format(*AGENTIC_SINGLE_STREAM_HOST_BAND)
            )
    elif (active_b < 0.99 * total_b) and total_b >= 200.0:
        notes.append("single-node/benchmark MoE concurrency (B=16-256, middle 64); large disaggregated EP fleets (e.g. DeepSeek EP144) can be ~3-7x lower (use serving_regime='large_ep')")
    if gpus is not None:
        notes.append(f"split across {gpus} GPUs: {est['gpu_count_mult']:.2f}x the energy of the fewest that hold the model "
                     "(reports/GPU count validation.md)")
    row = est["inferencex_row"]
    if row and widen_quant and QUANT_TO_BITS.get(row["precision"], 16) < q_bits:
        notes.append(f"the closest benchmark ran at {QUANT_TO_BITS[row['precision']]}-bit; if this model is served at "
                     f"{q_bits}-bit it could use up to about twice the energy. Pass the precision if you know it")
    if est["speculative_mode"] != "none":
        notes.append(
            f"opt-in speculative decoding ({est['speculative_mode']}): {est['speculative_mult']:.2f}x decode multiplier at B={est['batch']} (arXiv:2610.40287)"
        )
    infra_s = ("racks/network/building +25–40% of the GPUs" if est["embodied_infra_kg"] > 0
               else "proxy for a whole system, no infrastructure uplift" if est["hardware_class"] == "non_gpu"
               else "facility already inside the hardware LCA, no infrastructure uplift")
    if server_profile is not None:
        run = est["server"]
        notes.append(f"{est['energy_method']} for {server_profile}, eight GPUs, {run['ac_w']:.1f} W / "
                     f"{run['aggregate_tps']:.1f} aggregate output tokens/s. Includes prompt and host energy. "
                     f"No additional idle uplift. PUE {pue_source} and embodied emissions modelled separately.")
        if est["hardware_class"] == "h100_nvl":
            notes.append("Embodied emissions use the H100 proxy for H100 NVL.")
    else:
        notes.append(
            f"Tier-{est['energy_tier']} ({est['energy_source']}, hw {est['hardware_class']}) operational + amortized embodied (GPUs, host, "
            f"{infra_s}; {est['embodied_lifetime_years']:g}-year life; excludes water, and training, which is a separate line); fleet idle factor 1.00–1.25x "
            f"(midpoint 1.11x, spread combined in log space), PUE {pue_source}"
        )

    cviews = None if conf == "user-specified" else contract_views(
        provider, list(zip(zones, raw_grid_vals)), (e_req_low, e_req, e_req_high), btm_spec, at)

    p_entry = PROVIDER_ZONES.get(provider_key(provider) or "") or {}
    rack_prof = _rack_profile_for_hardware(est["hardware_class"])
    used_idle = 1.0 if server_profile else IDLE_OVERHEAD_MID
    pb = power_breakdown(
        est["it_wh_mid"],
        used_pue,
        hardware_class=est["hardware_class"],
        idle_overhead=used_idle,
        meter_g=mid,
        serving_regime=est["serving_regime"],
        provider=provider,
        energy_source=est["energy_source"],
        pue_source=pue_source,
        rack_profile=rack_prof,
    )
    provenance = {
        "grid_accounting": grid_accounting,
        "grid_live_zones": live_n,
        "grid_total_zones": len(valid_grid),
        "grid_live_share": round(live_n / len(valid_grid), 3),
        "grid_missing_zones": missing,
        # Keep the factors actually used, including on-site generation and any
        # widening for missing zones. Raw zone intensities omit both effects.
        "grid_intensity_g_per_kwh": {"min": i_lo, "mid": i_mid, "max": i_hi},
        "pue_source": pue_source,
        "pue_class": p_entry.get("pue_class"),
        "pue_meter_boundary": pb["pue_meter_boundary"]["pue_category"],
        "quant_source": quant_source,
        "quant_bits": q_bits,
        "quant_widened_to_16bit": widen_quant,
        "energy_tier": est["energy_tier"],
        "energy_source": est["energy_source"],
        "energy_method": est["energy_method"],
        "implied_gpu_power_share": power_share,
        "meter_boundary": pb["meter_boundary"]["it_boundary"],
        "server": est.get("server"),
        "energy_basis": est["energy_basis"],
        "serving_regime": est["serving_regime"],
        "batch": est["batch"],
        "kv_bytes_per_tok": est["kv_bytes_per_tok"],
        "speculative_mode": est["speculative_mode"],
        "speculative_mult": est["speculative_mult"],
        "hardware_class": est["hardware_class"],
        "rack_profile": rack_prof,
        "hardware_source": est["hardware_source"],
        "hardware_multiplier": est["hardware_multiplier"],
        "hw_gpus": est["hw_gpus"],
        "gpu_count_mult": est.get("gpu_count_mult", 1.0),
        "non_gpu_idle_floor_pct": pb.get("non_gpu_idle_floor_pct"),
        "embodied_kg": est["embodied_kg"],
        "embodied_basis": est["embodied_basis"],
        "embodied_lifetime_years": est["embodied_lifetime_years"],
        "inferencex_run_id": est["inferencex_run_id"],
        "inferencex_scenario": est["inferencex_scenario"],
        "operating_tps": est["operating_tps"],
        "streamed_speed_sensitivity_j": est["streamed_speed_sensitivity_j"],
        "token_energy_time_j": est["token_energy_time_j"],
        "token_energy_law_j": est["token_energy_law_j"],
        "model_size_source": model_size_source,
        "context_prefill_mult": est["context_prefill_mult"],
        "context_decode_mult": est["context_decode_mult"],
        "uncertainty_method": "log_rss",
        "grid_weighting": ("capacity_prior" if used_zone_weights else "equal"),
        "btm_blended": bool(btm_applied_zones),
        "has_empirical_benchmark": est["inferencex_row"] is not None or est["energy_source"] == "server_forecast",
        "embodied_infra_kg": est["embodied_infra_kg"],
        "range_coverage": None if server_profile or is_unlisted_model else RANGE_COVERAGE,
        "lca_scope": "inference_operational_and_infrastructure_embodied",
    }

    if cache_reuse is not None:
        provenance["cache_reuse"] = cache_reuse

    # Split by token type: allocate operational + embodied grams in proportion to modelled energy
    # (prefill to prompt tokens, cache reads to cached prompt tokens, decode to generated tokens,
    # generated split between visible output and reasoning by token count). The ML.ENERGY dense tier
    # folds ~0.75 prompt tokens per output token into decode, so there the split leans toward output.
    pre_share = min(1.0, max(0.0, (est["prefill_it_wh"] or 0.0) / est["it_wh_mid"])) if est["it_wh_mid"] > 0 else 0.0
    cr_share = est["cache_read_share_of_prefill"] or 0.0
    out_share = 1.0 - pre_share
    tot_mid = mid + est["embodied_g_mid"]
    tot_lo = lo + est["embodied_g_low"]
    tot_hi = hi + est["embodied_g_high"]
    reason_frac = (t_reason / t_out) if t_out else 0.0
    token_split = {
        "input_uncached": tot_mid * pre_share * (1.0 - cr_share),
        "input_cached": tot_mid * pre_share * cr_share,
        "output": tot_mid * out_share * (1.0 - reason_frac),
        "reasoning": tot_mid * out_share * reason_frac,
    }
    f_lo = tot_lo / tot_mid if tot_mid > 0 else 1.0
    f_hi = tot_hi / tot_mid if tot_mid > 0 else 1.0

    def _per_mtok(g_mid: float, n: int):
        if n <= 0:
            return None
        v = g_mid / n * 1e6
        return (v * f_lo, v, v * f_hi)

    g_per_mtok = {
        "input": _per_mtok(token_split["input_uncached"] + token_split["input_cached"], t_in),
        "output": _per_mtok(token_split["output"] + token_split["reasoning"], t_out),
    }

    return Footprint(
        model, provider, t_in, t_out, e_req, grid_vals, lo, hi, mid, est["embodied_g_mid"],
        (mid + est["embodied_g_mid"]) / denom if denom else None,
        (lo + est["embodied_g_low"]) / denom if denom else None,
        (hi + est["embodied_g_high"]) / denom if denom else None,
        conf, notes,
        tokens_in_uncached=t_in_uncached,
        tokens_in_cached=t_cached,
        tokens_in_cache_write=t_cache_write,
        pue=used_pue,
        energy_wh_low=e_req_low,
        energy_wh_high=e_req_high,
        prefill_wh=None if server_profile else used_pue * est["prefill_it_wh"],
        inferencex_benchmark=est["inferencex_row"],
        pue_band=pue_band,
        idle_overhead=used_idle,
        provenance=provenance,
        contract_views=cviews,
        tokens_reasoning=t_reason,
        token_split_g={} if server_profile else token_split,
        g_per_mtok={} if server_profile else g_per_mtok,
        grid_factor=_grid_factor_provenance(valid_grid),
        data_quality=data_quality(provenance, conf),
        training=training_view(model, t_in + t_out),
        power_breakdown=pb,
        embodied_g_low=est["embodied_g_low"],
        embodied_g_high=est["embodied_g_high"],
    )


def _pinned_tag(provider_pref: dict | None) -> str | None:
    """Return the single pinned '{slug}/{qualifier}' tag from an OpenRouter provider preference, if any."""
    if not provider_pref:
        return None
    only = provider_pref.get("only") or []
    if len(only) == 1 and "/" in only[0]:
        return only[0]
    order = provider_pref.get("order") or []
    if len(order) == 1 and provider_pref.get("allow_fallbacks") is False and "/" in order[0]:
        return order[0]
    return None


# ----------------------------------------------------------------------------
class FootprintError(RuntimeError):
    """Estimation failed after a successful paid call; .response holds the chat response."""

    def __init__(self, msg: str, response: dict):
        super().__init__(msg)
        self.response = response


class CarbonOpenRouter:
    """Drop-in-ish wrapper: chat() returns (response, Footprint)."""

    def __init__(self, api_key: str | None = None, pue: float | None = None):
        if pue is not None and (not _finite(pue) or pue < 1.0):
            raise ValueError(f"PUE must be a finite number of at least 1.0 (facility energy / IT energy), got {pue!r}")
        self.key = api_key or secret("openrouter-api-key", "OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("No OpenRouter key in keychain (openrouter-api-key) or OPENROUTER_API_KEY")
        self.pue = pue

    def _h(self):
        return {"Authorization": f"Bearer {self.key}"}

    def generation(self, gen_id: str, retries: int = 20) -> dict:
        # Stats land a moment after the response; poll briefly.
        for i in range(retries):
            try:
                return _http(f"{OPENROUTER}/generation?id={gen_id}", self._h())["data"]
            except urllib.error.HTTPError as e:
                if e.code != 404 or i == retries - 1:
                    raise
                time.sleep(min(0.5 * (i + 1), 3))
        raise RuntimeError(f"generation {gen_id!r} not fetched (retries={retries})")

    def chat(self, model: str, messages: list[dict], zones: list[str] | None = None,
             total_b: float | None = None, active_b: float | None = None,
             quantization: str | None = None, hardware: str | None = None,
             serving_regime: str = "single_node", batch: int | None = None,
             speculative: str | None = None, gpus: int | None = None, **kw):
        """Send one chat completion and estimate its footprint.

        Inputs the estimator can check locally are validated before the paid call. If estimation
        still fails afterwards, the response is kept: the error is raised as FootprintError
        carrying .response.
        """
        if kw.get("stream"):
            raise ValueError("stream=True is not supported by chat(): it parses one JSON response. "
                             "Stream with your own client and pass the generation record to footprint().")
        if hardware is not None:
            hw_specs = PROVIDER_HARDWARE.get("hardware", {})
            if hardware.lower() not in hw_specs:
                raise ValueError(f"Unknown hardware {hardware!r}; expected one of {sorted(hw_specs)}")
        canon = resolve_model_id(model)
        if canon not in MODELS and total_b is None:
            raise ValueError(f"No parameter count for {model!r}; pass total_b= and active_b= before calling.")
        if serving_regime not in SERVING_REGIME_BATCH:
            raise ValueError(f"Unknown serving_regime {serving_regime!r}")
        if speculative is not None and str(speculative).lower() not in SPECULATIVE_MODES:
            raise ValueError(f"Unknown speculative mode {speculative!r}; expected one of {sorted(SPECULATIVE_MODES)}")
        # The same physical checks footprint() applies, on the sizes it would use, before anything is billed.
        tot, act = total_b, active_b
        if tot is None:
            tot, default_active = MODELS[canon]
            if act is None:
                act = default_active
        if act is None:
            act = tot
        _check_physical(total_b=tot, active_b=act, pue=self.pue, batch=batch)
        if gpus is not None:
            _check_gpu_count(gpus, canon, tot, act, serving_regime, batch)
        resp = _http(f"{OPENROUTER}/chat/completions", self._h(), {"model": model, "messages": messages, **kw})
        try:
            gen = self.generation(resp["id"])
            tag = _pinned_tag(kw.get("provider"))
            fp = footprint(gen, total_b, active_b, zones, self.pue,
                           endpoint_tag=tag, quantization=quantization,
                           usage=resp.get("usage"), hardware=hardware,
                           serving_regime=serving_regime, batch=batch,
                           speculative=speculative, gpus=gpus)
        except Exception as e:
            raise FootprintError(f"request succeeded but the footprint could not be estimated: {e}", resp) from e
        return resp, fp


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Carbon per token for one OpenRouter call or an offline eight-GPU server scenario")
    p.add_argument("prompt", nargs="?", default=None, help="Prompt text, '-' to read stdin, or pipe on stdin")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--server-profile", choices=sorted(SERVER_PROFILES),
                   help="Estimate one representative request offline on the specified loaded eight-GPU node")
    p.add_argument("--aggregate-tps", type=float, help="Measured output tokens/s across that entire node")
    p.add_argument("--ac-w", type=float, help="Measured input watts for the same node and time window")
    p.add_argument("--pue", type=float, help="Facility PUE for a server profile")
    p.add_argument("--model", help="OpenRouter model (default meta-llama/llama-3.1-8b-instruct)")
    p.add_argument("--zones", help="comma-separated Electricity Maps zones, e.g. SE-SE3,FR")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--quantization", help="override weight precision, e.g. fp8, fp4, bf16")
    p.add_argument("--hardware", help="override GPU hardware family, e.g. h100, h200, b200, gb200, mi355x, rtx6000pro")
    p.add_argument("--regime", choices=sorted(SERVING_REGIME_BATCH), default="single_node",
                   help="Serving concurrency regime: single_node (B=64), interactive (B=8), single_stream (B=1), agentic_single_stream (B=1 + host/idle), or large_ep (B=4096)")
    p.add_argument("--batch", type=int, default=None, help="Explicit serving concurrency batch size override (e.g. 1, 8, 64)")
    p.add_argument("--gpus", type=int, choices=GPU_COUNTS,
                   help="GPUs one copy of the model is split across (default: no adjustment)")
    p.add_argument("--speculative", choices=sorted(SPECULATIVE_MODES), default="none",
                   help="Opt-in speculative decoding mode (default: none; mtp/eagle per arXiv:2610.40287)")
    p.add_argument("--provider", help="pin a single OpenRouter provider/region tag, e.g. amazon-bedrock/eu-west-1")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON to stdout")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress model reply text on stderr")
    p.add_argument("--training", action="store_true",
                   help="also print amortised model training as a separate line (headline unchanged)")
    p.add_argument("--claims", action="store_true",
                   help="also print the provider's renewable-contract claim (accounting overlay; headline unchanged)")
    a = p.parse_args(argv)
    if a.server_profile:
        if (a.prompt is not None or a.model or a.hardware or a.quantization or a.batch is not None or a.gpus
                or a.provider or a.regime != "single_node" or a.speculative != "none"):
            p.error("The server profile fixes the workload and hardware. Use --zones and --pue for the site.")
        try:
            fp = server_footprint(a.server_profile, aggregate_tps=a.aggregate_tps, ac_w=a.ac_w,
                                  zones=a.zones.split(",") if a.zones else None, pue=a.pue)
        except ValueError as exc:
            p.error(str(exc))
        resp = None
    else:
        if any(x is not None for x in (a.aggregate_tps, a.ac_w, a.pue)):
            p.error("Provide a prompt or use --server-profile for offline server readings")
        a.model = a.model or "meta-llama/llama-3.1-8b-instruct"
        prompt = a.prompt
        if prompt == "-" or (prompt is None and not sys.stdin.isatty()):
            prompt = sys.stdin.read().strip()
        if not prompt:
            p.error("Provide a prompt argument or pipe prompt text on stdin.")
        kw: dict[str, Any] = {"max_tokens": a.max_tokens}
        if a.provider:
            kw["provider"] = {"only": [a.provider], "allow_fallbacks": False}
        try:
            resp, fp = CarbonOpenRouter().chat(a.model, [{"role": "user", "content": prompt}],
                                               zones=a.zones.split(",") if a.zones else None,
                                               quantization=a.quantization, hardware=a.hardware,
                                               serving_regime=a.regime, batch=a.batch,
                                               speculative=a.speculative, gpus=a.gpus, **kw)
        except KeyboardInterrupt:
            return 130
        except (ValueError, RuntimeError, OSError, FootprintError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    if a.json:
        if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
            from . import provenance
        else:  # run from a checkout
            import provenance
        # Footprint.provenance is this estimate's own record; the run's code and input hashes sit beside it.
        print(json.dumps({**asdict(fp), "load_scenarios": fp.load_scenarios(),
                          "run_provenance": provenance.record()}, indent=2))
    else:
        if resp is not None and not a.quiet:
            print(resp["choices"][0]["message"]["content"].strip(), "\n", file=sys.stderr)
        print(fp.summary())
        if a.training:
            print("  " + training_line(fp.training))
        if a.claims:
            print("  " + (contract_line(fp.contract_views) or "provider contracts: nothing published that we found"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
