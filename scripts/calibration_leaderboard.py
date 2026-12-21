#!/usr/bin/env python3
"""Reproducible offline Calibration Leaderboard across open LLM energy estimators.

Scores Gramly methods and published peer methodologies head-to-head against
three pinned, open-licensed empirical measurement suites:

  1. Whole-Server AC Wall Power (N = 18 audited 8-GPU MLPerf runs:
     6 MaxQ runs from reports/Wall measurements.json + 12 runs from data/mlperf_power.json)
  2. ML.ENERGY v3 Dense GPU-Only Steady State (N = 202 H100 & B200 rows)
  3. ML.ENERGY v3 MoE GPU-Only Steady State (N = 250 H100 & B200 rows across 8 MoE families)

Outputs:
  - data/calibration_leaderboard.json      (machine-readable scores, rows, equations, input hashes)
  - reports/Calibration leaderboard.md     (CI-verified Markdown report)
  - docs/calibration.html                  (self-contained offline interactive leaderboard page)

Deterministic and strictly offline under scripts/no_network.py.

Usage:
    python3 scripts/calibration_leaderboard.py           # rebuild outputs
    python3 scripts/calibration_leaderboard.py --check   # exit 1 if outputs are stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as stats
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts.serving_candidate import (  # noqa: E402
    DEVICES,
    WORK,
    Case,
    baseline as gramly_wall_baseline,
    estimate as gramly_wall_candidate,
    with_rate as gramly_wall_measured_tps,
)
from scripts.validate_candidate import references as load_mlperf_references, wall_rows  # noqa: E402

INPUT_FILES = [
    "reports/Wall measurements.json",
    "reports/Throughput references.json",
    "data/mlperf_power.json",
    "data/mlenergy_v3.json",
    "data/provider_hardware.json",
]

OUT_JSON = ROOT / "data" / "calibration_leaderboard.json"
OUT_REPORT = ROOT / "reports" / "Calibration leaderboard.md"
OUT_HTML = ROOT / "docs" / "calibration.html"

PREC_BITS = {"bf16": 16, "fp16": 16, "fp8": 8, "mxfp4": 4, "fp4": 4}
GREEN_AI_PROMPT_ALPHA = 0.0065  # midpoint of 0.005-0.008 (georgiostsokas/green-ai)

METHODS_META: dict[str, dict[str, str]] = {
    "gramly_default": {
        "name": "Gramly default (B=64)",
        "category": "blind_forecast",
        "calibration_status": "out-of-sample",
        "basis": "server_it_j_per_out_tok",
        "equation": "token_carbon.estimate_it_energy at default interactive B=64 with hardware multiplier and base-plus-slope server conversion",
        "citation": "Gramly token_carbon.py (two-term ML.ENERGY dense + routing MoE + additive KV + base/slope server model)",
    },
    "gramly_batch": {
        "name": "Gramly default (benchmark batch)",
        "category": "blind_forecast",
        "calibration_status": "out-of-sample",
        "basis": "server_it_j_per_out_tok",
        "equation": "token_carbon.estimate_it_energy evaluated at each benchmark's configured batch (256, or 64 for interactive)",
        "citation": "Gramly token_carbon.py + scripts/serving_candidate.py",
    },
    "gramly_candidate_roofline": {
        "name": "Gramly loaded-server candidate (roofline)",
        "category": "blind_forecast",
        "calibration_status": "cross-vendor transfer",
        "basis": "server_ac_j_per_out_tok",
        "equation": "node_watts(TDP, cap) / transferred_throughput(roofline), excluding target GPU and all 3 wall-power vendors",
        "citation": "Gramly scripts/serving_candidate.py (MLPerf 5.0/5.1 reference transfer)",
    },
    "gramly_candidate_compute": {
        "name": "Gramly loaded-server candidate (compute-only)",
        "category": "blind_forecast",
        "calibration_status": "cross-vendor transfer",
        "basis": "server_ac_j_per_out_tok",
        "equation": "node_watts(TDP, cap) / transferred_throughput(peak_tflops), excluding target GPU and wall-power vendors",
        "citation": "Gramly scripts/serving_candidate.py (compute-scaling ablation)",
    },
    "ecologits_joss2025": {
        "name": "EcoLogits (JOSS 2025, H100 B=64)",
        "category": "blind_forecast",
        "calibration_status": "out-of-sample",
        "basis": "server_it_j_per_out_tok",
        "equation": "gpus * (1.17e-6 * exp(-0.0112 * 64) * active_b + 4.05e-5) * 3600 + t_tok * 1200 * (gpus/8) / 64",
        "citation": "Rince & Banse (2025), EcoLogits (JOSS, https://ecologits.ai/latest/methodology/llm_inference/)",
    },
    "green_ai_prompt_ext": {
        "name": "green-ai (EcoLogits + prompt alpha=0.0065)",
        "category": "blind_forecast",
        "calibration_status": "out-of-sample",
        "basis": "server_it_j_per_out_tok",
        "equation": "ecologits_joss2025 * (1 + 0.0065 * prompt_tokens / output_tokens)",
        "citation": "georgiostsokas/green-ai (MIT, 2026; alpha=0.005-0.008 measured over ~100k H100 requests)",
    },
    "diagnostic_measured_tps": {
        "name": "Diagnostic: Gramly power / measured tok/s",
        "category": "diagnostic",
        "calibration_status": "diagnostic (uses target throughput)",
        "basis": "server_ac_j_per_out_tok",
        "equation": "(1200 W + 8 * 1.35 * min(0.86 * TDP, cap_w)) / measured_output_tokens_per_s",
        "citation": "Gramly scripts/serving_candidate.py (isolates power error from throughput error)",
    },
    "gramly_dense_with_batch": {
        "name": "Gramly two-term dense (actual batch)",
        "category": "batch_aware",
        "calibration_status": "in-sample H100 / cross-chip B200",
        "basis": "gpu_j_per_out_tok",
        "equation": "(0.203 * P * bytes_pp / avg_batch + 0.00566 * P) * hw_mult_dense",
        "citation": "Gramly token_carbon.dense_decode_j + data/provider_hardware.json",
    },
    "gramly_dense_default_b64": {
        "name": "Gramly two-term dense (blind B=64)",
        "category": "blind_forecast",
        "calibration_status": "in-sample H100 / cross-chip B200",
        "basis": "gpu_j_per_out_tok",
        "equation": "(0.203 * P * bytes_pp / 64 + 0.00566 * P) * hw_mult_dense",
        "citation": "Gramly token_carbon.dense_decode_j (default B=64) + data/provider_hardware.json",
    },
    "ecologits_gpu_b64": {
        "name": "EcoLogits GPU curve (H100 B=64)",
        "category": "blind_forecast",
        "calibration_status": "out-of-sample",
        "basis": "gpu_j_per_out_tok",
        "equation": "gpus * (1.17e-6 * exp(-0.0112 * 64) * active_b + 4.05e-5) * 3600",
        "citation": "Rince & Banse (2025), EcoLogits GPU decode fit (JOSS)",
    },
    "token_energy_law_gpu": {
        "name": "Token-Energy Law (actual batch + measured ITL)",
        "category": "diagnostic",
        "calibration_status": "out-of-sample (uses measured ITL)",
        "basis": "gpu_j_per_out_tok",
        "equation": "c + alpha * (P * bytes_pp / avg_batch) + beta * q_kv + gpus * P_tau / (avg_batch * 1000 / median_itl_ms)",
        "citation": "Token-Energy Law (arXiv:2610.28576) Hopper/Blackwell coefficients in token_carbon.py",
    },
    "gramly_moe_with_batch": {
        "name": "Gramly routing MoE (actual batch)",
        "category": "batch_aware",
        "calibration_status": "jointly calibrated H100 / cross-chip B200",
        "basis": "gpu_j_per_out_tok",
        "equation": "3.5 * moe_decode_j_raw(total_b, active_b, routing, bits, avg_batch) * hw_mult_moe",
        "citation": "Gramly token_carbon.moe_decode_j_raw + data/provider_hardware.json",
    },
    "gramly_moe_default_b64": {
        "name": "Gramly routing MoE (blind B=64)",
        "category": "blind_forecast",
        "calibration_status": "jointly calibrated H100 / cross-chip B200",
        "basis": "gpu_j_per_out_tok",
        "equation": "3.5 * moe_decode_j_raw(total_b, active_b, routing, bits, 64) * hw_mult_moe",
        "citation": "Gramly token_carbon.moe_decode_j_raw (default B=64) + data/provider_hardware.json",
    },
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ecologits_gpus(total_b: float, bits: int) -> int:
    mem = tc.MEM_OVERHEAD * total_b * bits / 8.0
    return 2 ** math.ceil(math.log2(max(1, math.ceil(mem / tc.GPU_MEM_GB))))


def ecologits_gpu_j_per_tok(total_b: float, active_b: float, bits: int, batch: int = tc.BATCH) -> float:
    """Published EcoLogits (JOSS 2025) GPU-only decode energy (J/output token)."""
    gpus = _ecologits_gpus(total_b, bits)
    wh_per_gpu_tok = tc.ALPHA * math.exp(tc.BETA * batch) * active_b + tc.GAMMA
    return gpus * wh_per_gpu_tok * 3600.0


def ecologits_server_j_per_tok(total_b: float, active_b: float, bits: int, batch: int = tc.BATCH) -> float:
    """Published EcoLogits (JOSS 2025) whole-server IT energy before PUE (J/output token)."""
    gpus = _ecologits_gpus(total_b, bits)
    gpu_j = ecologits_gpu_j_per_tok(total_b, active_b, bits, batch=batch)
    t_s_per_tok = 6.78e-4 * active_b + 3.12e-4 * batch + 1.94e-2
    host_j = t_s_per_tok * tc.SERVER_NON_GPU_W * (gpus / 8.0) / float(batch)
    return gpu_j + host_j


def green_ai_server_j_per_tok(
    total_b: float,
    active_b: float,
    bits: int,
    prompt_tokens: int,
    output_tokens: int,
    alpha: float = GREEN_AI_PROMPT_ALPHA,
) -> float:
    """georgiostsokas/green-ai extension of EcoLogits with measured prompt correction."""
    base = ecologits_server_j_per_tok(total_b, active_b, bits)
    return base * (1.0 + alpha * (float(prompt_tokens) / max(float(output_tokens), 1.0)))


def gramly_wall_band(case: Case) -> tuple[float, float, float]:
    """Gramly default (low, mid, high) server IT J/output token on a wall-power case."""
    x = WORK[case.workload]
    device = DEVICES[case.gpu]
    hw_key = "h100" if case.gpu == "h100_nvl" else case.gpu
    ls, _ = tc.model_context_profile(x.name, x.total, x.active)
    sec = tc._pred_duration_s(x.active, x.output, x.prompt, 0, device.bits, ls)
    est = tc.estimate_it_energy(
        x.name,
        None,
        x.total,
        x.active,
        x.output,
        x.prompt,
        0,
        sec,
        device.bits,
        "user",
        False,
        hardware=hw_key,
        apply_idle=False,
    )
    return (
        est["it_wh_low"] * 3600.0 / x.output,
        est["it_wh_mid"] * 3600.0 / x.output,
        est["it_wh_high"] * 3600.0 / x.output,
    )


def score_predictions(
    preds: list[float],
    measured: list[float],
    *,
    bands: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute symmetric log-ratio error summary metrics for a method."""
    ratios = [p / m for p, m in zip(preds, measured, strict=True)]
    logs = [math.log(r) for r in ratios]
    abs_logs = [abs(x) for x in logs]
    n = len(ratios)
    within_2x = sum(0.5 <= r <= 2.0 for r in ratios)
    within_15x = sum((1.0 / 1.5) <= r <= 1.5 for r in ratios)
    in_band: int | None = None
    if bands is not None:
        in_band = sum(lo <= m <= hi for (lo, hi), m in zip(bands, measured, strict=True))
    return {
        "n": n,
        "typical_error_x": round(math.exp(stats.mean(abs_logs)), 3),
        "median_error_x": round(math.exp(stats.median(abs_logs)), 3),
        "geometric_bias": round(math.exp(stats.mean(logs)), 3),
        "worst_error_x": round(max(math.exp(x) for x in abs_logs), 2),
        "underestimates": sum(x < 0 for x in logs),
        "within_2x": within_2x,
        "within_2x_pct": round(100.0 * within_2x / n, 1) if n else 0.0,
        "within_1_5x": within_15x,
        "within_1_5x_pct": round(100.0 * within_15x / n, 1) if n else 0.0,
        "in_band": in_band,
        "in_band_pct": round(100.0 * in_band / n, 1) if (in_band is not None and n) else None,
    }


def evaluate_wall_suite() -> dict[str, Any]:
    """Suite 1: 18 audited 8-GPU MLPerf whole-server AC wall-power runs."""
    snap = json.loads((ROOT / "reports" / "Throughput references.json").read_text(encoding="utf-8"))
    refs = load_mlperf_references(snap)
    cases = list(wall_rows())
    measured = [w / t for _, w, t in cases]

    bands_default = [gramly_wall_band(c) for c, _, _ in cases]
    preds: dict[str, list[float]] = {
        "gramly_default": [gramly_wall_baseline(c) for c, _, _ in cases],
        "gramly_batch": [gramly_wall_baseline(c, WORK[c.workload].batch) for c, _, _ in cases],
        "gramly_candidate_roofline": [gramly_wall_candidate(c, refs) for c, _, _ in cases],
        "gramly_candidate_compute": [gramly_wall_candidate(c, refs, scaling="compute") for c, _, _ in cases],
        "ecologits_joss2025": [
            ecologits_server_j_per_tok(WORK[c.workload].total, WORK[c.workload].active, DEVICES[c.gpu].bits)
            for c, _, _ in cases
        ],
        "green_ai_prompt_ext": [
            green_ai_server_j_per_tok(
                WORK[c.workload].total,
                WORK[c.workload].active,
                DEVICES[c.gpu].bits,
                WORK[c.workload].prompt,
                WORK[c.workload].output,
            )
            for c, _, _ in cases
        ],
        "diagnostic_measured_tps": [gramly_wall_measured_tps(c, t) for c, _, t in cases],
    }

    leaderboard = []
    for mid, p_list in preds.items():
        b_list = [(lo, hi) for lo, _, hi in bands_default] if mid == "gramly_default" else None
        metrics = score_predictions(p_list, measured, bands=b_list)
        leaderboard.append({"method_id": mid, **METHODS_META[mid], **metrics})
    # Sort blind forecasts by typical error ascending; keep diagnostic rows at the bottom
    leaderboard.sort(key=lambda r: (1 if r["category"] == "diagnostic" else 0, r["typical_error_x"]))

    rows = []
    for idx, ((c, watts, tps), meas) in enumerate(zip(cases, measured, strict=True)):
        lo, _, hi = bands_default[idx]
        rows.append({
            "id": f"{c.gpu}-{c.workload}-{c.mode.lower()}",
            "gpu": c.gpu,
            "workload": c.workload,
            "mode": c.mode,
            "cap_w": c.cap_w,
            "ac_w": round(watts, 1),
            "output_tps": round(tps, 1),
            "measured_j": round(meas, 4),
            "gramly_default_band": [round(lo, 4), round(hi, 4)],
            "predictions": {mid: round(p_list[idx], 4) for mid, p_list in preds.items()},
        })

    return {
        "id": "wall_ac_18",
        "title": "Whole-Server AC Wall Power (8-GPU MLPerf)",
        "unit": "AC J / output token",
        "n_rows": len(cases),
        "description": (
            "18 audited 8-GPU AC wall-power runs (6 MaxQ MLPerf 4.0/4.1 runs + 12 MLPerf 5.0/5.1 runs) "
            "spanning H100, H100 NVL, H200 and B200 across dense (8B, 70B, 405B) and MoE (Mixtral 8x7B) models. "
            "These are saturated high-throughput benchmark servers, not lightly loaded interactive traffic."
        ),
        "leaderboard": leaderboard,
        "rows": rows,
    }


def _mlenergy_rows() -> list[dict[str, Any]]:
    data = json.loads((ROOT / "data" / "mlenergy_v3.json").read_text(encoding="utf-8"))
    return [r for r in data["rows"] if not r.get("known_artefact")]


def _hw_mult(gpu_model: str, *, is_dense: bool) -> float:
    key = gpu_model.lower()
    hw = tc.PROVIDER_HARDWARE["hardware"][key]
    return float(hw["mult_dense"][1] if is_dense else hw["mult_moe"][1])


def _token_energy_law_gpu_j(row: dict[str, Any]) -> float:
    gpu_key = row["gpu_model"].lower()
    if gpu_key == "b200":
        c_j, a_j, b_j, p_tau = tc.TOKEN_ENERGY_LAW_BLACKWELL
    else:
        c_j, a_j, b_j, p_tau = tc.TOKEN_ENERGY_LAW_HOPPER
    bits = PREC_BITS[row["precision"]]
    bpp = tc.QUANT_TO_BYTES[bits]
    batch = max(float(row["avg_batch_size"]), 1.0)
    total_b = float(row["total_params_b"])
    q_w = (total_b * bpp) / batch
    # Reference context for ML.ENERGY v3 (~500 tokens for chat; longer output for gpqa)
    l_bar = 300.0 + 0.5 * float(row.get("avg_output_len") or 400.0)
    kv_b = tc.model_kv_bytes_per_tok(row["openrouter_id"], total_b, float(row["active_params_b"]))
    q_kv = kv_b * (l_bar + 1.0) / 1e9
    streamed_tps = 1000.0 / max(float(row["median_itl_ms"]), 0.1)
    tau_agg_s = 1.0 / (batch * streamed_tps)
    gpus = max(float(row.get("num_gpus") or 1), 1.0)
    return c_j + a_j * q_w + b_j * q_kv + gpus * p_tau * tau_agg_s


def evaluate_mlenergy_dense_suite() -> dict[str, Any]:
    """Suite 2: ML.ENERGY v3 dense GPU-only steady-state measurements (H100 & B200)."""
    rows = [r for r in _mlenergy_rows() if r["is_dense"]]

    def _run_slice(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        meas = [float(r["energy_per_token_joules"]) for r in subset]
        preds = {
            "gramly_dense_with_batch": [
                tc.dense_decode_j(float(r["total_params_b"]), PREC_BITS[r["precision"]], float(r["avg_batch_size"]))
                * _hw_mult(r["gpu_model"], is_dense=True)
                for r in subset
            ],
            "gramly_dense_default_b64": [
                tc.dense_decode_j(float(r["total_params_b"]), PREC_BITS[r["precision"]], 64.0)
                * _hw_mult(r["gpu_model"], is_dense=True)
                for r in subset
            ],
            "ecologits_gpu_b64": [
                ecologits_gpu_j_per_tok(
                    float(r["total_params_b"]),
                    float(r["active_params_b"]),
                    PREC_BITS[r["precision"]],
                )
                for r in subset
            ],
            "token_energy_law_gpu": [_token_energy_law_gpu_j(r) for r in subset],
        }
        board = []
        for mid, p_list in preds.items():
            metrics = score_predictions(p_list, meas)
            board.append({"method_id": mid, **METHODS_META[mid], **metrics})
        board.sort(key=lambda r: (1 if r["category"] == "diagnostic" else 0, r["typical_error_x"]))
        return board

    h100_rows = [r for r in rows if r["gpu_model"] == "H100"]
    b200_rows = [r for r in rows if r["gpu_model"] == "B200"]
    b64_rows = [r for r in rows if r["max_num_seqs"] == 64]

    # Sample rows at B=64 for per-row inspection in the web chart
    sample_rows = []
    for r in sorted(b64_rows, key=lambda x: (x["gpu_model"], x["total_params_b"], x["openrouter_id"], x["task"])):
        bits = PREC_BITS[r["precision"]]
        sample_rows.append({
            "id": f"{r['gpu_model'].lower()}-{r['openrouter_id']}-{r['task']}-b{r['max_num_seqs']}",
            "gpu": r["gpu_model"],
            "model": r["openrouter_id"],
            "task": r["task"],
            "precision": r["precision"],
            "avg_batch": round(float(r["avg_batch_size"]), 1),
            "measured_j": round(float(r["energy_per_token_joules"]), 4),
            "predictions": {
                "gramly_dense_with_batch": round(
                    tc.dense_decode_j(float(r["total_params_b"]), bits, float(r["avg_batch_size"]))
                    * _hw_mult(r["gpu_model"], is_dense=True),
                    4,
                ),
                "gramly_dense_default_b64": round(
                    tc.dense_decode_j(float(r["total_params_b"]), bits, 64.0)
                    * _hw_mult(r["gpu_model"], is_dense=True),
                    4,
                ),
                "ecologits_gpu_b64": round(
                    ecologits_gpu_j_per_tok(float(r["total_params_b"]), float(r["active_params_b"]), bits),
                    4,
                ),
                "token_energy_law_gpu": round(_token_energy_law_gpu_j(r), 4),
            },
        })

    return {
        "id": "mlenergy_dense_gpu",
        "title": "ML.ENERGY v3 Dense GPU-Only Steady State",
        "unit": "GPU J / output token",
        "n_rows": len(rows),
        "description": (
            "Measured Zeus/NVML GPU-only steady-state energy (vLLM 0.11.1, chunked prefill folded in) across "
            "dense models (8B to 70B+) on H100 and B200 over batch caps 8 to 256+. "
            "H100 dense rows are in-sample for Gramly's two-term fit; B200 tests cross-chip scaling."
        ),
        "leaderboard": _run_slice(rows),
        "slices": {
            "h100_in_sample": {"label": "H100 dense (in-sample for Gramly fit)", "n_rows": len(h100_rows), "leaderboard": _run_slice(h100_rows)},
            "b200_cross_chip": {"label": "B200 dense (cross-chip scaling)", "n_rows": len(b200_rows), "leaderboard": _run_slice(b200_rows)},
            "batch_64_matched": {"label": "Matched sequence cap B=64 (H100 + B200)", "n_rows": len(b64_rows), "leaderboard": _run_slice(b64_rows)},
        },
        "sample_rows_b64": sample_rows,
    }


def evaluate_mlenergy_moe_suite() -> dict[str, Any]:
    """Suite 3: ML.ENERGY v3 MoE GPU-only steady-state measurements (H100 & B200)."""
    rows = [r for r in _mlenergy_rows() if (not r["is_dense"]) and r["openrouter_id"] in tc.MOE_ROUTING]

    def _gramly_moe(r: dict[str, Any], batch: float) -> float:
        routing = tc.MOE_ROUTING[r["openrouter_id"]]
        bits = PREC_BITS[r["precision"]]
        raw = tc.moe_decode_j_raw(
            float(r["total_params_b"]),
            float(r["active_params_b"]),
            routing,
            quant_bits=bits,
            batch=batch,
            mode="skewed",
        )
        return tc.KAPPA_MOE_GPU * raw * _hw_mult(r["gpu_model"], is_dense=False)

    def _run_slice(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        meas = [float(r["energy_per_token_joules"]) for r in subset]
        preds = {
            "gramly_moe_with_batch": [_gramly_moe(r, float(r["avg_batch_size"])) for r in subset],
            "gramly_moe_default_b64": [_gramly_moe(r, 64.0) for r in subset],
            "ecologits_gpu_b64": [
                ecologits_gpu_j_per_tok(
                    float(r["total_params_b"]),
                    float(r["active_params_b"]),
                    PREC_BITS[r["precision"]],
                )
                for r in subset
            ],
        }
        board = []
        for mid, p_list in preds.items():
            metrics = score_predictions(p_list, meas)
            board.append({"method_id": mid, **METHODS_META[mid], **metrics})
        board.sort(key=lambda r: r["typical_error_x"])
        return board

    h100_rows = [r for r in rows if r["gpu_model"] == "H100"]
    b200_rows = [r for r in rows if r["gpu_model"] == "B200"]
    b64_rows = [r for r in rows if r["max_num_seqs"] == 64]

    return {
        "id": "mlenergy_moe_gpu",
        "title": "ML.ENERGY v3 MoE GPU-Only Steady State",
        "unit": "GPU J / output token",
        "n_rows": len(rows),
        "description": (
            "Measured Zeus/NVML GPU-only steady-state energy across 8 open-weight MoE families "
            "(DeepSeek-R1/V3.1, Llama 4 Scout/Maverick, Qwen3-30B/235B, gpt-oss-20B/120B) on H100 and B200."
        ),
        "leaderboard": _run_slice(rows),
        "slices": {
            "h100_moe": {"label": "H100 MoE", "n_rows": len(h100_rows), "leaderboard": _run_slice(h100_rows)},
            "b200_moe": {"label": "B200 MoE", "n_rows": len(b200_rows), "leaderboard": _run_slice(b200_rows)},
            "batch_64_matched": {"label": "Matched sequence cap B=64 (H100 + B200)", "n_rows": len(b64_rows), "leaderboard": _run_slice(b64_rows)},
        },
    }


def build_leaderboard() -> dict[str, Any]:
    """Run all three calibration suites offline and return the structured payload."""
    wall = evaluate_wall_suite()
    dense = evaluate_mlenergy_dense_suite()
    moe = evaluate_mlenergy_moe_suite()
    input_hashes = {rel: _sha256_file(ROOT / rel) for rel in INPUT_FILES}
    total_runs = wall["n_rows"] + dense["n_rows"] + moe["n_rows"]
    return {
        "_meta": {
            "schema_version": "1.0.0",
            "gramly_version": tc.__version__,
            "total_measured_runs": total_runs,
            "metric_definition": (
                "Typical error = exp(mean(|log(pred/measured)|)), so 0.5x and 2.0x incur identical 2.00x error. "
                "Geometric bias = exp(mean(log(pred/measured))); values < 1 underestimate and > 1 overestimate."
            ),
            "input_hashes": input_hashes,
        },
        "suites": {
            "wall_ac_18": wall,
            "mlenergy_dense_gpu": dense,
            "mlenergy_moe_gpu": moe,
        },
    }


def _md_table(rows: list[dict[str, Any]], *, show_in_band: bool = False) -> list[str]:
    headers = [
        "Method",
        "Status",
        "Typical error",
        "Median error",
        "Geom. bias",
        "Within 2x",
        "Worst",
        "Underest.",
    ]
    align = [" :--- ", " :--- ", " ---: ", " ---: ", " ---: ", " ---: ", " ---: ", " ---: "]
    if show_in_band:
        headers.append("In band")
        align.append(" ---: ")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    for r in rows:
        cols = [
            f"**{r['name']}**" if r["category"] != "diagnostic" else f"*{r['name']}*",
            r["calibration_status"],
            f"{r['typical_error_x']:.3f}x",
            f"{r['median_error_x']:.3f}x",
            f"{r['geometric_bias']:.3f}x",
            f"{r['within_2x']}/{r['n']} ({r['within_2x_pct']:.0f}%)",
            f"{r['worst_error_x']:.2f}x",
            f"{r['underestimates']}/{r['n']}",
        ]
        if show_in_band:
            cols.append(f"{r['in_band']}/{r['n']}" if r["in_band"] is not None else "n/a")
        lines.append("| " + " | ".join(cols) + " |")
    return lines


def render_markdown(board: dict[str, Any]) -> str:
    """Render reports/Calibration leaderboard.md (zero em-dashes)."""
    m = board["_meta"]
    wall = board["suites"]["wall_ac_18"]
    dense = board["suites"]["mlenergy_dense_gpu"]
    moe = board["suites"]["mlenergy_moe_gpu"]

    lines = [
        "# Open LLM Energy Calibration Leaderboard",
        "",
        f"*Gramly version:* `{m['gramly_version']}` · *Total measured runs:* **{m['total_measured_runs']}** "
        f"({wall['n_rows']} whole-server AC wall runs + {dense['n_rows']} dense GPU runs + {moe['n_rows']} MoE GPU runs).",
        "",
        "This leaderboard evaluates Gramly and published peer methodologies head-to-head on pinned, "
        "open-licensed measurements, strictly offline. Every method is scored on the exact physical boundary of each "
        "suite (whole-server AC/IT J/output token for Suite 1; GPU-only J/output token for Suites 2 and 3) with "
        "in-sample calibration vs. out-of-sample transfer labelled explicitly.",
        "",
        f"**Scoring rule:** {m['metric_definition']}",
        "",
        "## 1. Whole-Server AC Wall Power (N = 18 audited 8-GPU MLPerf runs)",
        "",
        wall["description"],
        "",
        *_md_table(wall["leaderboard"], show_in_band=True),
        "",
        "### Per-run AC wall comparison (J / output token)",
        "",
        "| Run | AC measured | Gramly default | Gramly candidate | EcoLogits | green-ai | Diagnostic (meas. tok/s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in wall["rows"]:
        p = row["predictions"]
        lines.append(
            f"| `{row['id']}` | {row['measured_j']:.4f} | {p['gramly_default']:.4f} | "
            f"{p['gramly_candidate_roofline']:.4f} | {p['ecologits_joss2025']:.4f} | "
            f"{p['green_ai_prompt_ext']:.4f} | {p['diagnostic_measured_tps']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Dense GPU-Only Steady State (ML.ENERGY v3, N = 202 rows)",
        "",
        dense["description"],
        "",
        "### All dense rows (H100 + B200, all batch caps)",
        "",
        *_md_table(dense["leaderboard"]),
        "",
        "### Matched batch cap B = 64 (H100 + B200)",
        "",
        *_md_table(dense["slices"]["batch_64_matched"]["leaderboard"]),
        "",
        "### H100 dense (in-sample for Gramly fit) vs. B200 dense (cross-chip scaling)",
        "",
        "**H100 dense (`N = 101`):**",
        "",
        *_md_table(dense["slices"]["h100_in_sample"]["leaderboard"]),
        "",
        "**B200 dense (`N = 101`):**",
        "",
        *_md_table(dense["slices"]["b200_cross_chip"]["leaderboard"]),
        "",
        "## 3. MoE GPU-Only Steady State (ML.ENERGY v3, N = 250 rows)",
        "",
        moe["description"],
        "",
        "### All MoE rows (H100 + B200, 8 model families)",
        "",
        *_md_table(moe["leaderboard"]),
        "",
        "### Matched batch cap B = 64 (H100 + B200)",
        "",
        *_md_table(moe["slices"]["batch_64_matched"]["leaderboard"]),
        "",
        "## Method equations, boundaries, and caveats",
        "",
    ])
    for mid, meta in METHODS_META.items():
        lines.append(f"- **{meta['name']}** (`{mid}`, `{meta['calibration_status']}`): `{meta['equation']}`. Source: {meta['citation']}.")

    lines.extend([
        "",
        "## Important limitations",
        "",
        "1. **Benchmark servers are not interactive coding sessions.** The 18 MLPerf AC runs operate saturated 8-GPU nodes "
        "at very large batch sizes (up to 3,072 sequences). Do not apply a blanket constant divisor from Suite 1 to interactive "
        "single-user estimates, because Suite 2 shows that low-batch serving (`B <= 16`) can already run above `B = 64` defaults.",
        "2. **Fair boundary matching for EcoLogits and green-ai.** Both EcoLogits (JOSS 2025) and `green-ai` were fitted "
        "for H100-class serving around `B = 64` and do not include Blackwell/Hopper hardware multipliers or arbitrary batch scaling. "
        "In Suite 1 we give both methods the benchmark's exact weight precision (`bits`) and exclude facility PUE to match the server AC wall meter.",
        "3. **Missing ground truth.** None of the 470 runs here is an AC-metered, multi-turn interactive coding-agent workload with "
        "85 to 90% KV cache reuse and human pauses. Use `studies/server_meter/reconcile.py` to add the first real metered agent pilot.",
        "",
        "## Reproducibility",
        "",
        "- Machine-readable scores: [`data/calibration_leaderboard.json`](../data/calibration_leaderboard.json).",
        "- Interactive web view: [Calibration leaderboard](https://fiacrerougieux.github.io/gramly/calibration.html).",
        "- Verify offline: `python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py --check`.",
        "",
    ])
    return "\n".join(lines)


def render_html(board: dict[str, Any]) -> str:
    """Render docs/calibration.html (self-contained offline explorer, zero em-dashes)."""
    embedded = json.dumps(board, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    ver = board["_meta"]["gramly_version"]
    total = board["_meta"]["total_measured_runs"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Open LLM Energy Calibration Leaderboard | Gramly</title>
<meta name="description" content="Reproducible offline calibration leaderboard comparing Gramly, EcoLogits, green-ai, and Token-Energy Law against 470 audited AC wall-power and ML.ENERGY v3 GPU runs.">
<link rel="icon" type="image/svg+xml" href="./favicon.svg">
<style>
*{{box-sizing:border-box}}
body{{margin:0;font:16px/1.52 system-ui,-apple-system,sans-serif;background:#f7f6f1;color:#183a3a}}
main{{max-width:1040px;margin:auto;padding:32px 24px 60px}}
header{{padding:0 0 20px;border-bottom:2px solid #204e49}}
.eyebrow,small{{font:600 12px/1.5 system-ui;text-transform:uppercase;letter-spacing:.09em;color:#326660}}
h1,h2,h3{{font-family:Georgia,serif;font-weight:normal;line-height:1.12;margin:14px 0}}
h1{{font-size:clamp(34px,4.8vw,52px);max-width:820px;letter-spacing:-.025em}}
h2{{font-size:28px;letter-spacing:-.015em}}
p{{max-width:78ch;margin:8px 0 14px}}
section{{padding:22px 0 26px;border-bottom:1px solid #bac9c2}}
a{{color:#00675e}}
a:focus-visible,button:focus-visible,select:focus-visible{{outline:2px solid #00675e;outline-offset:2px}}
.nav-links{{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;margin-top:14px}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}
.stats>div{{border-top:2px solid #007c72;background:#fff;padding:14px 16px}}
.stats b{{display:block;font:normal 32px/1.15 Georgia,serif;color:#00665d}}
.controls{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0 16px}}
select{{min-width:0;max-width:100%;padding:8px 11px;background:#fff;color:#153b39;font:inherit;font-size:14px;border:1px solid #748984;border-radius:4px}}
.btn{{display:inline-block;padding:8px 13px;border:1px solid #204e49;background:#fff;color:#183a3a;text-decoration:none;border-radius:4px;font-size:14px;font-weight:600}}
.btn:hover{{background:#e6f0ec}}
.wrap{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px;text-align:left}}
th,td{{border-bottom:1px solid #d6deda;padding:9px 8px;font-variant-numeric:tabular-nums}}
th.num,td.num{{text-align:right}}
th{{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#355956;background:#eef3f0}}
tr.diag td{{color:#5b6d6b;font-style:italic;background:#f2f4f2}}
.pill{{display:inline-block;padding:2px 7px;border-radius:3px;font-size:11px;font-weight:700;letter-spacing:.03em;text-transform:uppercase}}
.p-oos{{background:#d8ede6;color:#0d5c54}}
.p-xfer{{background:#e3ecf5;color:#1d4e78}}
.p-ins{{background:#f2ead8;color:#6d4c16}}
.p-diag{{background:#e3e5e4;color:#475452}}
.note{{color:#4f6361;font-size:14px}}
.bar-row{{display:grid;grid-template-columns:230px 1fr 78px;gap:10px;align-items:center;margin:7px 0;font-size:13px;font-variant-numeric:tabular-nums}}
.bar-rail{{position:relative;height:16px;background:#e4ece8;border-radius:2px}}
.bar-zero{{position:absolute;left:50%;top:0;bottom:0;width:2px;background:#204e49}}
.bar-fill{{position:absolute;top:2px;bottom:2px;border-radius:2px}}
.bar-hi{{background:#b84a27}}
.bar-lo{{background:#1c7c71}}
.eq-list{{display:grid;gap:10px;margin:14px 0}}
.eq-card{{min-width:0;overflow-wrap:anywhere;background:#fff;border:1px solid #d6deda;padding:12px 14px}}
.eq-card code{{font-size:13px;word-break:break-word}}
footer{{font-size:14px;padding-top:18px;color:#425b59}}
@media(max-width:760px){{.stats{{grid-template-columns:repeat(2,1fr)}}.bar-row{{grid-template-columns:140px 1fr 64px}}main{{padding:22px 14px}}}}
</style>
</head>
<body>
<main>
<header>
  <div class="eyebrow">Gramly &nbsp; / &nbsp; Open Benchmark &nbsp; / &nbsp; v{ver}</div>
  <h1>LLM Energy Calibration Leaderboard</h1>
  <p>Head-to-head offline evaluation of Gramly and published peer estimators (EcoLogits, green-ai, Token-Energy Law) across {total} pinned measurements: 18 audited 8-GPU AC wall-power runs and 452 ML.ENERGY v3 GPU runs.</p>
  <div class="nav-links">
    <a href="./index.html">Calculator &amp; overview</a>
    <a href="./disclosure-index.html">AI Disclosure Index</a>
    <a href="./copilot.html">Copilot workload study</a>
    <a href="https://github.com/fiacrerougieux/gramly/blob/main/reports/Calibration%20leaderboard.md">Full Markdown report</a>
  </div>
  <div style="margin-top:14px">
    <a class="btn" href="https://raw.githubusercontent.com/fiacrerougieux/gramly/main/data/calibration_leaderboard.json">Download JSON results</a>
  </div>
</header>

<section aria-labelledby="sec-overview">
  <h2 id="sec-overview">Benchmark overview</h2>
  <div class="stats" id="stats"></div>
  <p class="note">Typical error is exp(mean(|log(pred/measured)|)), so halving (0.5x) and doubling (2.0x) receive the same 2.00x penalty. Diagnostic rows that use measured target throughput or latency are shaded separately from blind forecasts.</p>
</section>

<section aria-labelledby="sec-board">
  <h2 id="sec-board">Head-to-head scores</h2>
  <div class="controls">
    <label for="suite-sel">Suite:</label>
    <select id="suite-sel">
      <option value="wall_ac_18">Suite 1: Whole-Server AC Wall Power (N = 18 MLPerf runs)</option>
      <option value="mlenergy_dense_gpu">Suite 2: ML.ENERGY v3 Dense GPU-Only (N = 202 runs)</option>
      <option value="mlenergy_dense_gpu:batch_64_matched">Suite 2b: ML.ENERGY Dense at B = 64</option>
      <option value="mlenergy_dense_gpu:h100_in_sample">Suite 2c: ML.ENERGY Dense H100 (in-sample for Gramly)</option>
      <option value="mlenergy_dense_gpu:b200_cross_chip">Suite 2d: ML.ENERGY Dense B200 (cross-chip scaling)</option>
      <option value="mlenergy_moe_gpu">Suite 3: ML.ENERGY v3 MoE GPU-Only (N = 250 runs)</option>
      <option value="mlenergy_moe_gpu:batch_64_matched">Suite 3b: ML.ENERGY MoE at B = 64</option>
      <option value="mlenergy_moe_gpu:h100_moe">Suite 3c: ML.ENERGY MoE H100</option>
      <option value="mlenergy_moe_gpu:b200_moe">Suite 3d: ML.ENERGY MoE B200</option>
    </select>
  </div>
  <p id="suite-desc" class="note"></p>
  <div class="wrap" id="board-table" aria-live="polite"></div>
</section>

<section aria-labelledby="sec-wall-chart">
  <h2 id="sec-wall-chart">Per-run log-ratio profile (18 AC wall-power runs)</h2>
  <div class="controls">
    <label for="method-sel">Method:</label>
    <select id="method-sel"></select>
  </div>
  <div id="wall-bars" aria-live="polite"></div>
  <p class="note">Center line is exact agreement (1.0x). Bars extending right overestimate measured AC J/token (terracotta); bars extending left underestimate (teal). Axis spans 0.1x to 10x on a log scale.</p>
</section>

<section aria-labelledby="sec-methods">
  <h2 id="sec-methods">Equations &amp; boundaries</h2>
  <div class="eq-list" id="eq-list"></div>
</section>

<footer>
  <a href="./index.html">Gramly calculator</a> · <a href="./disclosure-index.html">AI Disclosure Index</a> · <a href="https://github.com/fiacrerougieux/gramly/blob/main/DATA_LICENSES.md">Data licences</a><br>
  Reproducible offline build generated by <code>scripts/calibration_leaderboard.py</code>. No external scripts or network calls.
</footer>
</main>
<script>
const DATA = {embedded};
const el = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));

const wall = DATA.suites.wall_ac_18;
const dense = DATA.suites.mlenergy_dense_gpu;
const moe = DATA.suites.mlenergy_moe_gpu;
const bestWall = wall.leaderboard.find(r => r.category !== 'diagnostic');
const bestDense = dense.leaderboard.find(r => r.category !== 'diagnostic');

el('stats').innerHTML = [
  [DATA._meta.total_measured_runs, 'Pinned measured runs (AC wall + GPU)'],
  [bestWall.typical_error_x.toFixed(2) + 'x', 'Best blind forecast on 18 AC wall runs (' + bestWall.name.split(' (')[0] + ')'],
  [bestDense.typical_error_x.toFixed(2) + 'x', 'Best on 202 dense GPU runs (' + bestDense.name.split(' (')[0] + ')'],
  [moe.n_rows, 'Measured MoE GPU runs across 8 families'],
].map(([v, l]) => '<div><b>' + esc(v) + '</b><span>' + esc(l) + '</span></div>').join('');

function statusPill(status) {{
  const s = status.toLowerCase();
  const cls = s.includes('diagnostic') ? 'p-diag' : s.includes('transfer') ? 'p-xfer' : s.includes('in-sample') || s.includes('calibrated') ? 'p-ins' : 'p-oos';
  return '<span class="pill ' + cls + '">' + esc(status) + '</span>';
}}

function renderSuite() {{
  const val = el('suite-sel').value;
  const [sid, sliceKey] = val.split(':');
  const suite = DATA.suites[sid];
  const rows = sliceKey ? suite.slices[sliceKey].leaderboard : suite.leaderboard;
  const showBand = sid === 'wall_ac_18';
  el('suite-desc').textContent = (sliceKey ? suite.slices[sliceKey].label + ' (' + suite.slices[sliceKey].n_rows + ' rows). ' : '') + suite.description;
  const head = ['Method', 'Status', 'Typical error', 'Median error', 'Geom. bias', 'Within 2x', 'Worst', 'Underest.'];
  if (showBand) head.push('In band');
  const body = rows.map(r => {{
    const cls = r.category === 'diagnostic' ? ' class="diag"' : '';
    let tds = '<td><b>' + esc(r.name) + '</b></td>' +
      '<td>' + statusPill(r.calibration_status) + '</td>' +
      '<td class="num"><b>' + r.typical_error_x.toFixed(3) + 'x</b></td>' +
      '<td class="num">' + r.median_error_x.toFixed(3) + 'x</td>' +
      '<td class="num">' + r.geometric_bias.toFixed(3) + 'x</td>' +
      '<td class="num">' + r.within_2x + '/' + r.n + ' (' + r.within_2x_pct.toFixed(0) + '%)</td>' +
      '<td class="num">' + r.worst_error_x.toFixed(2) + 'x</td>' +
      '<td class="num">' + r.underestimates + '/' + r.n + '</td>';
    if (showBand) tds += '<td class="num">' + (r.in_band !== null ? r.in_band + '/' + r.n : 'n/a') + '</td>';
    return '<tr' + cls + '>' + tds + '</tr>';
  }}).join('');
  el('board-table').innerHTML = '<table><thead><tr>' +
    head.map((h, i) => '<th scope="col"' + (i >= 2 ? ' class="num"' : '') + '>' + esc(h) + '</th>').join('') +
    '</tr></thead><tbody>' + body + '</tbody></table>';
}}

// Populate wall method selector
wall.leaderboard.forEach(r => {{
  const opt = document.createElement('option');
  opt.value = r.method_id;
  opt.textContent = r.name + ' (typical ' + r.typical_error_x.toFixed(2) + 'x)';
  el('method-sel').appendChild(opt);
}});

function renderWallBars() {{
  const mid = el('method-sel').value;
  el('wall-bars').innerHTML = wall.rows.map(row => {{
    const ratio = row.predictions[mid] / row.measured_j;
    const log10 = Math.max(-1.0, Math.min(1.0, Math.log10(ratio)));
    const pct = Math.abs(log10) * 50;
    const left = log10 >= 0 ? 50 : 50 - pct;
    const cls = log10 >= 0 ? 'bar-hi' : 'bar-lo';
    return '<div class="bar-row"><span><code>' + esc(row.id) + '</code></span>' +
      '<div class="bar-rail"><div class="bar-zero"></div><div class="bar-fill ' + cls + '" style="left:' + left.toFixed(1) + '%;width:' + Math.max(pct, 0.8).toFixed(1) + '%"></div></div>' +
      '<b style="text-align:right">' + ratio.toFixed(2) + 'x</b></div>';
  }}).join('');
}}

// Equations list across all suites (deduplicated)
const seen = new Map();
[wall.leaderboard, dense.leaderboard, moe.leaderboard].flat().forEach(r => {{
  if (!seen.has(r.method_id)) seen.set(r.method_id, r);
}});
el('eq-list').innerHTML = Array.from(seen.values()).map(r =>
  '<div class="eq-card"><b>' + esc(r.name) + '</b> ' + statusPill(r.calibration_status) +
  '<div style="margin:6px 0"><code>' + esc(r.equation) + '</code></div>' +
  '<div class="note">Basis: ' + esc(r.basis) + ' · Source: ' + esc(r.citation) + '</div></div>'
).join('');

el('suite-sel').addEventListener('change', renderSuite);
el('method-sel').addEventListener('change', renderWallBars);
renderSuite();
renderWallBars();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or check the Open LLM Energy Calibration Leaderboard.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if generated files are stale.")
    args = ap.parse_args(argv)

    board = build_leaderboard()
    rendered = {
        OUT_JSON: json.dumps(board, indent=2, ensure_ascii=False) + "\n",
        OUT_REPORT: render_markdown(board),
        OUT_HTML: render_html(board),
    }

    if args.check:
        stale = [
            str(path.relative_to(ROOT))
            for path, expected in rendered.items()
            if not path.exists() or path.read_text(encoding="utf-8") != expected
        ]
        if stale:
            print(
                "Stale calibration leaderboard artifacts: " + ", ".join(stale)
                + ". Run: python3 scripts/no_network.py -- python3 scripts/calibration_leaderboard.py",
                file=sys.stderr,
            )
            return 1
        print(f"Calibration leaderboard verified OK ({board['_meta']['total_measured_runs']} measured runs).")
        return 0

    for path, content in rendered.items():
        path.write_text(content, encoding="utf-8")
    print(f"Wrote calibration leaderboard ({board['_meta']['total_measured_runs']} measured runs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
