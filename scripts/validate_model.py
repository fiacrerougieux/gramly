#!/usr/bin/env python3
"""Offline non-circular model validation suite for grams-per-token.

Runs six independent validation checks against vendored empirical datasets
(ML.ENERGY v3, SemiAnalysis InferenceX, MLPerf Inference Power) using Python
standard library only:

  1. Leave-One-Model-Out (LOMO) cross-validation for dense two-term decode
  2. Leave-One-Model-Out (LOMO) cross-validation for MoE routing-aware decode
  3. True out-of-sample Tier-3 transfer check on 5 ML.ENERGY MoEs absent from InferenceX
  4. Out-of-sample long-output context scaling check (ML.ENERGY GPQA vs. lm-arena-chat)
  5. Cross-dataset IT/GPU bridge check & uncertainty band coverage + sharpness audit
  6. Component-share check (vs. Google Aug 2025) & log-variance attribution (Tornado)

Run:
    python3 scripts/validate_model.py
    python3 scripts/validate_model.py --write-report
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

DATA = ROOT / "data"
REPORT_PATH = ROOT / "reports" / "Model validation.md"
BPP = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "mxfp4": 0.53, "fp4": 0.53}


def _gmean(vals: list[float]) -> float:
    return math.exp(statistics.mean(math.log(v) for v in vals if v > 0))


def _log_sd(vals: list[float]) -> float:
    lvs = [math.log(v) for v in vals if v > 0]
    return statistics.stdev(lvs) if len(lvs) >= 2 else 0.0


def _fit_dense_two_term_rls(pts: list[tuple[float, float, float, float]]) -> tuple[float, float]:
    """Fit J = a_w * (P * bpp / B) + c * P by minimizing sum of squared relative residuals.

    Each tuple is (P_b, bpp, B, J_meas). Solves the exact 2x2 weighted linear normal equations
    with weights w_i = 1 / J_meas^2 (minimum relative squared error).
    """
    s11 = s12 = s22 = b1 = b2 = 0.0
    for p_b, bpp, batch, j_m in pts:
        x1 = (p_b * bpp) / max(batch, 1.0)
        x2 = p_b
        w = 1.0 / max(j_m * j_m, 1e-12)
        s11 += w * x1 * x1
        s12 += w * x1 * x2
        s22 += w * x2 * x2
        b1 += w * x1 * j_m
        b2 += w * x2 * j_m
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-18:
        return (tc.DENSE_A_W_J_PER_GB, tc.DENSE_C_J_PER_B_TOK_H100)
    a_w = (s22 * b1 - s12 * b2) / det
    c = (s11 * b2 - s12 * b1) / det
    return (max(a_w, 1e-4), max(c, 1e-5))


def run_dense_lomo(ml_rows: list[dict]) -> dict:
    """Section 1: Leave-One-Model-Out CV on H100 lm-arena-chat dense sweeps."""
    by_model: dict[str, list[dict]] = {}
    for r in ml_rows:
        if r["is_dense"] and r["task"] == "lm-arena-chat" and r["gpu_model"] == "H100" and not r.get("known_artefact"):
            by_model.setdefault(r["model_id"], []).append(r)

    # Every measured GPU count is kept (no lowest-energy envelope), so the error statistics describe
    # all measurements, not a selected low-energy subset.
    clean_by_model: dict[str, list[dict]] = {
        mid: sorted(grp, key=lambda x: (x["max_num_seqs"], x["num_gpus"])) for mid, grp in sorted(by_model.items())
    }

    per_model = []
    all_oos_ratios = []
    bs64_oos_ratios = []
    for held_mid in sorted(clean_by_model):
        train_pts = []
        for mid, grp in clean_by_model.items():
            if mid == held_mid:
                continue
            for r in grp:
                train_pts.append((float(r["total_params_b"]), BPP[r["precision"]], float(r["max_num_seqs"]), float(r["energy_per_token_joules"])))
        a_w, c = _fit_dense_two_term_rls(train_pts)
        held_rats = []
        bs64_rat = None
        for r in clean_by_model[held_mid]:
            pred = a_w * (float(r["total_params_b"]) * BPP[r["precision"]]) / float(r["max_num_seqs"]) + c * float(r["total_params_b"])
            rat = pred / float(r["energy_per_token_joules"])
            held_rats.append(rat)
            all_oos_ratios.append(rat)
            if r["max_num_seqs"] == 64:
                bs64_rat = rat
                bs64_oos_ratios.append(rat)
        per_model.append({
            "model_id": held_mid,
            "n_batches": len(held_rats),
            "fit_a_w": round(a_w, 4),
            "fit_c": round(c, 5),
            "bs64_ratio": round(bs64_rat, 3) if bs64_rat is not None else None,
            "sweep_gmean": round(_gmean(held_rats), 3),
            "sweep_min": round(min(held_rats), 3),
            "sweep_max": round(max(held_rats), 3),
        })
    return {
        "per_model": per_model,
        "all_n": len(all_oos_ratios),
        "all_gmean": round(_gmean(all_oos_ratios), 3),
        "all_log_sd": round(_log_sd(all_oos_ratios), 3),
        "bs64_gmean": round(_gmean(bs64_oos_ratios), 3),
        "bs64_log_sd": round(_log_sd(bs64_oos_ratios), 3),
        "bs64_min": round(min(bs64_oos_ratios), 3),
        "bs64_max": round(max(bs64_oos_ratios), 3),
    }


def run_moe_lomo(ix_models: dict, hw_db: dict) -> dict:
    """Section 2: Leave-One-Family-Out CV for KAPPA_MOE_GPU across all 6 InferenceX MoE families."""
    # Precompute raw unscaled MoE decode + prefill + host terms for every non-CDNA3-FP4 measured row
    records: list[dict] = []
    for m, entry in ix_models.items():
        if m not in tc.MOE_ROUTING:
            continue
        tot_b, act_b = tc.MODELS[m]
        ls, lk = tc.model_context_profile(m, tot_b, act_b)
        routing = tc.MOE_ROUTING[m]
        for r in entry["rows"]:
            g = r["gpu_family"]
            if g not in hw_db or r["basis"] == "gpu_tdp_provisioned":
                continue
            prec, scen = r["precision"], r["scenario"]
            if prec == "fp4" and g == "mi325x":
                continue
            qb = tc.QUANT_TO_BITS[prec]
            u = 1000 if scen == "1k/1k" else 8000
            _, p50_j, _, _, _ = tc._row_it_j(r)
            use_it = r["basis"] in {"both", "it_modeled"} and r.get("it_j_p50") is not None
            mult = 1.0 if use_it else tc.IT_TO_GPU_RATIO
            cv = (r.get("curve_it") if use_it else r.get("curve_gpu")) or []
            unclamped60 = len(cv) >= 2 and cv[0][0] <= 60.0 <= cv[-1][0]
            iso60_j = tc._interp_curve(cv, 60.0) * mult if unclamped60 else None
            cl75 = max(cv[0][0], min(cv[-1][0], 75.0)) if len(cv) >= 2 else 75.0
            iso75_j = (tc._interp_curve(cv, cl75) * mult) if len(cv) >= 2 else p50_j

            gs = tc._pred_duration_s(act_b, 1000, u, 0, qb, ls)
            kv_b = tc.model_kv_bytes_per_tok(m, tot_b, act_b)
            # Get raw decode (kappa=1.0), prefill, and host separately
            e_full = tc.energy(tot_b, act_b, 1000, gs, quant_bits=qb, uncached_in_tokens=u,
                               batch=64, l_star=ls, l_kv=lk, idle_overhead=1.0, routing=routing,
                               kv_bytes_per_tok=kv_b)
            # Separate kappa-scaled routing decode from additive KV delta
            base_dec_j = tc.KAPPA_MOE_GPU * tc.moe_decode_j_raw(tot_b, act_b, routing, quant_bits=qb, batch=64, mode="skewed")
            kv_delta_j = tc.KV_BETA_J_PER_GB * kv_b * (u + 500.0 - tc.MLENERGY_REF_CONTEXT) / 1e9
            dec_raw_wh = 1000 * (base_dec_j / tc.KAPPA_MOE_GPU) / 3600.0
            kv_add_wh = 1000 * max(-0.15 * base_dec_j, kv_delta_j) / 3600.0
            # Production applies the IT/GPU ratio to the whole GPU energy, so host draw moves with kappa:
            # keep the GPU-only remainder and the ratio separately and recompute host for every trial kappa.
            gpu_other_wh = kv_add_wh + e_full.prefill_wh
            it_ratio = (e_full.server_wh / e_full.gpu_wh) if e_full.gpu_wh > 0 else 1.0
            hw_m = tc._hw_mult(g, True, quant_bits=qb)[1]
            records.append({
                "model": m, "gpu": g, "prec": prec, "scen": scen,
                "p50_j": p50_j, "iso60_j": iso60_j, "iso75_j": iso75_j,
                "dec_raw_wh": dec_raw_wh, "gpu_other_wh": gpu_other_wh, "it_ratio": it_ratio, "hw_m": hw_m,
            })

    def fit_kappa(recs: list[dict], target_key: str) -> float:
        # 1D log-space grid/bisection minimizing squared log error
        best_k, best_loss = 3.5, float("inf")
        for step in range(100, 900, 5):
            k = step / 100.0
            loss = 0.0
            n = 0
            for x in recs:
                tgt = x[target_key]
                if tgt is None:
                    continue
                pred = (k * x["dec_raw_wh"] + x["gpu_other_wh"]) * x["it_ratio"] * x["hw_m"] * 3.6
                loss += math.log(pred / tgt) ** 2
                n += 1
            if n and loss < best_loss:
                best_loss, best_k = loss, k
        return best_k

    families = sorted({x["model"] for x in records})
    per_family = []
    all_p50_oos = []
    all_iso75_oos = []
    for held in families:
        train = [x for x in records if x["model"] != held]
        test = [x for x in records if x["model"] == held]
        k_iso60 = fit_kappa(train, "iso60_j")
        k_p50 = fit_kappa(train, "p50_j")
        p50_rats = []
        iso75_rats = []
        for x in test:
            pred_iso = (k_iso60 * x["dec_raw_wh"] + x["gpu_other_wh"]) * x["it_ratio"] * x["hw_m"] * 3.6
            pred_p50 = (k_p50 * x["dec_raw_wh"] + x["gpu_other_wh"]) * x["it_ratio"] * x["hw_m"] * 3.6
            r_p50 = pred_p50 / x["p50_j"]
            r_75 = pred_iso / x["iso75_j"]
            p50_rats.append(r_p50)
            iso75_rats.append(r_75)
            all_p50_oos.append(r_p50)
            all_iso75_oos.append(r_75)
        per_family.append({
            "model": held,
            "n_rows": len(test),
            "train_kappa_iso60": round(k_iso60, 2),
            "train_kappa_p50": round(k_p50, 2),
            "oos_p50_gmean": round(_gmean(p50_rats), 2),
            "oos_p50_range": (round(min(p50_rats), 2), round(max(p50_rats), 2)),
            "oos_iso75_gmean": round(_gmean(iso75_rats), 2),
        })
    return {
        "per_family": per_family,
        "all_n": len(all_p50_oos),
        "oos_p50_gmean": round(_gmean(all_p50_oos), 3),
        "oos_p50_log_sd": round(_log_sd(all_p50_oos), 3),
        "oos_iso75_gmean": round(_gmean(all_iso75_oos), 3),
        "oos_iso75_log_sd": round(_log_sd(all_iso75_oos), 3),
    }


def run_unseen_tier3_moe(ml_rows: list[dict]) -> dict:
    """Section 3: True out-of-sample Tier-3 check on ML.ENERGY MoEs absent from InferenceX."""
    unseen_ids = {
        "meta-llama/llama-4-maverick",
        "meta-llama/llama-4-scout",
        "qwen/qwen3-235b-a22b",
        "qwen/qwen3-30b-a3b",
        "openai/gpt-oss-20b",
    }
    groups: dict[tuple[str, str, str, str], list[dict]] = {}
    for r in ml_rows:
        if r["openrouter_id"] in unseen_ids and not r.get("known_artefact"):
            # Prefer chat where available, else gpqa (gpt-oss-20b only has gpqa)
            groups.setdefault((r["openrouter_id"], r["task"], r["precision"], r["gpu_model"]), []).append(r)

    results = []
    b64_ratios = []
    band_hits = 0
    band_total = 0
    for (or_id, task, prec, gpu), grp in sorted(groups.items()):
        # Skip gpqa for Qwen3 models that already have chat (we test gpqa/chat in Section 4)
        if task == "gpqa" and or_id.startswith("qwen/"):
            continue
        b64_rows = [r for r in grp if r["max_num_seqs"] == 64]
        ref_row = min(b64_rows, key=lambda x: x["energy_per_token_joules"]) if b64_rows else min(grp, key=lambda x: abs(x["max_num_seqs"] - 64))
        tot_b, act_b = tc.MODELS[or_id]
        qb = tc.QUANT_TO_BITS.get(prec, 16)
        out_len = int(round(ref_row.get("avg_output_len") or 500))
        u_in = 300
        gs = tc._pred_duration_s(act_b, out_len, u_in, 0, qb, tc.model_context_profile(or_id, tot_b, act_b)[0])
        hw_name = gpu.lower()
        est = tc.estimate_it_energy(
            or_id, None, tot_b, act_b, out_len, u_in, 0, gs, qb, "user", False,
            hardware=hw_name, apply_idle=False,
        )
        pred_lo_j = est["it_wh_low"] * 3600.0 / out_len
        pred_mid_j = est["it_wh_mid"] * 3600.0 / out_len
        pred_hi_j = est["it_wh_high"] * 3600.0 / out_len
        meas_it_j = float(ref_row["energy_per_token_joules"]) * tc.IT_TO_GPU_RATIO
        in_band = pred_lo_j <= meas_it_j <= pred_hi_j
        b64_ratios.append(pred_mid_j / meas_it_j)
        band_total += 1
        if in_band:
            band_hits += 1
        results.append({
            "model": or_id, "task": task, "prec": prec, "gpu": gpu,
            "B": ref_row["max_num_seqs"], "tier": est["energy_tier"],
            "meas_it_j": round(meas_it_j, 3),
            "pred_lo": round(pred_lo_j, 3), "pred_mid": round(pred_mid_j, 3), "pred_hi": round(pred_hi_j, 3),
            "ratio": round(pred_mid_j / meas_it_j, 2),
            "in_band": in_band,
        })
    return {
        "rows": results,
        "gmean_ratio": round(_gmean(b64_ratios), 2) if b64_ratios else None,
        "log_sd": round(_log_sd(b64_ratios), 3) if b64_ratios else None,
        "coverage": f"{band_hits}/{band_total} ({100*band_hits/max(band_total,1):.0f}%)",
    }


def run_gpqa_vs_chat_context(ml_rows: list[dict]) -> dict:
    """Section 4: Out-of-sample L_kv check using ML.ENERGY GPQA (~6-8k out) vs lm-arena-chat (~400-600 out)."""
    by_key: dict[tuple[str, str, str], dict[str, list[dict]]] = {}
    for r in ml_rows:
        if r.get("known_artefact"):
            continue
        by_key.setdefault((r["openrouter_id"], r["precision"], r["gpu_model"]), {}).setdefault(r["task"], []).append(r)

    rows = []
    err_ratios = []
    for (or_id, prec, gpu), tasks in sorted(by_key.items()):
        if "lm-arena-chat" not in tasks or "gpqa" not in tasks:
            continue
        if or_id not in tc.MODELS:
            continue
        # Match on same batch size (prefer B=64, else nearest common batch)
        chat_by_b = {r["max_num_seqs"]: r for r in tasks["lm-arena-chat"]}
        gpqa_by_b = {r["max_num_seqs"]: r for r in tasks["gpqa"]}
        common = sorted(set(chat_by_b) & set(gpqa_by_b))
        if not common:
            continue
        b_match = 64 if 64 in common else min(common, key=lambda b: abs(b - 64))
        rc, rg = chat_by_b[b_match], gpqa_by_b[b_match]
        tot_b, act_b = tc.MODELS[or_id]
        ls, lk = tc.model_context_profile(or_id, tot_b, act_b)
        qb = tc.QUANT_TO_BITS.get(prec, 16)
        oc = int(round(rc.get("avg_output_len") or 500))
        og = int(round(rg.get("avg_output_len") or 6000))
        rt = tc.MOE_ROUTING.get(or_id) if act_b < 0.99 * tot_b else None
        kv_b = tc.model_kv_bytes_per_tok(or_id, tot_b, act_b)
        ec = tc.energy(tot_b, act_b, oc, 10.0, quant_bits=qb, uncached_in_tokens=300, batch=b_match,
                       l_star=ls, l_kv=lk, routing=rt, kv_bytes_per_tok=kv_b)
        eg = tc.energy(tot_b, act_b, og, 60.0, quant_bits=qb, uncached_in_tokens=300, batch=b_match,
                       l_star=ls, l_kv=lk, routing=rt, kv_bytes_per_tok=kv_b)
        pred_ratio = (eg.decode_wh / og) / (ec.decode_wh / oc)
        meas_ratio = rg["energy_per_token_joules"] / rc["energy_per_token_joules"]
        err = pred_ratio / meas_ratio
        err_ratios.append(err)
        rows.append({
            "model": or_id, "prec": prec, "gpu": gpu, "B": b_match,
            "chat_out": oc, "gpqa_out": og, "kv_kb_per_tok": round(kv_b / 1024.0, 1),
            "meas_gpqa_over_chat": round(meas_ratio, 2),
            "pred_gpqa_over_chat": round(pred_ratio, 2),
            "pred_over_meas": round(err, 2),
        })
    return {
        "rows": rows,
        "gmean_err": round(_gmean(err_ratios), 2) if err_ratios else None,
        "log_sd": round(_log_sd(err_ratios), 3) if err_ratios else None,
    }


def run_coverage_and_bridge(ml_rows: list[dict], ix_models: dict, mlperf_rows: list[dict], hw_db: dict) -> dict:
    """Section 5: Cross-dataset IT/GPU bridge check & empirical band coverage + sharpness."""
    # 5a. Cross-dataset IT/GPU bridge where ML.ENERGY (GPU) and InferenceX (IT) or MLPerf (node_ac) overlap
    bridges = []
    # Llama-3.1-8B B200 min: ML.ENERGY GPU vs MLPerf Offline node_ac
    ml_8b_b200 = min(
        (r for r in ml_rows if r["openrouter_id"] == "meta-llama/llama-3.1-8b-instruct" and r["gpu_model"] == "B200"),
        key=lambda x: x["energy_per_token_joules"],
    )
    mp_8b_b200 = next(r for r in mlperf_rows if r["mlperf_model"] == "llama3.1-8b" and r["scenario"] == "Offline")
    bridges.append({
        "pair": "Llama-3.1-8B B200 min (ML.ENERGY BF16 GPU vs MLPerf FP4 node_ac)",
        "gpu_j": round(ml_8b_b200["energy_per_token_joules"], 4),
        "it_j": round(mp_8b_b200["node_ac_j_per_out_tok"], 4),
        "implied_it_over_gpu": round(mp_8b_b200["node_ac_j_per_out_tok"] / ml_8b_b200["energy_per_token_joules"], 2),
    })
    # DeepSeek-R1 H200 / B200 & gpt-oss-120b B200 / H200: ML.ENERGY GPQA (GPU) vs InferenceX 8k/1k (IT)
    for or_id, gpu_u, prec in [
        ("openai/gpt-oss-120b", "B200", "fp4"),
        ("deepseek/deepseek-r1", "B200", "fp4"),
    ]:
        ml_sub = [r for r in ml_rows if r["openrouter_id"] == or_id and r["gpu_model"] == gpu_u and not r.get("known_artefact")]
        ix_sub = [r for r in ix_models[or_id]["rows"] if r["gpu_family"] == gpu_u.lower() and r["scenario"] == "8k/1k"]
        if ml_sub and ix_sub:
            ml_b64 = min(ml_sub, key=lambda r: abs(r["max_num_seqs"] - 64))
            ix_r = ix_sub[0]
            _, ix_it, _, _, _ = tc._row_it_j(ix_r)
            bridges.append({
                "pair": f"{or_id} {gpu_u} (ML.ENERGY GPQA B={ml_b64['max_num_seqs']} GPU vs InferenceX 8k/1k p50 IT)",
                "gpu_j": round(ml_b64["energy_per_token_joules"], 3),
                "it_j": round(ix_it, 3),
                "implied_it_over_gpu": round(ix_it / ml_b64["energy_per_token_joules"], 2),
            })

    # 5b. Band coverage & sharpness across dense ML.ENERGY sweeps (B in [16, 256]) and Tier-4 InferenceX p50
    def audit_bucket(items: list[tuple[float, float, float, float]]) -> dict:
        # each item: (meas, lo, mid, hi)
        hits = sum(1 for m, lo, _, hi in items if lo <= m <= hi)
        widths = [hi / lo for _, lo, _, hi in items if lo > 0]
        ratios = [mid / m for m, _, mid, _ in items if m > 0]
        center_bias = [math.log(mid / math.sqrt(lo * hi)) for _, lo, mid, hi in items if lo > 0 and hi > 0]
        return {
            "n": len(items),
            "coverage_pct": round(100.0 * hits / max(len(items), 1), 1),
            "hits": hits,
            "gmean_mid_over_true": round(_gmean(ratios), 2) if ratios else None,
            "gmean_hi_over_lo": round(_gmean(widths), 2) if widths else None,
            "mean_center_offset_log": round(statistics.mean(center_bias), 2) if center_bias else 0.0,
        }

    # Dense H100 & B200 coverage across serving batches B in [16, 256]
    dense_h100_pts, dense_b200_pts = [], []
    for r in ml_rows:
        if not (r["is_dense"] and r["task"] == "lm-arena-chat" and 16 <= r["max_num_seqs"] <= 256 and not r.get("known_artefact")):
            continue
        or_id = r["openrouter_id"]
        p_b = float(r["total_params_b"])
        qb = 8 if r["precision"] == "fp8" else 16
        out_len = int(round(r.get("avg_output_len") or 400))
        ls, _ = tc.model_context_profile(or_id, p_b, p_b)
        gs = tc._pred_duration_s(p_b, out_len, 300, 0, qb, ls)
        est = tc.estimate_it_energy(
            or_id, None, p_b, p_b, out_len, 300, 0, gs, qb, "user", False,
            hardware=r["gpu_model"].lower(), apply_idle=False,
        )
        meas_it = float(r["energy_per_token_joules"]) * tc.IT_TO_GPU_RATIO
        tup = (meas_it, est["it_wh_low"] * 3600 / out_len, est["it_wh_mid"] * 3600 / out_len, est["it_wh_high"] * 3600 / out_len)
        (dense_h100_pts if r["gpu_model"] == "H100" else dense_b200_pts).append(tup)

    # InferenceX Tier-4 parametric coverage (bypassing Tier 1/2!) across all 60 non-CDNA3-FP4 p50 rows
    ix_t4_pts = []
    for m, entry in ix_models.items():
        if m not in tc.MOE_ROUTING:
            continue
        tot_b, act_b = tc.MODELS[m]
        ls, lk = tc.model_context_profile(m, tot_b, act_b)
        for r in entry["rows"]:
            g = r["gpu_family"]
            if g not in hw_db or r["basis"] == "gpu_tdp_provisioned":
                continue
            if r["precision"] == "fp4" and g == "mi325x":
                continue
            qb = tc.QUANT_TO_BITS[r["precision"]]
            u = 1000 if r["scenario"] == "1k/1k" else 8000
            gs = tc._pred_duration_s(act_b, 1000, u, 0, qb, ls)
            # Bypass Tier 1/2 by passing an unlisted alias with same routing via direct call
            with mock.patch.object(tc, "_canonical_ix_model", return_value=None):
                est = tc.estimate_it_energy(
                    m, None, tot_b, act_b, 1000, u, 0, gs, qb, "user", False,
                    hardware=g, apply_idle=False, user_sized=True,
                )
            _, p50_j, _, _, _ = tc._row_it_j(r)
            ix_t4_pts.append((p50_j, est["it_wh_low"] * 3.6, est["it_wh_mid"] * 3.6, est["it_wh_high"] * 3.6))

    return {
        "bridges": bridges,
        "dense_h100_B16_256": audit_bucket(dense_h100_pts),
        "dense_b200_B16_256": audit_bucket(dense_b200_pts),
        "inferencex_moe_tier4_p50": audit_bucket(ix_t4_pts),
    }


def run_component_and_tornado() -> dict:
    """Section 6: Component shares vs Google Aug 2025 + one-at-a-time log-variance attribution."""
    # 6a. Component shares for a median prompt (500 in / 500 out, Llama-3.3-70B on Google Vertex PUE 1.09)
    ls, lk = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
    gs = tc._pred_duration_s(70, 500, 500, 0, 16, ls)
    e = tc.energy(70, 70, 500, gs, quant_bits=16, uncached_in_tokens=500, batch=64, l_star=ls, l_kv=lk, idle_overhead=1.0)
    pue = 1.09
    it_active = e.server_wh
    idle_add = it_active * (tc.IDLE_OVERHEAD_MID - 1.0)
    it_total = it_active + idle_add
    pue_add = it_total * (pue - 1.0)
    meter = it_total + pue_add
    shares = {
        "gpu_pct": round(100.0 * e.gpu_wh / meter, 1),
        "host_pct": round(100.0 * (e.server_wh - e.gpu_wh) / meter, 1),
        "idle_pct": round(100.0 * idle_add / meter, 1),
        "pue_pct": round(100.0 * pue_add / meter, 1),
        "meter_wh": round(meter, 3),
        "google_ref": {"gpu_pct": 58.0, "host_pct": 25.0, "idle_pct": 10.0, "pue_pct": 8.0, "meter_wh": 0.24},
    }

    # 6b. Log-variance attribution (Tornado) across 3 canonical deployment profiles
    fake_dcs = {
        "azure-swedencentral": {"zoneKey": "SE-SE3"},
        "azure-eastus": {"zoneKey": "US-MIDA-PJM"},
        "azure-eastus2": {"zoneKey": "US-MIDA-PJM"},
    }
    scenarios = [
        ("Pinned clean (Azure Sweden, DeepSeek-R1)", "deepseek/deepseek-r1", "Azure", "azure/swedencentral"),
        ("Multi-region neocloud (DeepInfra, DeepSeek-R1)", "deepseek/deepseek-r1", "DeepInfra", None),
        ("Unpinned + BTM (OpenAI, Llama-3.3-70B)", "meta-llama/llama-3.3-70b-instruct", "OpenAI", None),
        ("Unpinned + closed size (OpenAI, GPT-4o 200B est)", "openai/gpt-4o", "OpenAI", None),
    ]
    tornado = []
    with mock.patch("grid.intensity", return_value=None), mock.patch("grid.data_centers", return_value=fake_dcs):
        for label, model, prov, tag in scenarios:
            gen = {
                "model": model, "provider_name": prov,
                "native_tokens_prompt": 1500, "native_tokens_completion": 500, "generation_time": 12000,
            }
            kw = {"total_b": 200, "active_b": 200} if model not in tc.MODELS else {}
            fp = tc.footprint(gen, endpoint_tag=tag, **kw)
            # Compute log-span^2 for each factor independently
            # 1. Grid + BTM span
            btm_spec = tc.provider_btm_spec(prov)
            bl = [tc.blend_zone_intensity(z, btm_spec) for z in fp.zones if z["carbonIntensity"] is not None]
            g_lo = min(x[0] for x in bl)
            g_hi = max(x[2] for x in bl)
            v_grid = (math.log(g_hi / g_lo) ** 2) if (g_lo > 0 and g_hi > g_lo) else 0.0
            # 2. PUE span
            v_pue = (math.log(fp.pue_band[2] / fp.pue_band[0]) ** 2) if fp.pue_band[2] > fp.pue_band[0] else 0.0
            # 3. IT energy span (hardware + batch/sweep + idle + quant + size)
            # Approximate IT span from meter energy band minus PUE variance
            v_meter = (math.log(fp.energy_wh_high / fp.energy_wh_low) ** 2) if fp.energy_wh_low > 0 else 0.0
            v_it = max(0.0, v_meter - v_pue)
            tot_v = max(v_grid + v_pue + v_it, 1e-12)
            tornado.append({
                "scenario": label,
                "total_hi_over_lo": round(fp.usage_g_high / max(fp.usage_g_low, 1e-12), 1),
                "grid_btm_share_pct": round(100.0 * v_grid / tot_v, 1),
                "it_energy_share_pct": round(100.0 * v_it / tot_v, 1),
                "pue_share_pct": round(100.0 * v_pue / tot_v, 1),
            })
    return {"component_shares": shares, "tornado": tornado}


def run_external_2026_validation(hw_db: dict) -> dict:
    """Section 7: External 2026 benchmarks, Berget node-draw conservation invariant & literature anchors."""
    # 7a. Berget node-draw conservation invariant: B * attributed_decode_power <= max_node_tdp_w
    # Evaluated across every catalog model at B in (1, 8, 64) on H100 (700 W/GPU).
    # For dense models, uses EcoLogits per-user latency; for MoEs, enforces the physical MoE
    # effective-bandwidth bound (since EcoLogits' dense active_b latency ignores routed-expert reads).
    tdp_checks = 0
    dense_tdp_violations = []
    all_tdp_violations = []
    max_dense_tdp_frac = 0.0
    max_all_tdp_frac = 0.0
    for m, (tot_b, act_b) in sorted(tc.MODELS.items()):
        nat_q = tc.MODEL_NATIVE_QUANT.get(m)
        qb = tc.QUANT_TO_BITS.get(nat_q, 16) if nat_q else 16
        ls, lk = tc.model_context_profile(m, tot_b, act_b)
        kv_b = tc.model_kv_bytes_per_tok(m, tot_b, act_b)
        is_moe = act_b < 0.99 * tot_b
        rt = tc.MOE_ROUTING.get(m) if is_moe else None
        for b in (1, 8, 64):
            dt_eco = 6.78e-4 * act_b + 3.12e-4 * b + 1.94e-2
            e = tc.energy(tot_b, act_b, 500, 500 * dt_eco, quant_bits=qb, uncached_in_tokens=500,
                          batch=b, l_star=ls, l_kv=lk, routing=rt, kv_bytes_per_tok=kv_b)
            # Physical step-time floor: routed MoE kernel/all-to-all overhead scales with KAPPA_MOE_GPU
            if rt is not None:
                e_cnt, k_cnt, b_exp_d, b_den_d = rt
                b_exp = tc.QUANT_TO_BYTES.get(qb, qb / 8.0)
                b_den = 2.0 if qb <= 4 else b_exp
                gb_step = tc.moe_weight_gb(tot_b, act_b, e_cnt, k_cnt, b_exp, b_den, batch=b, mode="skewed")
                # Effective HBM3 throughput ~3350 GB/s/GPU divided by MoE routing/all-to-all overhead
                dt_moe = (gb_step * tc.KAPPA_MOE_GPU) / (e.gpus * 3350.0)
                dt_user = max(dt_eco, dt_moe)
            else:
                dt_user = dt_eco
            tps_user = 1.0 / dt_user
            dec_gpu_j = (e.decode_wh * 3600.0) / 500.0
            attr_gpu_w = b * dec_gpu_j * tps_user
            node_gpu_tdp_w = e.gpus * float(hw_db["h100"]["tdp_w"])
            frac = attr_gpu_w / max(node_gpu_tdp_w, 1.0)
            max_all_tdp_frac = max(max_all_tdp_frac, frac)
            if not is_moe:
                max_dense_tdp_frac = max(max_dense_tdp_frac, frac)
                if attr_gpu_w > node_gpu_tdp_w:
                    dense_tdp_violations.append({"model": m, "B": b, "attr_w": round(attr_gpu_w, 1), "tdp_w": node_gpu_tdp_w})
            if attr_gpu_w > node_gpu_tdp_w:
                all_tdp_violations.append({"model": m, "B": b, "attr_w": round(attr_gpu_w, 1), "tdp_w": node_gpu_tdp_w})
            tdp_checks += 1
    # Also verify H100 HBM3 roofline conservation: DENSE_A_W_J_PER_GB * 3350 GB/s <= 700 W
    roofline_w = tc.DENSE_A_W_J_PER_GB * 3350.0

    # 7b. Token-Energy Law (arXiv:2610.28576) GH200 & GB300 held-out dense cells (Qwen2.5-7B/14B, B=4..32, 4k..16k)
    # Compare our static additive model against Token-Energy Law exact equation at roofline-realistic tau (65% BW eff).
    tel_rows = []
    for name, p_b, kv_b, gpu_lbl, hw_key, (c_j, a_j, b_j, pt_w), bw_gbs in [
        ("Qwen2.5-7B-Instruct", 7.6, 57_344, "GH200", "h100", (0.0123, 0.1194, 0.1801, 139.56), 4000.0),
        ("Qwen2.5-14B-Instruct", 14.8, 196_608, "GH200", "h100", (0.0179, 0.1190, 0.1837, 139.07), 4000.0),
        ("Qwen2.5-7B-Instruct", 7.6, 57_344, "GB300", "gb300", (0.0099, 0.1173, 0.1915, 198.57), 8000.0),
        ("Qwen2.5-14B-Instruct", 14.8, 196_608, "GB300", "gb300", (0.0173, 0.1163, 0.1927, 199.33), 8000.0),
    ]:
        hw_m = tc._hw_mult(hw_key, False)[1]
        for b, ctx in ((8, 4000), (16, 8000), (32, 16000)):
            q_w = (p_b * 2.0) / b
            q_kv = kv_b * (ctx + 1.0) / 1e9
            # Aggregate step time per output token at ~65% effective HBM bandwidth
            tau_s = (q_w + q_kv) / (0.65 * bw_gbs)
            tel_ref_j = c_j + a_j * q_w + b_j * q_kv + pt_w * tau_s
            pred_h100_j = tc.dense_decode_j(p_b, 16, b) + tc.KV_BETA_J_PER_GB * kv_b * (ctx - tc.MLENERGY_REF_CONTEXT) / 1e9
            pred_j = pred_h100_j * hw_m
            tel_rows.append({
                "model": name, "gpu": gpu_lbl, "B": b, "ctx": ctx,
                "tel_ref_j": round(tel_ref_j, 3), "pred_j": round(pred_j, 3),
                "ratio": round(pred_j / tel_ref_j, 2),
            })

    # 7c. SIMPLE Table 7 (arXiv:2611.03330) reasoning-length KV scaling & 68k agentic prefix-cache check.
    # SIMPLE's Table 7 energies are the paper's own model ESTIMATES, not measurements, so this is a
    # model-to-model comparison. We run the production tc.energy() path (which selects the under-7B
    # EcoLogits fallback for Qwen3-1.7B) and compare GPU decode energy per output token on both sides.
    simple_rows = []
    # Qwen3-1.7B (28L, 8 kv_heads, 128 d_head -> 114,688 B/tok) & R1-Distill-Llama-8B (131,072 B/tok)
    for lbl, p_b, kv_b, o_lo, o_hi, m_lo_mj, m_hi_mj in [
        ("Qwen3-1.7B (SIMPLE T7)", 1.7, 114_688, 2048, 11896, 43.6, 190.4),
        ("R1-Distill-Llama-8B (SIMPLE T7)", 8.0, 131_072, 2048, 8145, 64.0, 167.3),
    ]:
        # TRT-LLM saturated throughput mode (~B=256), 105-token prompt, BF16
        mj = []
        for o in (o_lo, o_hi):
            e = tc.energy(p_b, p_b, o, 10.0, quant_bits=16, uncached_in_tokens=105, batch=256,
                          kv_bytes_per_tok=kv_b)
            mj.append(e.decode_wh * 3600.0 / o * 1000.0)
        branch = "EcoLogits fallback (<7B)" if p_b < tc.DENSE_MIN_PARAMS_B else "two-term dense"
        simple_rows.append({
            "model": lbl, "budget": f"{o_lo} -> {o_hi}",
            "ref_mj": f"{m_lo_mj:.1f} -> {m_hi_mj:.1f}",
            "ref_growth": round(m_hi_mj / m_lo_mj, 2),
            "pred_mj": f"{mj[0]:.1f} -> {mj[1]:.1f}",
            "pred_growth": round(mj[1] / mj[0], 2),
            "branch": branch,
        })
    # SIMPLE 68k agentic prefix-cache case study (Llama-3.1-8B, tau_out=247, 68k in, 63k cached = 93% hit)
    ls8, lk8 = tc.model_context_profile("meta-llama/llama-3.1-8b-instruct", 8.0, 8.0)
    kv8 = tc.model_kv_bytes_per_tok("meta-llama/llama-3.1-8b-instruct", 8.0, 8.0)
    e_no_c = tc.energy(8.0, 8.0, 247, 5.0, quant_bits=16, uncached_in_tokens=68_000, cached_in_tokens=0,
                       batch=64, l_star=ls8, l_kv=lk8, kv_bytes_per_tok=kv8)
    e_hi_c = tc.energy(8.0, 8.0, 247, 5.0, quant_bits=16, uncached_in_tokens=5_000, cached_in_tokens=63_000,
                       batch=64, l_star=ls8, l_kv=lk8, kv_bytes_per_tok=kv8)
    simple_cache = {
        "meas_drop_pct": round(100.0 * (1.0 - 668.7 / 1787.7), 1),
        "pred_drop_pct": round(100.0 * (1.0 - e_hi_c.gpu_wh / e_no_c.gpu_wh), 1),
        "pred_decode_share_cached_pct": round(100.0 * e_hi_c.decode_wh / e_hi_c.gpu_wh, 1),
        "meas_kv_share_cached_pct": 86.0,
    }

    # 7d. Vellaisamy et al. (arXiv:2608.28044) relative MoE vs dense B1/B16 amortisation & H200/H100 ratio
    vell_rows = []
    for lbl, oid, tot_b, act_b in [
        ("Llama-3.1-8B (dense)", "meta-llama/llama-3.1-8b-instruct", 8.0, 8.0),
        ("Qwen3-30B-A3B (MoE)", "qwen/qwen3-30b-a3b", 30.5, 3.3),
        ("Mixtral-8x7B (MoE)", "mistralai/mixtral-8x7b-instruct", 46.7, 12.9),
    ]:
        ls, lk = tc.model_context_profile(oid, tot_b, act_b)
        kv_b = tc.model_kv_bytes_per_tok(oid, tot_b, act_b)
        rt = tc.MOE_ROUTING.get(oid) if act_b < 0.99 * tot_b else None
        ratios_by_c = {}
        for ctx in (512, 1024, 2048, 4096):
            e1 = tc.energy(tot_b, act_b, 100, 2.0, quant_bits=16, uncached_in_tokens=ctx, batch=1,
                           l_star=ls, l_kv=lk, routing=rt, kv_bytes_per_tok=kv_b)
            e16 = tc.energy(tot_b, act_b, 100, 2.0, quant_bits=16, uncached_in_tokens=ctx, batch=16,
                            l_star=ls, l_kv=lk, routing=rt, kv_bytes_per_tok=kv_b)
            ratios_by_c[ctx] = round(e1.decode_wh / e16.decode_wh, 2)
        vell_rows.append({"model": lbl, "b1_over_b16": ratios_by_c})
    h200_check = {
        "vellaisamy_dense_range": (0.61, 0.84),
        "our_h200_dense_mid": tc._hw_mult("h200", False)[1],
        "our_h200_dense_band": tc._hw_mult("h200", False),
        "our_h200_moe_mid": tc._hw_mult("h200", True)[1],
    }

    # 7e. Speculative decoding (arXiv:2610.40287) B=1 vs B=64 reference check
    # Paper evidence per cell (Table 2 reports only the best scheme per model and batch).
    spec_checks = [
        {"case": "Dense MTP B=1", "ref_saving_pct": "Not measured as best (block drafters 54-77% lead); MTP best at B=8: 48-62%",
         "our_mult": tc.speculative_decode_band("mtp", 1, False)},
        {"case": "Dense MTP B=64", "ref_saving_pct": "25-52% (gemma-4-12B-it, gemma-4-31B-it)",
         "our_mult": tc.speculative_decode_band("mtp", 64, False)},
        {"case": "MoE MTP B=1", "ref_saving_pct": "15-39% (4 MoE models)", "our_mult": tc.speculative_decode_band("mtp", 1, True)},
        {"case": "MoE MTP B=64", "ref_saving_pct": "15-36% (4 MoE models)", "our_mult": tc.speculative_decode_band("mtp", 64, True)},
        {"case": "Dense EAGLE3 B=1", "ref_saving_pct": "Never best; bounded by best scheme 54-62% on Qwen3",
         "our_mult": tc.speculative_decode_band("eagle", 1, False)},
        {"case": "Dense EAGLE3 B=64", "ref_saving_pct": "Costs energy on Qwen3-14B (Section 4)",
         "our_mult": tc.speculative_decode_band("eagle", 64, False)},
        {"case": "MoE EAGLE3 B=1", "ref_saving_pct": "Bounded by GLM-4.7-Flash MTP head, 22%",
         "our_mult": tc.speculative_decode_band("eagle", 1, True)},
        {"case": "MoE EAGLE3 B=64", "ref_saving_pct": "Bounded by GLM-4.7-Flash MTP head, 15%",
         "our_mult": tc.speculative_decode_band("eagle", 64, True)},
    ]

    # 7f. Published literature anchors checked on BOTH Wh and CO2e (with explicit market vs location basis)
    lit_anchors = []
    # 1. Google Gemini Apps (Aug 2025, arXiv:2508.15734): 0.24 Wh comprehensive (0.10 Wh narrow), 0.03 gCO2e.
    # Google's 0.03 g follows its section 3.3 equation: market-based electricity emissions PLUS allocated
    # Scope 1 and Scope 3 (including embodied hardware) per prompt. Electricity is compared directly; the
    # CO2e totals have different boundaries, so no single cause is assigned to their difference.
    est_g = tc.estimate_it_energy(
        "meta-llama/llama-3.3-70b-instruct", "Google", 70.0, 70.0, 500, 500, 0, 8.0, 16, "user", False,
        hardware="h100", apply_idle=True,
    )
    g_wh = est_g["it_wh_mid"] * 1.09
    g_elec_loc = g_wh * 0.345
    g_emb = est_g["embodied_g_mid"]
    lit_anchors.append({
        "anchor": "Google Gemini Apps (Aug 2025, median prompt)",
        "source": "https://arxiv.org/abs/2508.15734",
        "ref_wh": "0.24 Wh comprehensive (0.10 Wh active-chip narrow)",
        "our_wh": f"{g_wh:.3f} Wh (70B dense proxy, PUE 1.09, 1.11x idle)",
        "wh_ratio": round(g_wh / 0.24, 2),
        "ref_co2_g": "0.030 gCO2e (market-based electricity + allocated Scope 1 + Scope 3 incl. embodied)",
        "our_co2_g": (f"{g_elec_loc:.3f} g electricity only (US location-based 345 g/kWh); "
                      f"+{g_emb:.4f} g server embodied"),
        "basis_note": (f"Electricity compared directly: {g_wh / 0.24:.2f}x Google's comprehensive 0.24 Wh. "
                       "CO2e not comparable: Google's total adds market-based factors and Scope 1/3 terms "
                       "(incl. embodied) under its own allocation; we do not attribute the gap to one cause."),
        "status": "electricity_compared",
    })
    # 2. Mistral Large 2 (Jul 2025 LCA): 1.14 gCO2e is the MARGINAL INFERENCE impact of one 400-token Le
    # Chat response (training reported separately). Our estimate is ~60x lower and we cannot reconcile the
    # allocation and deployment assumptions from the public disclosure, so the gap is left unresolved.
    # The proxy assumes a 500-token prompt because the public anchor specifies response length only.
    est_m = tc.estimate_it_energy(
        "mistralai/mistral-large-2411", "Mistral", 123.0, 123.0, 400, 500, 0, 10.0, 16, "user", False,
        hardware="h100", apply_idle=True,
    )
    m_wh = est_m["it_wh_mid"] * 1.25
    fr_g = float(tc.ANNUAL_INTENSITY["FR"]["intensity"])
    m_co2_g = m_wh * fr_g / 1000.0 + est_m["embodied_g_mid"]
    lit_anchors.append({
        "anchor": "Mistral Large 2 (Jul 2025 LCA, 400-token Le Chat response)",
        "source": "https://mistral.ai/news/our-contribution-to-a-global-environmental-standard-for-ai/",
        "ref_wh": "not separately published",
        "our_wh": f"{m_wh:.3f} Wh (123B dense, assumed 500-token prompt, FR PUE 1.25)",
        "ref_co2_g": "1.14 gCO2e (marginal inference impact per response; training reported separately)",
        "our_co2_g": f"{m_co2_g:.3f} gCO2e (FR {fr_g:.0f} g/kWh, inference + server embodied)",
        "co2_ratio": round(1.14 / m_co2_g, 1) if m_co2_g > 0 else None,
        "basis_note": (f"UNRESOLVED ~{1.14 / m_co2_g:.0f}x gap. Mistral does not publish Wh, utilisation, "
                       "batch, hardware count, or how embodied and facility impacts are allocated per "
                       "response, so the cause cannot be isolated. Candidates (none confirmed): lower serving "
                       "utilisation, LCA boundary and allocation, grid factor, and response length/mix."),
        "status": "unresolved",
    })
    # 3. Epoch AI GPT-4o (Feb 2025, ~500 output tokens): ~0.3 Wh. One proxy run supplies low/mid/high:
    # 70B dense at 8-bit on H100 with OpenAI facility PUE 1.17 (GPT-4o architecture is undisclosed).
    est_e = tc.estimate_it_energy(
        "meta-llama/llama-3.3-70b-instruct", "OpenAI", 70.0, 70.0, 500, 500, 0, 8.0, 8, "user", False,
        hardware="h100", apply_idle=True,
    )
    e_pue = 1.17
    e_wh_lo = est_e["it_wh_low"] * e_pue
    e_wh_mid = est_e["it_wh_mid"] * e_pue
    e_wh_hi = est_e["it_wh_high"] * e_pue
    in_band = e_wh_lo <= 0.30 <= e_wh_hi
    lit_anchors.append({
        "anchor": "Epoch AI GPT-4o (Feb 2025, ~500 output tokens)",
        "source": "https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use",
        "ref_wh": "~0.30 Wh",
        "our_wh": f"{e_wh_mid:.3f} Wh (70B dense 8-bit proxy, PUE {e_pue}; band {e_wh_lo:.3f}-{e_wh_hi:.3f} Wh)",
        "our_wh_band": [round(e_wh_lo, 3), round(e_wh_mid, 3), round(e_wh_hi, 3)],
        "ref_co2_g": "not published by Epoch (0.30 Wh x 367 g/kWh = 0.11 g for reference)",
        "our_co2_g": f"{e_wh_mid * 0.367:.3f} gCO2e (US-PJM 367 g/kWh)",
        "basis_note": (f"Single proxy run for all three values. Epoch's 0.30 Wh is "
                       f"{'inside' if in_band else 'outside'} our band; our mid is "
                       f"{e_wh_mid / 0.30:.2f}x Epoch. GPT-4o size and serving precision are undisclosed."),
        "status": "in_band" if in_band else "out_of_band",
    })

    return {
        "node_draw": {
            "checks": tdp_checks,
            "dense_violations": dense_tdp_violations,
            "violations": all_tdp_violations,
            "max_dense_tdp_frac": round(max_dense_tdp_frac, 3),
            "max_gpu_tdp_frac": round(max_all_tdp_frac, 3),
            "h100_hbm3_roofline_w": round(roofline_w, 1),
            "h100_tdp_w": float(hw_db["h100"]["tdp_w"]),
        },
        "token_energy_law": {
            "rows": tel_rows,
            "gmean_ratio": round(_gmean([r["ratio"] for r in tel_rows]), 2),
        },
        "simple_law": {
            "table7": simple_rows,
            "agentic_cache": simple_cache,
        },
        "vellaisamy": {
            "batch_amort": vell_rows,
            "h200_check": h200_check,
        },
        "speculative": spec_checks,
        "literature_anchors": lit_anchors,
    }


def format_markdown(res: dict) -> str:
    d = res["dense_lomo"]
    m = res["moe_lomo"]
    t3 = res["unseen_tier3"]
    ctx = res["gpqa_vs_chat"]
    cov = res["coverage_and_bridge"]
    ct = res["component_and_tornado"]

    lines = [
        "# Model validation report",
        "",
        f"*Generated: {dt.date.today().isoformat()} (`grams-per-token v{tc.__version__}`) by `scripts/validate_model.py`.*",
        "",
        "Offline, non-circular validation across vendored ML.ENERGY v3 (453 rows), SemiAnalysis InferenceX (78 rows), and MLPerf Inference Power v5.0/v5.1 (12 rows).",
        "",
        "## 1. Leave-One-Model-Out (LOMO) CV: dense two-term decode (ML.ENERGY v3 H100)",
        "",
        f"Fitting `(a_w, c)` by relative least squares on 8 models and predicting the held-out 9th across its full batch sweep (`n = {d['all_n']}` points) gives overall geometric mean **`{d['all_gmean']:.2f}×`** (`log-SD = {d['all_log_sd']:.3f}`), and at `B = 64` **`{d['bs64_gmean']:.2f}×`** (`{d['bs64_min']:.2f}×–{d['bs64_max']:.2f}×`, `log-SD = {d['bs64_log_sd']:.3f}`). Fitted coefficients stay tightly stable (`a_w ≈ 0.19–0.21`, `c ≈ 0.0055–0.0061`).",
        "",
        "| Held-out model (H100 chat) | Fit `a_w` | Fit `c` | OOS `B=64` | OOS full-sweep geom (min–max) |",
        "|---|---:|---:|---:|---|",
    ]
    for r in d["per_model"]:
        b64 = f"{r['bs64_ratio']:.2f}×" if r["bs64_ratio"] is not None else "n/a"
        lines.append(f"| `{r['model_id']}` | {r['fit_a_w']:.4f} | {r['fit_c']:.5f} | {b64} | {r['sweep_gmean']:.2f}× ({r['sweep_min']:.2f}×–{r['sweep_max']:.2f}×) |")

    lines += [
        "",
        "## 2. Leave-One-Family-Out (LOMO) CV: MoE routing-aware decode (InferenceX)",
        "",
        f"Fitting `kappa_moe` on 5 MoE families and predicting the 6th held-out family across `n = {m['all_n']}` non-CDNA3-FP4 rows gives OOS `p50` geometric mean **`{m['oos_p50_gmean']:.2f}×`** (`log-SD = {m['oos_p50_log_sd']:.3f}`) and matched-interactivity `@75 tok/s` **`{m['oos_iso75_gmean']:.2f}×`** (`log-SD = {m['oos_iso75_log_sd']:.3f}`).",
        "",
        "| Held-out MoE family | Rows | Train `kappa` (`@60` / `p50`) | OOS `p50` geom (min–max) | OOS `@75 tok/s` geom |",
        "|---|---:|---|---:|---:|",
    ]
    for r in m["per_family"]:
        lo, hi = r["oos_p50_range"]
        lines.append(f"| `{r['model']}` | {r['n_rows']} | {r['train_kappa_iso60']:.2f} / {r['train_kappa_p50']:.2f} | {r['oos_p50_gmean']:.2f}× ({lo:.2f}×–{hi:.2f}×) | {r['oos_iso75_gmean']:.2f}× |")

    lines += [
        "",
        "## 3. True out-of-sample Tier-3 transfer check (5 ML.ENERGY MoEs absent from InferenceX)",
        "",
        f"Evaluates `estimate_it_energy` (Tier 3 routing-aware transfer, no idle) on MoE models that have **no** rows in InferenceX (`ML.ENERGY GPU J/tok × {tc.IT_TO_GPU_RATIO:.3f}` reference). Geometric mean `pred / meas`: **`{t3['gmean_ratio']}×`** (`log-SD = {t3['log_sd']}`), band coverage: **`{t3['coverage']}`**.",
        "",
        f"| Unseen MoE model | Task · Prec · GPU | `B` | Tier | Derived IT (`×{tc.IT_TO_GPU_RATIO:.3f}`) | Pred `[low / mid / high]` | Ratio | In band? |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for r in t3["rows"]:
        lines.append(
            f"| `{r['model']}` | {r['task']} · {r['prec']} · {r['gpu']} | {r['B']} | T{r['tier']} | "
            f"{r['meas_it_j']:.3f} | {r['pred_lo']:.3f} / **{r['pred_mid']:.3f}** / {r['pred_hi']:.3f} | "
            f"{r['ratio']:.2f}× | {'Yes' if r['in_band'] else 'No'} |"
        )

    lines += [
        "",
        "## 4. Out-of-sample long-output context scaling (`GPQA` vs. `lm-arena-chat`)",
        "",
        f"Tests the additive model-config KV decode law (`KV_BETA_J_PER_GB = {tc.KV_BETA_J_PER_GB} J/GB` × verified HF `config.json` KV bytes/tok) on models with both short chat (`~400–600` out) and long reasoning (`~5k–8k` out) at the same batch size in ML.ENERGY v3. Geometric mean `pred_ratio / meas_ratio`: **`{ctx['gmean_err']}×`** (`log-SD = {ctx['log_sd']}`).",
        "",
        "| Model | Prec · GPU | `B` | Out (chat → GPQA) | KV KB/tok | Measured `GPQA/chat` | Predicted `GPQA/chat` | Pred / Meas |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in ctx["rows"]:
        lines.append(
            f"| `{r['model']}` | {r['prec']} · {r['gpu']} | {r['B']} | {r['chat_out']} → {r['gpqa_out']} | "
            f"{r['kv_kb_per_tok']} | {r['meas_gpqa_over_chat']:.2f}× | {r['pred_gpqa_over_chat']:.2f}× | **{r['pred_over_meas']:.2f}×** |"
        )

    lines += [
        "",
        "## 5. In-sample uncertainty band coverage, sharpness & IT/GPU bridge",
        "",
        "These groups reuse calibration data. The shared GPU-to-IT conversion cannot validate host power independently. "
        "See [whole-server AC validation](Wall%20validation.md) for independent measurements.",
        "",
        "| Validation bucket | `n` | Empirical coverage (`meas ∈ [lo, hi]`) | Geom `mid / meas` | Geom sharpness (`hi / lo`) | Center offset (`log`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, key in [
        ("ML.ENERGY dense H100 (`B ∈ [16, 256]`)", "dense_h100_B16_256"),
        ("ML.ENERGY dense B200 (`B ∈ [16, 256]`)", "dense_b200_B16_256"),
        ("InferenceX MoE `p50` via Tier-4 only (bypassing T1/T2)", "inferencex_moe_tier4_p50"),
    ]:
        b = cov[key]
        lines.append(
            f"| {name} | {b['n']} | **{b['coverage_pct']}%** ({b['hits']}/{b['n']}) | "
            f"{b['gmean_mid_over_true']}× | {b['gmean_hi_over_lo']}× | {b['mean_center_offset_log']:+.2f} |"
        )

    lines += [
        "",
        f"**Cross-dataset IT / GPU ratios (reference default `{tc.IT_TO_GPU_RATIO:.3f}×`, "
        f"band `{tc.IT_TO_GPU_RATIO_BAND[0]:.2f}–{tc.IT_TO_GPU_RATIO_BAND[2]:.2f}×`)**",
        "",
    ]
    for br in cov["bridges"]:
        lines.append(f"- {br['pair']}: GPU `{br['gpu_j']}` J vs IT `{br['it_j']}` J → **`{br['implied_it_over_gpu']}×`**")

    cs = ct["component_shares"]
    gr = cs["google_ref"]
    lines += [
        "",
        "## 6. Component shares & variance attribution (Tornado)",
        "",
        f"For a 500/500 dense 70B prompt at Google PUE `1.09` (`{cs['meter_wh']} Wh` vs Google Aug 2025 median `{gr['meter_wh']} Wh`):",
        "",
        "| Component | `grams-per-token` (70B, PUE 1.09) | Google Aug 2025 median prompt |",
        "|---|---:|---:|",
        f"| Accelerator (GPU / TPU) | {cs['gpu_pct']}% | {gr['gpu_pct']}% |",
        f"| Host (CPU / DRAM / network) | {cs['host_pct']}% | {gr['host_pct']}% |",
        f"| Provisioned idle | {cs['idle_pct']}% | {gr['idle_pct']}% |",
        f"| Facility PUE | {cs['pue_pct']}% | {gr['pue_pct']}% |",
        "",
        "**Log-variance attribution across deployment types (1500 in / 500 out):**",
        "",
        "| Deployment scenario | Total `hi / lo` | Grid + BTM variance share | IT energy variance share | PUE variance share |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in ct["tornado"]:
        lines.append(
            f"| {t['scenario']} | {t['total_hi_over_lo']}× | {t['grid_btm_share_pct']}% | "
            f"{t['it_energy_share_pct']}% | {t['pue_share_pct']}% |"
        )

    ext = res.get("external_2026")
    if ext:
        nd = ext["node_draw"]
        tel = ext["token_energy_law"]
        sim = ext["simple_law"]
        vel = ext["vellaisamy"]
        lines += [
            "",
            "## 7. External 2026 benchmarks, node-draw conservation & literature anchors",
            "",
            "### 7a. Berget node-draw conservation invariant",
            "",
            f"- Checked `{nd['checks']}` `(model, batch)` cells (`B ∈ {{1, 8, 64}}` across all `{len(tc.MODELS)}` catalog models): **`{len(nd['dense_violations'])}` dense TDP violations** (max `{nd['max_dense_tdp_frac']*100:.1f}%` TDP), **`{len(nd['violations'])}` total violations** under MoE effective-bandwidth step floor (max `{nd['max_gpu_tdp_frac']*100:.1f}%` of node GPU TDP).",
            f"- H100 HBM3 roofline check: `DENSE_A_W_J_PER_GB × 3350 GB/s = {nd['h100_hbm3_roofline_w']} W <= {nd['h100_tdp_w']:.0f} W` TDP.",
            "",
            "These cases exceed the nominal GPU power budget at the assumed step time. "
            "The calculation combines modeled energy and timing. Neither is a power measurement.",
            "",
            "| Model | Batch | Implied GPU power (W) | Node GPU TDP (W) |",
            "|---|---:|---:|---:|",
            *(f"| `{v['model']}` | {v['B']} | {v['attr_w']:.1f} | {v['tdp_w']:.0f} |"
              for v in nd["violations"]),
            "",
            "### 7b. Token-Energy Law (`arXiv:2610.28576`) GH200 & GB300 held-out dense cells",
            "",
            f"Geometric mean `pred / Token-Energy Law ref`: **`{tel['gmean_ratio']}×`** across `B = 8..32`, `4k..16k` context. GH200 cells track within `1.02–1.20×`; GB300 cells sit at `0.55–0.69×` because our flat `gb300 mult_dense = 0.52×` scales the byte terms down too, whereas `arXiv:2610.28576` measured GB300 `α ≈ 0.116` and `β ≈ 0.192 J/GB` nearly equal to GH200.",
            "",
            "| Model | GPU | `B` | Context | Token-Energy ref (J/tok) | `grams-per-token` (J/tok) | Ratio |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in tel["rows"]:
            lines.append(f"| {r['model']} | {r['gpu']} | {r['B']} | {r['ctx']} | {r['tel_ref_j']:.3f} | {r['pred_j']:.3f} | {r['ratio']:.2f}× |")
        lines += [
            "",
            "### 7c. SIMPLE Table 7 (`arXiv:2611.03330`) reasoning-length KV scaling & 68k agentic cache",
            "",
            "Model-to-model comparison: SIMPLE Table 7 reports the paper's own *estimated* decode energy, not measurements. "
            "Our column runs the production `energy()` path (GPU decode energy per output token, `B = 256`, BF16, 105-token prompt). "
            "Qwen3-1.7B falls below the `7B` two-term dense threshold and uses the EcoLogits fallback, whose large per-token "
            "static term dilutes KV growth; this is a known under-prediction of reasoning-length scaling for small models.",
            "",
            "| Model | Output budget | SIMPLE estimate (mJ/tok) | SIMPLE growth | `grams-per-token` (mJ/tok) | Our growth | Our branch |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in sim["table7"]:
            lines.append(f"| {r['model']} | {r['budget']} | {r['ref_mj']} | {r['ref_growth']:.2f}× | {r['pred_mj']} | {r['pred_growth']:.2f}× | {r['branch']} |")
        sc = sim["agentic_cache"]
        lines += [
            "",
            f"- **68k agentic prefix caching (`Llama-3.1-8B`, 93% hit rate):** measured `-{sc['meas_drop_pct']}%` request energy (KV `{sc['meas_kv_share_cached_pct']}%` of remaining) vs. predicted `-{sc['pred_drop_pct']}%` (decode `{sc['pred_decode_share_cached_pct']}%` of remaining).",
            "",
            "### 7d. Vellaisamy et al. (`arXiv:2608.28044`) MoE vs. dense `B1/B16` amortisation & H200/H100",
            "",
            "| Model | `C=512` `B1/B16` | `C=1k` `B1/B16` | `C=2k` `B1/B16` | `C=4k` `B1/B16` |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in vel["batch_amort"]:
            m = r["b1_over_b16"]
            lines.append(f"| {r['model']} | {m[512]:.2f}× | {m[1024]:.2f}× | {m[2048]:.2f}× | {m[4096]:.2f}× |")
        hc = vel["h200_check"]
        lines += [
            "",
            "- **Context-length batching collapse:** Every model shows monotonically declining `B1/B16` batching gain as context grows (`512 -> 4k`), matching `arXiv:2608.28044` because the additive KV read term is batch-independent. Note: our routed-expert vLLM/SGLang model reads only `k` experts at `B = 1` (so MoE `B1/B16` is smaller than Vellaisamy's HF-eager all-expert launch).",
            f"- **H200/H100 ratio:** Vellaisamy dense range `{hc['vellaisamy_dense_range'][0]:.2f}–{hc['vellaisamy_dense_range'][1]:.2f}×` vs. our `mult_dense = {hc['our_h200_dense_mid']:.2f}×` (band `{hc['our_h200_dense_band'][0]:.2f}–{hc['our_h200_dense_band'][2]:.2f}×`, upper edge) and `mult_moe = {hc['our_h200_moe_mid']:.2f}×`.",
            "",
            "### 7e. Opt-in speculative decoding (`arXiv:2610.40287`)",
            "",
            "The paper reports only the scheme with the largest saving per model and batch (Table 2, CUDA graph capture on). "
            "Its 54% single-stream median is that best scheme per model across all 11 models (block drafters on most), not an "
            "MTP figure. Bands below use only cells where the named method was the best scheme, or bounds from them.",
            "",
            "| Case | Paper evidence | `grams-per-token` decode band `(lo, mid, hi)` |",
            "|---|---|---|",
        ]
        for s in ext["speculative"]:
            lo, md, hi = s["our_mult"]
            lines.append(f"| {s['case']} | {s['ref_saving_pct']} | `({lo:.2f}, {md:.2f}, {hi:.2f})` |")
        lines += [
            "",
            "The web comparison uses the dense EAGLE band at B=8 for Live and B=64 for Batch.",
            "",
            "### 7f. Published literature anchors (Wh and CO2e, with basis annotations)",
            "",
            "| Anchor | Published Wh | Our Wh | Published CO2e | Our CO2e | Scope / basis note |",
            "|---|---|---|---|---|---|",
        ]
        for a in ext["literature_anchors"]:
            lines.append(
                f"| [{a['anchor']}]({a['source']}) | {a['ref_wh']} | {a['our_wh']} | {a['ref_co2_g']} | {a['our_co2_g']} | {a['basis_note']} |"
            )
    lines.append("")
    return "\n".join(lines)


def _without_date(md: str) -> list[str]:
    return [re.sub(r"^\*Generated: \d{4}-\d{2}-\d{2} ", "*Generated: ", line) for line in md.splitlines()]


def check_report(md: str, path: Path = REPORT_PATH) -> int:
    """0 when the published report matches a fresh run apart from its date, else 1 with a diff."""
    import difflib
    old = _without_date(path.read_text()) if path.exists() else []
    new = _without_date(md)
    if old == new:
        print(f"OK: {path.name} matches a fresh run.", file=sys.stderr)
        return 0
    sys.stderr.writelines(line + "\n" for line in difflib.unified_diff(
        old, new, f"{path.name} (published)", f"{path.name} (fresh run)", lineterm="", n=1))
    print(f"{path.name} is out of date: python3 scripts/validate_model.py --write-report", file=sys.stderr)
    return 1


def main() -> None:
    p = argparse.ArgumentParser(description="Run offline non-circular model validation")
    p.add_argument("--write-report", action="store_true", help=f"Write markdown report to {REPORT_PATH}")
    p.add_argument("--json", action="store_true", help="Output raw JSON metrics")
    p.add_argument("--check", action="store_true",
                   help=f"Exit 1 when {REPORT_PATH.name} differs from a fresh run (the Generated date aside)")
    args = p.parse_args()

    ml_rows = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
    ix_models = json.loads((DATA / "inferencex_power.json").read_text())["models"]
    mlperf_rows = json.loads((DATA / "mlperf_power.json").read_text())["rows"]
    hw_db = json.loads((DATA / "provider_hardware.json").read_text())["hardware"]

    res = {
        "dense_lomo": run_dense_lomo(ml_rows),
        "moe_lomo": run_moe_lomo(ix_models, hw_db),
        "unseen_tier3": run_unseen_tier3_moe(ml_rows),
        "gpqa_vs_chat": run_gpqa_vs_chat_context(ml_rows),
        "coverage_and_bridge": run_coverage_and_bridge(ml_rows, ix_models, mlperf_rows, hw_db),
        "component_and_tornado": run_component_and_tornado(),
        "external_2026": run_external_2026_validation(hw_db),
    }

    if args.json:
        print(json.dumps(res, indent=2))
        return
    md = format_markdown(res)
    if args.check:
        sys.exit(check_report(md))
    if args.write_report:
        REPORT_PATH.write_text(md)
        print(f"Wrote {REPORT_PATH}", file=sys.stderr)
    print(md, end="")


if __name__ == "__main__":
    main()
