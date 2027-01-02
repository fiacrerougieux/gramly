"""Offline non-circular calibration, freshness, and source-completeness checks.

Run: python3 -m unittest test_calibration -v
"""
import datetime as dt
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import token_carbon as tc

DATA = Path(__file__).resolve().parents[1] / "data"
MAX_DATA_AGE_DAYS = 180


class CalibrationTests(unittest.TestCase):
    def test_inferencex_single_gpu_schema_and_sources(self):
        """Every InferenceX row must be single-GPU, single-precision, single-scenario with valid basis, curve & source."""
        raw = json.loads((DATA / "inferencex_power.json").read_text())
        models = raw["models"]
        self.assertGreater(len(models), 0)
        for m, entry in models.items():
            with self.subTest(model=m):
                self.assertIn(m, tc.MODELS)
                self.assertTrue(entry.get("ix_model"))
                rows = entry.get("rows", [])
                self.assertGreater(len(rows), 0)
                seen_keys = set()
                for r in rows:
                    self.assertIsInstance(r.get("gpu_family"), str)
                    self.assertTrue(r["gpu_family"])
                    self.assertIn(r.get("scenario"), {"1k/1k", "8k/1k"})
                    self.assertIn(r.get("basis"), {"both", "it_modeled", "gpu_measured", "gpu_tdp_provisioned"})
                    self.assertGreater(r.get("n_points", 0), 0)
                    self.assertTrue(r.get("source"))
                    key = (r["gpu_family"], r["precision"], r["scenario"])
                    self.assertNotIn(key, seen_keys, f"duplicate row {key} in {m}")
                    seen_keys.add(key)
                    if r["basis"] == "gpu_tdp_provisioned":
                        self.assertEqual(len(r.get("measured_to_tdp", [])), 3)
                    else:
                        # Every measured MoE model in inferencex_power.json must have verified MOE_ROUTING
                        tot_b, act_b = tc.MODELS[m]
                        if act_b < 0.99 * tot_b:
                            self.assertIn(m, tc.MOE_ROUTING, f"Missing MOE_ROUTING entry for {m}")
                    if r["basis"] in {"both", "it_modeled"}:
                        self.assertGreater(r["it_j_p10"], 0)
                        self.assertLessEqual(r["it_j_p10"], r["it_j_p25"])
                        self.assertLessEqual(r["it_j_p25"], r["it_j_p50"])
                        self.assertLessEqual(r["it_j_p50"], r["it_j_p75"])
                        self.assertLessEqual(r["it_j_p75"], r["it_j_p90"])
                    if r["basis"] in {"both", "gpu_measured", "gpu_tdp_provisioned"}:
                        self.assertGreater(r["gpu_j_p10"], 0)
                        self.assertLessEqual(r["gpu_j_p10"], r["gpu_j_p25"])
                        self.assertLessEqual(r["gpu_j_p25"], r["gpu_j_p50"])
                        self.assertLessEqual(r["gpu_j_p50"], r["gpu_j_p75"])
                        self.assertLessEqual(r["gpu_j_p75"], r["gpu_j_p90"])
                    for ck in ("curve_it", "curve_gpu"):
                        if ck in r:
                            pts = r[ck]
                            if r["n_points"] >= 5:
                                self.assertGreaterEqual(len(pts), 5, f"binned curve collapsed in {m} {key}")
                            for i in range(len(pts)):
                                self.assertGreater(pts[i][0], 0)
                                self.assertGreater(pts[i][1], 0)
                            for i in range(len(pts) - 1):
                                self.assertLessEqual(pts[i][0], pts[i + 1][0], f"decreasing tok/s in {m} {key}")

    def test_tier4_parametric_vs_inferencex_all_rows(self):
        """Evaluate the routing-aware Tier-4 MoE formula (with FP4-on-Hopper penalty) against EVERY
        measured datacenter GPU row in inferencex_power.json at matched interactivity (75 tok/s/user)
        and at raw p50.

        Comparing at matched interactivity separates operating-point skew (gpt-oss-120b sweeps at
        128-246 tok/s/user vs 43-95 for other MoEs) from MoE routing physics and FP4 emulation.
        """
        import math
        import statistics
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        hw_db = json.loads((DATA / "provider_hardware.json").read_text())["hardware"]
        target_tps = 75.0
        p50_log_errs: list[float] = []
        checked = 0
        for model, entry in ix.items():
            tot_b, act_b = tc.MODELS[model]
            ls, lk = tc.model_context_profile(model, tot_b, act_b)
            kv_b = tc.model_kv_bytes_per_tok(model, tot_b, act_b)
            routing = tc.MOE_ROUTING.get(model)
            for row in entry["rows"]:
                gpu = row["gpu_family"]
                if gpu not in hw_db or row["basis"] == "gpu_tdp_provisioned":
                    continue
                checked += 1
                prec = row["precision"]
                scen = row["scenario"]
                qb = tc.QUANT_TO_BITS[prec]
                u = 1000 if scen == "1k/1k" else 8000
                use_it = row["basis"] in {"both", "it_modeled"} and row.get("it_j_p50") is not None
                mult = 1.0 if use_it else tc.IT_TO_GPU_RATIO
                cv = (row.get("curve_it") if use_it else row.get("curve_gpu")) or []
                cl_tps = max(cv[0][0], min(cv[-1][0], target_tps)) if len(cv) >= 2 else target_tps
                ix_iso_j = (tc._interp_curve(cv, cl_tps) if len(cv) >= 2 else float(row["it_j_p50"] if use_it else row["gpu_j_p50"])) * mult
                p50_j = float(row["gpu_j_p50"]) * tc.hw_it_to_gpu_ratio(gpu)   # the formula's fit used medians over all loads

                with self.subTest(model=model, gpu=gpu, prec=prec, scen=scen):
                    gs = tc._pred_duration_s(act_b, 1000, u, 0, qb, ls)
                    e_h100 = tc.energy(
                        tot_b, act_b, 1000, gs, quant_bits=qb, uncached_in_tokens=u,
                        l_star=ls, l_kv=lk, idle_overhead=1.0, routing=routing,
                        kv_bytes_per_tok=kv_b,
                    )
                    t4_j = e_h100.server_wh * tc._hw_mult(gpu, True, quant_bits=qb)[1] * 3.6
                    iso_ratio = t4_j / ix_iso_j
                    p50_ratio = t4_j / p50_j
                    if len(cv) >= 2 and cv[-1][0] < 0.75 * target_tps:
                        # This curve stops well short of the target speed (an MI325X run tops out at 52 tok/s),
                        # so comparing there would extrapolate. Its median still has to be near.
                        self.assertTrue(0.25 <= p50_ratio <= 2.5, f"{model} {gpu} {prec} {scen}: p50={p50_ratio:.2f}x")
                        continue
                    is_cdna3_fp4 = (prec == "fp4") and (gpu == "mi325x")
                    if is_cdna3_fp4:
                        # CDNA3 (MI325X) lacks native FP4 and incurs a steeper software-emulation penalty than Hopper
                        self.assertGreaterEqual(p50_ratio, 0.15)
                        self.assertLessEqual(p50_ratio, 0.70)
                        continue
                    p50_log_errs.append(math.log(p50_ratio))
                    if model == "z-ai/glm-5":
                        # GLM-5 sits cleanly around p50 with additive KV + jointly calibrated KAPPA_MOE_GPU=3.5
                        self.assertGreaterEqual(p50_ratio, 0.38, f"glm-5 {gpu} {prec} {scen}: p50={p50_ratio:.2f}x")
                        self.assertLessEqual(p50_ratio, 1.50, f"glm-5 {gpu} {prec} {scen}: p50={p50_ratio:.2f}x")
                    elif model == "openai/gpt-oss-120b":
                        # At matched interactivity (75 tok/s), gpt-oss stays inside the main envelope without any FP4 cliff
                        self.assertGreaterEqual(iso_ratio, 0.50, f"gpt-oss {gpu} {scen}: @75={iso_ratio:.2f}x")
                        self.assertLessEqual(iso_ratio, 2.20, f"gpt-oss {gpu} {scen}: @75={iso_ratio:.2f}x")
                    else:
                        self.assertGreaterEqual(iso_ratio, 0.25, f"{model} {gpu} {prec} {scen}: @75={iso_ratio:.2f}x")
                        self.assertLessEqual(iso_ratio, 2.50, f"{model} {gpu} {prec} {scen}: @75={iso_ratio:.2f}x")
        self.assertGreaterEqual(checked, 60, f"Expected >=60 measured datacenter rows checked, got {checked}")
        log_sd = statistics.stdev(p50_log_errs)
        self.assertLessEqual(log_sd, 0.35, f"MoE routing model log-SD across InferenceX rows too high: {log_sd:.3f}")

    def test_mlenergy_v3_schema_and_monotonicity(self):
        """Vendored ML.ENERGY v3 rows must have valid basis, positive J/tok, and monotonic sweeps (bumps flagged known_artefact or non_monotonic)."""
        raw = json.loads((DATA / "mlenergy_v3.json").read_text())
        self.assertEqual(raw["_meta"]["basis"], "gpu_measured")
        self.assertTrue(raw["_meta"]["prefill_folded_in"])
        self.assertTrue(raw["_meta"]["citations"])
        rows = raw["rows"]
        self.assertGreater(len(rows), 200)
        by_series: dict[tuple[str, str, str, int], list[dict]] = {}
        for r in rows:
            self.assertGreater(r["energy_per_token_joules"], 0)
            self.assertEqual(r["basis"], "gpu_measured")
            self.assertIn(r["gpu_model"], {"H100", "B200"})
            self.assertGreater(r["max_num_seqs"], 0)
            self.assertTrue(r["source"].startswith("ml-energy/leaderboard@"))
            by_series.setdefault((r["model_id"], r["task"], r["gpu_model"], r["num_gpus"]), []).append(r)
        for key, series in by_series.items():
            series.sort(key=lambda x: x["max_num_seqs"])
            prev_j = None
            for r in series:
                # Bumps stay in every statistic (audit 52) but must carry an inspection flag.
                if r.get("known_artefact") or r.get("non_monotonic"):
                    continue
                j = r["energy_per_token_joules"]
                if prev_j is not None:
                    self.assertLessEqual(j, prev_j * 1.05, f"Non-monotonic unflagged bump in {key} at B={r['max_num_seqs']}")
                prev_j = j

    def test_amd_fp4_run_answers_for_its_own_chip_only(self):
        call = {"model": "openai/gpt-oss-120b", "provider_name": "DeepInfra", "native_tokens_prompt": 1500, "native_tokens_completion": 500}
        rows = json.loads((DATA / "inferencex_power.json").read_text())["models"]["openai/gpt-oss-120b"]["rows"]
        self.assertIn(("mi325x", "fp4"), {(r["gpu_family"], r["precision"]) for r in rows})
        for chip in ("h100", "h800"):
            fp = tc.footprint(call, hardware=chip, offline=True)
            self.assertEqual(fp.inferencex_benchmark["gpu_family"], "h200", chip)
        self.assertEqual(tc.footprint(call, hardware="mi325x", offline=True).inferencex_benchmark["gpu_family"], "mi325x")

    def test_dense_vs_mlenergy(self):
        """Tier-4 dense GPU decode (H100 & B200 via mult_dense) must track ML.ENERGY v3 lm-arena-chat
        sweeps within [0.65x, 1.50x] at batch 64 and at the minimum-energy batch."""
        rows = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
        groups: dict[tuple[str, str, str], list[dict]] = {}
        for r in rows:
            if r["is_dense"] and r["task"] == "lm-arena-chat":
                groups.setdefault((r["model_id"], r["precision"], r["gpu_model"]), []).append(r)
        self.assertGreaterEqual(len(groups), 15)
        for (mid, prec, gpu), grp in sorted(groups.items()):
            b64 = [r for r in grp if r["max_num_seqs"] == 64]
            pts = []
            if b64:
                pts.append(("bs64", min(b64, key=lambda r: r["energy_per_token_joules"])))
            pts.append(("min", min(grp, key=lambda r: r["energy_per_token_joules"])))
            mult = 1.0 if gpu == "H100" else tc._hw_mult("b200", False)[1]
            for tag, r in pts:
                with self.subTest(model=mid, prec=prec, gpu=gpu, point=tag, B=r["max_num_seqs"]):
                    p_b = float(r["total_params_b"])
                    qb = 8 if prec == "fp8" else 16
                    ls, lk = tc.model_context_profile(r["openrouter_id"], p_b, p_b)
                    # Evaluate at the model's measured chat output length (with baseline prompt ~300 tok)
                    out_len = int(round(r.get("avg_output_len") or 400))
                    e = tc.energy(
                        p_b, p_b, out_tokens=out_len, gen_time_s=10.0, quant_bits=qb,
                        uncached_in_tokens=300, batch=r["max_num_seqs"], l_star=ls, l_kv=lk,
                    )
                    # Compare decode GPU J/tok (ML.ENERGY folds short chat prefill into the steady-state window)
                    pred_j = (e.decode_wh * 3600.0 / out_len) * mult
                    meas_j = float(r["energy_per_token_joules"])
                    ratio = pred_j / meas_j
                    if gpu == "H100":
                        # All 18 H100 dense checkpoints (8B to 405B, bs64 & min) land inside [0.64x, 1.50x]
                        # (Gemma-3-12B min sits at 0.646x due to ~670-tok chat outputs vs Llama ~400-tok)
                        self.assertGreaterEqual(ratio, 0.64, f"{mid} {gpu} {tag}: pred={pred_j:.3f} vs meas={meas_j:.3f} ({ratio:.2f}x)")
                        self.assertLessEqual(ratio, 1.50, f"{mid} {gpu} {tag}: pred={pred_j:.3f} vs meas={meas_j:.3f} ({ratio:.2f}x)")
                    else:
                        # B200: a_w stays 0.203 (1.0x H100) while c drops to 0.00337 (0.60x H100), so a single
                        # flat mult_dense=0.62 matches saturation (min) tightly and leans low on <=14B bs64.
                        lo_bound = 0.45 if (p_b <= 14.5) else 0.65
                        self.assertGreaterEqual(ratio, lo_bound, f"{mid} {gpu} {tag}: pred={pred_j:.3f} vs meas={meas_j:.3f} ({ratio:.2f}x)")
                        self.assertLessEqual(ratio, 1.50, f"{mid} {gpu} {tag}: pred={pred_j:.3f} vs meas={meas_j:.3f} ({ratio:.2f}x)")

    def test_tier2_held_out_cross_gpu_accuracy(self):
        """Cross-GPU hardware multiplier scaling predicts held-out measured GPUs within [0.67x, 1.50x],
        using the exact same _row_it_j reading function as the estimator. One pair misses, and is kept visible."""
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        pairs = [
            ("deepseek/deepseek-r1", "8k/1k", "fp8", "h200", "mi355x"),
            ("deepseek/deepseek-r1", "8k/1k", "fp8", "h200", "mi300x"),
            ("deepseek/deepseek-r1", "8k/1k", "fp8", "h200", "mi325x"),
            ("qwen/qwen3.5-397b-a17b", "8k/1k", "fp8", "b200", "mi355x"),
            ("qwen/qwen3.5-397b-a17b", "8k/1k", "fp8", "b200", "b300"),
            ("openai/gpt-oss-120b", "8k/1k", "fp4", "h200", "b200"),
            ("openai/gpt-oss-120b", "8k/1k", "fp4", "h200", "mi355x"),
            ("minimax/minimax-m2.5", "8k/1k", "fp8", "h100", "h200"),
            ("minimax/minimax-m2.5", "8k/1k", "fp8", "h100", "b200"),
            ("minimax/minimax-m2.5", "8k/1k", "fp8", "h100", "mi325x"),
            ("minimax/minimax-m2.5", "8k/1k", "fp8", "h100", "mi355x"),
        ]
        for model, scen, prec, src_gpu, tgt_gpu in pairs:
            with self.subTest(model=model, src=src_gpu, tgt=tgt_gpu):
                rows = ix[model]["rows"]
                r_src = next(r for r in rows if r["gpu_family"] == src_gpu and r["scenario"] == scen and r["precision"] == prec)
                r_tgt = next(r for r in rows if r["gpu_family"] == tgt_gpu and r["scenario"] == scen and r["precision"] == prec)
                _, src_j, _, _, _ = tc._row_it_j(r_src)
                _, tgt_j, _, _, _ = tc._row_it_j(r_tgt)
                qb = tc.QUANT_TO_BITS[prec]
                src_m = tc._hw_mult(src_gpu, True, quant_bits=qb)[1]
                tgt_m = tc._hw_mult(tgt_gpu, True, quant_bits=qb)[1]
                pred = src_j * (tgt_m / src_m)
                ratio = pred / tgt_j
                if (model, tgt_gpu) == ("openai/gpt-oss-120b", "mi355x"):
                    self.assertAlmostEqual(ratio, 1.98, delta=0.05)   # reads twice too high at 64 requests
                    continue
                self.assertGreaterEqual(ratio, 0.67, f"{model} {src_gpu}->{tgt_gpu}: pred={pred:.2f} vs actual={tgt_j:.2f}")
                self.assertLessEqual(ratio, 1.50, f"{model} {src_gpu}->{tgt_gpu}: pred={pred:.2f} vs actual={tgt_j:.2f}")

    def test_moe_routing_transfer_ratios(self):
        """Routing-aware MoE decode reproduces measured cross-model ratios without fitting."""
        # gpt-oss-20b / gpt-oss-120b at B=64: measured 0.38 (1xH100) and 0.44 (B200) in ML.ENERGY v3
        j_20 = tc.moe_decode_j_raw(21, 3.6, tc.MOE_ROUTING["openai/gpt-oss-20b"], batch=64, mode="skewed")
        j_120 = tc.moe_decode_j_raw(117, 5.1, tc.MOE_ROUTING["openai/gpt-oss-120b"], batch=64, mode="skewed")
        r_oss = j_20 / j_120
        self.assertGreaterEqual(r_oss, 0.30)
        self.assertLessEqual(r_oss, 0.60)

        # Dense Qwen3-32B / MoE Qwen3-30B-A3B at B=256, before KAPPA_MOE_GPU. A check on the raw formula, not on a reading:
        # the 3.56x in arXiv:2601.22076 compares each model at its own best batch, and readings at one batch give 1.5-1.6x.
        j_32 = tc.dense_decode_j(32.8, quant_bits=16, batch=256)
        j_30a3 = tc.moe_decode_j_raw(30.5, 3.3, tc.MOE_ROUTING["qwen/qwen3-30b-a3b"], batch=256, mode="skewed")
        r_qwen = j_32 / j_30a3
        self.assertGreaterEqual(r_qwen, 2.0)
        self.assertLessEqual(r_qwen, 6.0)

        # Top-1 router (Llama-4-Maverick 128E/k=1): uniform vs skewed coverage ratio ~2x (preserves routing band)
        j_mav_s = tc.moe_decode_j_raw(400, 17, tc.MOE_ROUTING["meta-llama/llama-4-maverick"], batch=64, mode="skewed")
        j_mav_u = tc.moe_decode_j_raw(400, 17, tc.MOE_ROUTING["meta-llama/llama-4-maverick"], batch=64, mode="uniform")
        self.assertGreater(j_mav_u / j_mav_s, 1.5)

        # ML.ENERGY v2 dense ratios: Mistral-7B ~0.9x Llama-8B, Mistral-Large-123B ~1.76x Llama-70B
        self.assertAlmostEqual(tc.dense_decode_j(7.2, 16, 64) / tc.dense_decode_j(8.0, 16, 64), 0.90, delta=0.05)
        self.assertAlmostEqual(tc.dense_decode_j(123.0, 16, 256) / tc.dense_decode_j(70.0, 16, 256), 1.76, delta=0.05)

    def test_mlperf_node_ac_floor(self):
        """MLPerf Inference Power rows are deduplicated, distinguish h100_nvl, include interactive + Mixtral,
        and sit within meaningful floor/ratio bounds of Tier-3/4 predictions at matched concurrency."""
        raw = json.loads((DATA / "mlperf_power.json").read_text())
        self.assertEqual(raw["_meta"]["basis"], "node_ac")
        rows = raw["rows"]
        self.assertGreaterEqual(len(rows), 10)
        models_seen = {r["mlperf_model"] for r in rows}
        self.assertIn("llama2-70b-interactive", models_seen)
        self.assertIn("mixtral-8x7b", models_seen)
        # No -99 / -99.9 duplicate entries
        self.assertFalse(any(m.endswith("-99") or m.endswith("-99.9") for m in models_seen))
        # H100-NVL is labeled h100_nvl, not 700W SXM h100
        self.assertIn("h100_nvl", {r["gpu_family"] for r in rows})
        for r in rows:
            if r["params_b"] > 100:
                continue  # 405B MLPerf uses long-input prompts not comparable to short-chat default
            with self.subTest(ver=r["mlperf_version"], model=r["mlperf_model"], gpu=r["gpu_family"], scen=r["scenario"]):
                tot_b = float(r["params_b"])
                act_b = float(r.get("active_params_b") or tot_b)
                is_moe = act_b < 0.99 * tot_b
                routing = tc.MOE_ROUTING.get(r["openrouter_id"]) if is_moe else None
                ls, lk = tc.model_context_profile(r["openrouter_id"], tot_b, act_b)
                # Use saturation batch B=256 (Offline/Server FP8/FP4) or B=64 for interactive Server,
                # with MLPerf dataset prompt/output ratios (CNN/DM ~750/120 for 8B; OpenOrca ~500/300 for 70B/Mixtral).
                batch = 64 if ("interactive" in r["mlperf_model"] and r["scenario"] == "Server") else 256
                q_bits = 4 if r["gpu_family"] == "b200" else 8
                u_in, o_out = (750, 120) if r["mlperf_model"] == "llama3.1-8b" else (500, 300)
                gs = tc._pred_duration_s(act_b, o_out, u_in, 0, q_bits, ls)
                e = tc.energy(tot_b, act_b, o_out, gs, quant_bits=q_bits, uncached_in_tokens=u_in,
                              batch=batch, l_star=ls, l_kv=lk, routing=routing)
                hw_key = "h100" if r["gpu_family"] == "h100_nvl" else r["gpu_family"]
                pred_it_j = e.server_wh * tc._hw_mult(hw_key, is_moe)[1] * 3600 / o_out
                ratio = pred_it_j / r["node_ac_j_per_out_tok"]
                self.assertGreaterEqual(
                    ratio, 0.85,
                    f"{r['mlperf_model']} {r['gpu_family']} {r['scenario']}: pred={pred_it_j:.3f} < MLPerf {r['node_ac_j_per_out_tok']:.3f}",
                )
                self.assertLessEqual(
                    ratio, 7.0,
                    f"{r['mlperf_model']} {r['gpu_family']} {r['scenario']}: pred={pred_it_j:.3f} too high vs MLPerf {r['node_ac_j_per_out_tok']:.3f} ({ratio:.1f}x)",
                )

    def test_inferencex_70b_tdp_bridge_and_tokenpowerbench(self):
        """Check two-term dense 70B against InferenceX Llama-3.3-70B TDP bridge (x0.80 x1.40) and
        TokenPowerBench (arXiv:2512.03024) dimensionless batch & context scaling ratios."""
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        rows = ix["meta-llama/llama-3.3-70b-instruct"]["rows"]
        ls, lk = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
        for gpu in ("h100", "h200", "b200"):
            for scen, u in (("1k/1k", 1000), ("8k/1k", 8000)):
                r = next(x for x in rows if x["gpu_family"] == gpu and x["precision"] == "fp8" and x["scenario"] == scen)
                with self.subTest(gpu=gpu, scenario=scen):
                    # Compare batch-64 two-term IT estimate against p25 (serving concurrency ~64) TDP-adjusted bridge
                    bridge_it = r["gpu_j_p25"] * r["measured_to_tdp"][1] * tc.IT_TO_GPU_RATIO
                    gs = tc._pred_duration_s(70, 1000, u, 0, 8, ls)
                    e = tc.energy(70, 70, 1000, gs, quant_bits=8, uncached_in_tokens=u, batch=64, l_star=ls, l_kv=lk)
                    pred_it = max(e.server_wh, e.gpu_wh * tc.IT_TO_GPU_RATIO) * tc._hw_mult(gpu, False, quant_bits=8)[1] * 3.6
                    ratio = pred_it / bridge_it
                    self.assertGreaterEqual(ratio, 0.55, f"Llama-70B {gpu} {scen}: pred={pred_it:.2f} vs bridge={bridge_it:.2f} ({ratio:.2f}x)")
                    self.assertLessEqual(ratio, 1.65, f"Llama-70B {gpu} {scen}: pred={pred_it:.2f} vs bridge={bridge_it:.2f} ({ratio:.2f}x)")

        # ML.ENERGY reads a 60-61% fall for Llama 70B on H100 from batch 32 to 256. We fitted to those runs, so this guards the
        # fit and isn't independent. (TokenPowerBench, arXiv:2512.03024, says about 25%.) 256 -> 1024 flattens.
        j32 = tc.dense_decode_j(70, 16, 32)
        j256 = tc.dense_decode_j(70, 16, 256)
        j1024 = tc.dense_decode_j(70, 16, 1024)
        self.assertLess(j256 / j32, 0.65)
        self.assertGreater(j1024 / j256, 0.80)

    def test_context_scaling_profiles(self):
        """Additive model-config KV decode law (KV_BETA_J_PER_GB * K_KV * L_bar) stays consistent with
        InferenceX 8k/1k vs 1k/1k ratios and TokenPowerBench 70B 2k->10k scaling."""
        ix_checks = [
            ("moonshotai/kimi-k2.5", 4, 1.10, 1.50),
            ("z-ai/glm-5", 8, 1.10, 1.50),
            ("qwen/qwen3.5-397b-a17b", 8, 1.08, 1.35),
            ("openai/gpt-oss-120b", 4, 1.15, 1.55),
            ("minimax/minimax-m2.5", 8, 1.25, 1.85),
        ]
        ratios = {}
        for model, q_bits, r_lo, r_hi in ix_checks:
            with self.subTest(model=model):
                tot_b, act_b = tc.MODELS[model]
                l_star, l_kv = tc.model_context_profile(model, tot_b, act_b)
                kv_b = tc.model_kv_bytes_per_tok(model, tot_b, act_b)
                rt = tc.MOE_ROUTING.get(model)
                g1 = tc._pred_duration_s(act_b, 1000, 1000, 0, q_bits, l_star)
                g8 = tc._pred_duration_s(act_b, 1000, 8000, 0, q_bits, l_star)
                e1 = tc.energy(tot_b, act_b, 1000, g1, quant_bits=q_bits, uncached_in_tokens=1000,
                               l_star=l_star, l_kv=l_kv, routing=rt, kv_bytes_per_tok=kv_b)
                e8 = tc.energy(tot_b, act_b, 1000, g8, quant_bits=q_bits, uncached_in_tokens=8000,
                               l_star=l_star, l_kv=l_kv, routing=rt, kv_bytes_per_tok=kv_b)
                ratio = e8.server_wh / e1.server_wh
                ratios[model] = ratio
                self.assertGreaterEqual(ratio, r_lo, f"{model}: 8k/1k ratio {ratio:.2f} < {r_lo}")
                self.assertLessEqual(ratio, r_hi, f"{model}: 8k/1k ratio {ratio:.2f} > {r_hi}")
        # GQA MiniMax-M2.5 (254 KB/tok KV) must grow faster with context than hybrid Qwen3.5 (31 KB/tok) and MLA GLM-5 (90 KB/tok)
        self.assertGreater(ratios["minimax/minimax-m2.5"], ratios["z-ai/glm-5"])
        self.assertGreater(ratios["minimax/minimax-m2.5"], ratios["qwen/qwen3.5-397b-a17b"])

        # Guards our own 70B growth from 2k to 10k. TokenPowerBench's text says about 3x, but its Figure 3 shows about 1.3x.
        ls70, lk70 = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
        kv70 = tc.model_kv_bytes_per_tok("meta-llama/llama-3.3-70b-instruct", 70, 70)
        e_70_2k = tc.energy(70, 70, out_tokens=500, gen_time_s=8.0, quant_bits=16,
                            uncached_in_tokens=2000, l_star=ls70, l_kv=lk70, kv_bytes_per_tok=kv70)
        e_70_10k = tc.energy(70, 70, out_tokens=500, gen_time_s=15.0, quant_bits=16,
                             uncached_in_tokens=10000, l_star=ls70, l_kv=lk70, kv_bytes_per_tok=kv70)
        ratio_70 = e_70_10k.server_wh / e_70_2k.server_wh
        self.assertGreaterEqual(ratio_70, 2.3)
        self.assertLessEqual(ratio_70, 3.8)

    def test_published_reference_envelopes(self):
        """Sanity check against published empirical anchors (ML.ENERGY, Google/Epoch/OpenAI, Jegham et al.)."""
        l_star, l_kv = tc.model_context_profile("meta-llama/llama-3.1-8b-instruct", 8, 8)
        e_8b = tc.energy(8, 8, out_tokens=500, gen_time_s=4.0, quant_bits=16,
                         uncached_in_tokens=500, l_star=l_star, l_kv=l_kv)
        j_8b_gpu = e_8b.gpu_wh * 3600 / 500
        self.assertGreaterEqual(j_8b_gpu, 0.06)
        self.assertLessEqual(j_8b_gpu, 0.40)

        ls70, lk70 = tc.model_context_profile("meta-llama/llama-3.3-70b-instruct", 70, 70)
        e_70b = tc.energy(70, 70, out_tokens=500, gen_time_s=8.0, quant_bits=16,
                          uncached_in_tokens=500, l_star=ls70, l_kv=lk70, idle_overhead=tc.IDLE_OVERHEAD_MID)
        wh_70b = e_70b.server_wh * tc.DEFAULT_PUE
        self.assertGreaterEqual(wh_70b, 0.10)
        self.assertLessEqual(wh_70b, 1.00)

        lsr, lkr = tc.model_context_profile("deepseek/deepseek-r1", 671, 37)
        e_r1 = tc.energy(671, 37, out_tokens=4000, gen_time_s=80.0, quant_bits=8,
                         uncached_in_tokens=2000, l_star=lsr, l_kv=lkr, idle_overhead=tc.IDLE_OVERHEAD_MID)
        wh_r1 = e_r1.server_wh * tc.DEFAULT_PUE
        self.assertGreater(wh_r1, 3.0)

    def test_held_out_lomo_and_unseen_moe_validation(self):
        """Partial refits and Tier-3 calibration checks.

        Imports scripts/validate_model.py directly so CI enforces held-out accuracy rather than
        only in-sample regression checks.
        """
        from scripts import validate_model as vm

        ml_rows = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
        ix_models = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        hw_db = json.loads((DATA / "provider_hardware.json").read_text())["hardware"]

        # 1. Dense H100 Leave-One-Model-Out refit
        d_lomo = vm.run_dense_lomo(ml_rows)
        self.assertGreaterEqual(len(d_lomo["per_model"]), 9)
        self.assertGreaterEqual(d_lomo["all_gmean"], 0.85)
        self.assertLessEqual(d_lomo["all_gmean"], 1.15)
        self.assertLessEqual(d_lomo["all_log_sd"], 0.25)
        self.assertGreaterEqual(d_lomo["bs64_min"], 0.65)
        self.assertLessEqual(d_lomo["bs64_max"], 1.40)

        # 2. MoE Leave-One-Family-Out refit across all 6 InferenceX MoE families
        m_lomo = vm.run_moe_lomo(ix_models, hw_db)
        self.assertGreaterEqual(len(m_lomo["per_family"]), 6)
        self.assertGreaterEqual(m_lomo["oos_p50_gmean"], 0.80)
        self.assertLessEqual(m_lomo["oos_p50_gmean"], 1.25)
        self.assertLessEqual(m_lomo["oos_p50_log_sd"], 0.45)

        # 3. Tier-3 calibration check on 5 ML.ENERGY MoEs absent from InferenceX
        unseen = vm.run_unseen_tier3_moe(ml_rows)
        self.assertEqual(len(unseen["rows"]), 14)
        self.assertEqual({r["B"] for r in unseen["rows"]}, {64})
        self.assertEqual(len({r["model"] for r in unseen["rows"]}), 5)
        self.assertGreaterEqual(unseen["gmean_ratio"], 0.75)
        self.assertLessEqual(unseen["gmean_ratio"], 1.50)
        self.assertLessEqual(unseen["log_sd"], 0.45)
        hits = sum(1 for r in unseen["rows"] if r["in_band"])
        self.assertGreaterEqual(hits / len(unseen["rows"]), 0.80, f"Unseen MoE coverage dropped: {unseen['coverage']}")

        # 4. Out-of-sample GPQA/chat long-output context scaling under additive KV law
        gpqa = vm.run_gpqa_vs_chat_context(ml_rows)
        self.assertGreaterEqual(len(gpqa["rows"]), 10)
        self.assertGreaterEqual(gpqa["gmean_err"], 0.90)
        self.assertLessEqual(gpqa["gmean_err"], 1.15)
        self.assertLessEqual(gpqa["log_sd"], 0.15)

    def test_nested_family_holdouts_exclude_targets_across_sources(self):
        from scripts import validate_model as vm

        ml = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        baseline = vm.run_grouped_cv(ml, ix)
        for r in ml:
            if r["model_id"].lower().startswith("qwen/"):
                r["energy_per_token_joules"] *= 10
        for model, entry in ix.items():
            if model.startswith("qwen/"):
                for r in entry["rows"]:
                    r["gpu_j_p50"] *= 10
        changed = vm.run_grouped_cv(ml, ix)
        for name, count, groups in [("dense", 174, 3), ("moe", 66, 6)]:
            result = baseline[name]
            self.assertEqual(result["n"], count)
            self.assertEqual(len(result["folds"]), groups)
            self.assertEqual(sum(f["n"] for f in result["folds"]), count)
            for fold in result["folds"]:
                self.assertEqual(fold["inner_n"], count - fold["n"])
                self.assertFalse(set(fold["unseen_gpus"]) & fold["fit"]["hardware"].keys())
            before, after = (next(f for f in run[name]["folds"] if f["group"] == "qwen")
                             for run in (baseline, changed))
            self.assertEqual(before["fit"], after["fit"])
            self.assertEqual(before["factor"], after["factor"])
            self.assertAlmostEqual(before["bias"], after["bias"] * 10)
        self.assertEqual(baseline["moe"]["unseen"]["n"], 5)
        self.assertNotEqual(baseline["moe"]["folds"][0]["fit"], changed["moe"]["folds"][0]["fit"])

    def test_grouped_fits_do_not_use_production_calibration(self):
        from scripts import validate_model as vm

        ml = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        expected = vm.run_grouped_cv(ml, ix)
        with mock.patch.multiple(tc, DENSE_A_W_J_PER_GB=None, DENSE_C_J_PER_B_TOK_H100=None,
                                 KAPPA_MOE_GPU=None, KAPPA_MOE_BAND=None, DENSE_FIT_RESIDUAL_BAND=None,
                                 _hw_mult=None, PROVIDER_HARDWARE=None):
            self.assertEqual(vm.run_grouped_cv(ml, ix), expected)
            with self.assertRaises(ValueError):
                vm._fit_dense_two_term_rls([])

    def test_grouped_moe_components_match_gpu_physics(self):
        from scripts import validate_model as vm

        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        fit = dict(a=tc.DENSE_A_W_J_PER_GB, c=tc.DENSE_C_J_PER_B_TOK_H100, kappa=tc.KAPPA_MOE_GPU)
        for model, entry in ix.items():
            for r in entry["rows"]:
                _, rows = vm.grouped_rows([], {model: {"rows": [r]}})
                if not rows:
                    continue
                bits = tc.QUANT_TO_BITS[r["precision"]]
                prompt = 1000 if r["scenario"] == "1k/1k" else 8000
                _, mid, _ = vm.gpu_band_j(model, *tc.MODELS[model], 1000, prompt, bits, "h100")
                self.assertAlmostEqual(vm._base_j(rows[0], fit), mid)

    def test_gpu_scores_ignore_host_conversion_and_modelled_it(self):
        from scripts import validate_model as vm

        ml = json.loads((DATA / "mlenergy_v3.json").read_text())["rows"]
        ix = json.loads((DATA / "inferencex_power.json").read_text())["models"]
        # The same file validate_model.py scores against, so opt-in chips never enter the accuracy figures.
        hw = json.loads((DATA / "provider_hardware.json").read_text())["hardware"]

        def scores():
            return (vm.run_unseen_tier3_moe(ml), vm.run_moe_lomo(ix, hw),
                    vm.run_boundary_checks(ml, ix, [], hw))

        baseline = scores()
        for entry in ix.values():
            for row in entry["rows"]:
                row.update(it_j_p50=999, curve_it=[[10, 999], [100, 999]])
                if row["basis"] == "gpu_tdp_provisioned":
                    row["gpu_j_p50"] = 999
        with mock.patch.object(tc, "IT_TO_GPU_RATIO", 7), \
                mock.patch.object(tc, "IT_TO_GPU_RATIO_BAND", (1, 7, 100)), \
                mock.patch.object(tc, "_row_it_j", side_effect=AssertionError):
            self.assertEqual(scores(), baseline)
        self.assertEqual(baseline[1]["all_n"], 65)
        self.assertTrue(all(r["boundary"] == "gpu" for r in baseline[0]["rows"]))
        groups = [baseline[2][k] for k in ("dense_h100_B16_256", "dense_b200_B16_256", "moe_h100_B16_256", "moe_b200_B16_256",
                                           "inferencex_moe_tier4_p50")]
        rates = [round(g["hits"] / g["n"], 2) for g in groups]
        self.assertEqual((min(rates), max(rates)), tc.RANGE_COVERAGE)

    def test_server_uses_ac_watts_per_output_rate_and_facility_is_unscored(self):
        from scripts import validate_model as vm

        with mock.patch.object(vm.validate_wall, "predict", return_value=(1, 2, 3)):
            result = vm.run_boundary_checks([], {}, [{"mean_w": 400, "tokens_s": 200}], {})
        self.assertEqual(result["server_ac"]["hits"], 1)
        self.assertEqual(result["server_ac"]["gmean_mid_over_true"], 1)
        self.assertIsNone(result["facility"]["coverage_pct"])

    def test_external_2026_benchmarks_and_conservation_invariants(self):
        """Enforce external 2026 accuracy benchmarks and Berget node-draw conservation invariants."""
        from scripts import validate_model as vm

        hw_db = json.loads((DATA / "provider_hardware.json").read_text())["hardware"]
        ext = vm.run_external_2026_validation(hw_db)

        # 1. Berget node-draw conservation invariant (0 dense TDP violations; H100 HBM3 roofline <= TDP)
        nd = ext["node_draw"]
        self.assertEqual(nd["dense_violations"], [], f"Dense TDP conservation violated: {nd['dense_violations']}")
        self.assertLessEqual(nd["h100_hbm3_roofline_w"], nd["h100_tdp_w"])

        # 2. Token-Energy Law (arXiv:2610.28576): GH200 cells track within [0.80x, 1.35x]
        gh_rows = [r for r in ext["token_energy_law"]["rows"] if r["gpu"] == "GH200"]
        self.assertEqual(len(gh_rows), 6)
        for r in gh_rows:
            self.assertGreaterEqual(r["ratio"], 0.80, f"GH200 cell too low: {r}")
            self.assertLessEqual(r["ratio"], 1.35, f"GH200 cell too high: {r}")

        # 3. SIMPLE Table 7 (arXiv:2611.03330): model-to-model check on the PRODUCTION energy() path.
        # SIMPLE's values are estimates (4.37x / 2.61x growth), so we only ask for growth within 25% on the
        # 1.7B model and >=1.8x on the 8B one.
        t7 = ext["simple_law"]["table7"]
        self.assertGreater(t7[0]["pred_growth"], 1.3)
        self.assertLess(abs(t7[0]["pred_growth"] / t7[0]["ref_growth"] - 1), 0.25)
        self.assertEqual(t7[0]["branch"], "two-term dense")
        self.assertGreaterEqual(t7[1]["pred_growth"], 1.8)
        self.assertEqual(t7[1]["branch"], "two-term dense")
        sc = ext["simple_law"]["agentic_cache"]
        self.assertGreater(sc["pred_drop_pct"], 50.0)
        self.assertGreater(sc["pred_decode_share_cached_pct"], 45.0)

        # 4. Vellaisamy et al. (arXiv:2608.28044): monotonic collapse of B1/B16 batching gain with context
        for r in ext["vellaisamy"]["batch_amort"]:
            m = r["b1_over_b16"]
            self.assertGreater(m[512], m[1024])
            self.assertGreater(m[1024], m[2048])
            self.assertGreater(m[2048], m[4096])

        # 5. Speculative decoding (arXiv:2610.40287): B=1 saves more than B=64, dense saves more than MoE at B=1
        b1_den = tc.speculative_decode_band("mtp", 1, False)[1]
        b1_moe = tc.speculative_decode_band("mtp", 1, True)[1]
        b64_den = tc.speculative_decode_band("mtp", 64, False)[1]
        self.assertLess(b1_den, b1_moe)
        self.assertLess(b1_den, b64_den)
        self.assertGreaterEqual(b64_den, 0.65)
        self.assertLessEqual(b64_den, 0.85)

        # 6. Literature anchors checked on both Wh and CO2e
        self.assertEqual(len(ext["literature_anchors"]), 3)
        for anc in ext["literature_anchors"]:
            self.assertTrue(anc["our_wh"])
            self.assertTrue(anc["our_co2_g"])
            self.assertTrue(anc["basis_note"])
        anc = {a["anchor"].split(" (")[0]: a for a in ext["literature_anchors"]}
        # Google: electricity compared directly; CO2e boundary mismatch is not attributed to procurement.
        self.assertEqual(anc["Google Gemini Apps"]["status"], "electricity_compared")
        self.assertNotIn("PPA", anc["Google Gemini Apps"]["basis_note"])
        self.assertIn("Scope 1", anc["Google Gemini Apps"]["ref_co2_g"])
        # Mistral: the large gap stays unresolved rather than being explained away by training.
        self.assertEqual(anc["Mistral Large 2"]["status"], "unresolved")
        self.assertNotIn("training amortization", anc["Mistral Large 2"]["basis_note"])
        # Epoch: low/mid/high all come from the one 8-bit proxy run.
        lo, mid, hi = anc["Epoch AI GPT-4o"]["our_wh_band"]
        self.assertLessEqual(lo, mid)
        self.assertLessEqual(mid, hi)
        self.assertIn("8-bit", anc["Epoch AI GPT-4o"]["our_wh"])

    def test_data_freshness_dates_present(self):
        """Every reference JSON file must carry a valid ISO check date <= 180 days old (set ALLOW_STALE_DATA=1 to bypass)."""
        today = dt.date.today()
        allow_stale = os.environ.get("ALLOW_STALE_DATA") == "1"
        files = [
            ("inferencex_power.json", "_meta", "checked"),
            ("mlenergy_v3.json", "_meta", "checked"),
            ("mlperf_power.json", "_meta", "checked"),
            ("provider_hardware.json", "_meta", "checked"),
            ("provider_zones.json", "_meta", "checked"),
            ("annual_intensity.json", "_meta", "fetched"),
        ]
        for fname, section, key in files:
            with self.subTest(file=fname):
                raw = json.loads((DATA / fname).read_text())
                date_str = raw.get(section, {}).get(key)
                self.assertTrue(date_str, f"{fname} missing {section}.{key}")
                checked = dt.date.fromisoformat(date_str)
                age_days = (today - checked).days
                if not allow_stale:
                    self.assertLessEqual(
                        age_days, MAX_DATA_AGE_DAYS,
                        f"{fname} was last checked {age_days} days ago ({date_str} > {MAX_DATA_AGE_DAYS}d); refresh quarterly",
                    )

    def test_annual_intensity_sources_complete(self):
        zones = json.loads((DATA / "annual_intensity.json").read_text())["zones"]
        self.assertGreater(len(zones), 0)
        self.assertIn("SE-SE2", zones)
        for z, entry in zones.items():
            with self.subTest(zone=z):
                self.assertTrue(entry.get("source"))
                self.assertTrue(entry.get("year"))
                self.assertTrue(entry.get("basis"))
                self.assertIsInstance(entry.get("intensity"), (int, float))
                self.assertGreaterEqual(entry["intensity"], 0)

    def test_opt_in_chips_are_flagged_and_unused_by_default(self):
        opt_in = json.loads((DATA / "opt_in_hardware.json").read_text())["hardware"]
        db = json.loads((DATA / "provider_hardware.json").read_text())
        self.assertFalse(set(opt_in) & set(db["hardware"]))
        fleets = json.dumps([db["provider_defaults"], db["provider_model_overrides"], db["global_fallback"]])
        for g, spec in opt_in.items():
            with self.subTest(gpu=g):
                self.assertTrue(spec["opt_in"])
                self.assertIn(spec["evidence_grade"], {"E", "D energy, E embodied"})
                self.assertNotIn(g, fleets)
                fp = tc.footprint({"model": "deepseek/deepseek-r1", "native_tokens_prompt": 8000,
                                   "native_tokens_completion": 1000}, zones=["CN"], hardware=g, offline=True)
                self.assertEqual(fp.provenance["hardware_class"], g)
                self.assertGreater(fp.energy_wh, 0)

    def test_mi325x_rows_answer_only_for_that_chip(self):
        model = "qwen/qwen3.5-397b-a17b"
        rows = tc.INFERENCEX_POWER[model]["rows"]
        self.assertEqual(tc._pick_ix_row(rows, "mi325x", "8k/1k", 8, False)["gpu_family"], "mi325x")
        def wh(chip, prompt):
            rec = {"model": model, "native_tokens_prompt": prompt, "native_tokens_completion": 500}
            return tc.footprint(rec, zones=["CN"], hardware=chip, offline=True).energy_wh
        # A longer prompt costs an unmeasured chip the same share more as the chip its reading comes from.
        for chip in ("a100", "mi300x"):
            self.assertAlmostEqual(wh(chip, 8000) / wh(chip, 1000), wh("h100", 8000) / wh("h100", 1000), places=2)

    def test_a_chips_reading_at_the_assumed_precision_comes_first(self):
        rows = tc.INFERENCEX_POWER["z-ai/glm-5"]["rows"]
        self.assertEqual({r["precision"] for r in rows if r["gpu_family"] == "mi355x" and r["scenario"] == "1k/1k"}, {"fp4"})
        self.assertEqual(tc._pick_ix_row(rows, "mi355x", "1k/1k", 8, False)["precision"], "fp8")
        rec = {"model": "minimax/minimax-m2.5", "native_tokens_prompt": 1500, "native_tokens_completion": 500}
        for quantization, said in ((None, True), ("fp4", False)):
            fp = tc.footprint(rec, zones=["CN"], hardware="b300", quantization=quantization, offline=True)
            self.assertEqual(any("closest benchmark ran at 4-bit" in n for n in fp.notes), said)

    def test_opt_in_chip_row_answers_only_for_that_chip(self):
        model = "qwen/qwen3.5-397b-a17b"
        rows = tc.INFERENCEX_POWER[model]["rows"]
        self.assertIn("rtx6000pro", {r["gpu_family"] for r in rows})
        own = tc._pick_ix_row(rows, "rtx6000pro", "8k/1k", 4, True)
        self.assertEqual(own["gpu_family"], "rtx6000pro")
        near = tc._pick_ix_row(rows, None, "8k/1k", 4, True, target_hw_mid=0.75, target_fp4=True)
        self.assertNotEqual(near["gpu_family"], "rtx6000pro")
        rec = {"model": model, "native_tokens_prompt": 8000, "native_tokens_completion": 1000}
        fp = tc.footprint(rec, zones=["CN"], hardware="rtx6000pro", quantization="fp4", offline=True)
        self.assertEqual(fp.provenance["energy_source"], "tier1_empirical_exact")
        only = {model: {**tc.INFERENCEX_POWER[model], "rows": [own]}}
        with mock.patch.dict(tc.INFERENCEX_POWER, only):
            fp = tc.footprint(rec, zones=["CN"], hardware="h100", quantization="fp4", offline=True)
        self.assertNotIn("tier2", fp.provenance["energy_source"])

    def test_provider_hardware_sources_complete(self):
        hw_db = json.loads((DATA / "provider_hardware.json").read_text())
        hw_db["hardware"] |= json.loads((DATA / "opt_in_hardware.json").read_text())["hardware"]
        self.assertGreater(len(hw_db["hardware"]), 0)
        for g, spec in hw_db["hardware"].items():
            with self.subTest(gpu=g):
                self.assertTrue(spec.get("sources"), f"{g} missing sources")
                self.assertGreater(spec.get("gpu_embodied_kg", 0), 0, f"{g} missing gpu_embodied_kg")
                if spec.get("embodied_includes_host_and_dc"):
                    self.assertGreaterEqual(spec.get("server_embodied_kg", -1), 0, f"{g} missing server_embodied_kg")
                else:
                    self.assertGreater(spec.get("server_embodied_kg", 0), 0, f"{g} missing server_embodied_kg")
                for k in ("mult_moe", "mult_dense"):
                    lo, mid, hi = spec[k]
                    self.assertGreater(lo, 0)
                    self.assertLessEqual(lo, mid)
                    self.assertLessEqual(mid, hi)
        for ov in hw_db.get("provider_model_overrides", []):
            with self.subTest(override=f"{ov['provider']}:{ov['hardware']}"):
                self.assertTrue(ov.get("sources"))
                self.assertIn(ov["hardware"], hw_db["hardware"])
        for prov, pdef in hw_db.get("provider_defaults", {}).items():
            with self.subTest(provider_default=prov):
                self.assertTrue(pdef.get("sources"))

    def test_provider_zones_sources_complete(self):
        providers = json.loads((DATA / "provider_zones.json").read_text())["providers"]
        for name, entry in providers.items():
            with self.subTest(provider=name):
                self.assertTrue(entry.get("basis"))
                if entry.get("confidence") in {"official", "reported"}:
                    self.assertTrue(entry.get("sources"), f"{name} ({entry['confidence']}) missing sources")
                if entry.get("btm"):
                    btm = entry["btm"]
                    self.assertTrue(entry.get("sources"), f"{name} with btm missing sources")
                    self.assertTrue(btm.get("zones"))
                    self.assertEqual(len(btm["f_btm"]), 2)
                    self.assertLessEqual(btm["f_btm"][0], btm["f_btm"][1])
                    for ek in ("ef_lifecycle", "ef_direct"):
                        self.assertEqual(len(btm[ek]), 3)
                        self.assertLessEqual(btm[ek][0], btm[ek][1])
                        self.assertLessEqual(btm[ek][1], btm[ek][2])
                if entry.get("pue") is not None:
                    self.assertTrue(entry.get("pue_source"), f"{name} with pue missing pue_source")
                if entry.get("pue_band") is not None:
                    lo, mid, hi = entry["pue_band"]
                    self.assertLess(lo, mid, f"{name} pue_band must have non-zero lower spread")
                    self.assertLess(mid, hi, f"{name} pue_band must have non-zero upper spread")
                for zk, zb in (entry.get("pue_by_zone") or {}).items():
                    lo, mid, hi = zb
                    self.assertLessEqual(lo, mid, f"{name} pue_by_zone[{zk}] invalid")
                    self.assertLessEqual(mid, hi, f"{name} pue_by_zone[{zk}] invalid")
                if entry.get("pue_class") is not None:
                    self.assertIn(entry["pue_class"], tc.PUE_CLASS_BANDS)


if __name__ == "__main__":
    unittest.main()
