#!/usr/bin/env python3
"""Zero-dollar Performance vs. CO2e Pareto frontier study on SWE-bench Verified.

Uses public MIT-licensed SWE-bench Verified (`mini-SWE-agent` bash-only)
evaluation metadata and per-turn S3 trajectory logs — zero API spend — to:
  1. Replay exact turn-by-turn token usage (prompt, cached, output, reasoning)
     through `token_carbon.estimate_it_energy()` for 10 open-weight models
     spanning 24B dense to 1T/32B MoE (56% to 76% resolve rate).
  2. Compare Resolve Rate vs. gCO2e per task, gCO2e per solved task, and
     USD per task (including 5 closed frontier anchors on the Cost/Token axes).
  3. Identify the exact Carbon vs. Cost Pareto frontiers under standardized
     deployment (H200 FP8 on US-PJM & FI) and actual logged providers.
  4. Evaluate real empirical 2-stage escalation cascades on the exact same
     100 SWE-bench Verified instances.

Usage:
  python3 scripts/pareto_study.py --fetch          # fetch & cache 100-instance sample
  python3 scripts/pareto_study.py                  # offline analysis from cache
  python3 scripts/pareto_study.py --write-report   # regenerate report + SVG chart
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gzip
import http.client
import json
import math
from pathlib import Path
import random
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import grid
import token_carbon as tc

DATA_PATH = ROOT / "data" / "swebench_pareto_sample.json.gz"
LEGACY_DATA_PATH = ROOT / "data" / "swebench_pareto_sample.json"
REPORT_PATH = ROOT / "reports" / "Performance vs CO2e Pareto.md"
SVG_PATH = ROOT / "reports" / "pareto_swe_bench.svg"


def load_dataset(path: Path | None = None) -> dict:
    p = path or (DATA_PATH if DATA_PATH.exists() else LEGACY_DATA_PATH)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text())


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum binomial probabilities 2 * sum_{i=0..k} C(n, i) * 0.5^n in log space for numerical safety
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        tail += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n)
    return min(1.0, 2.0 * tail)

LEADERBOARD_URL = (
    "https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/"
    "master/data/leaderboards.json"
)
S3_BASE = "https://swe-bench-submissions.s3.amazonaws.com"

# 10 open-weight models with published parameter counts & exact per-turn usage,
# plus 5 closed frontier anchors (cost/tokens only; CO2e withheld due to
# undisclosed architecture/hardware).
MODEL_SPECS: list[dict] = [
    # --- Open-weight models (exact parameter counts) ---
    {
        "key": "minimax-m2.5",
        "label": "MiniMax M2.5 (high)",
        "short": "MiniMax M2.5",
        "folder": "20260217_mini-v2.0.0_minimax-2-5-high",
        "open_weight": True,
        "tc_model": "minimax/minimax-m2.5",
        "total_b": 230.0,
        "active_b": 10.0,
        "default_provider": "Minimax",
        "default_quant": 8,
        "notes": "Tier-1 InferenceX measured (230B/10B MoE); OpenRouter logged Minimax.",
    },
    {
        "key": "glm-5",
        "label": "GLM 5 (high)",
        "short": "GLM 5",
        "folder": "20260217_mini-v2.0.0_glm-5-high",
        "open_weight": True,
        "tc_model": "z-ai/glm-5",
        "total_b": 744.0,
        "active_b": 40.0,
        "default_provider": "SiliconFlow",
        "default_quant": 8,
        "notes": "Tier-1 InferenceX measured (744B/40B MoE); OpenRouter logged SiliconFlow/Z.AI.",
    },
    {
        "key": "kimi-k2.5",
        "label": "Kimi K2.5 (high)",
        "short": "Kimi K2.5",
        "folder": "20260217_mini-v2.0.0_kimi-k2-5-high",
        "open_weight": True,
        "tc_model": "moonshotai/kimi-k2.5",
        "total_b": 1000.0,
        "active_b": 32.0,
        "default_provider": "Moonshot AI",
        "default_quant": 4,
        "notes": "Tier-1 InferenceX measured (1T/32B MoE, native INT4/FP4); OpenRouter logged Moonshot AI.",
    },
    {
        "key": "deepseek-v3.2",
        "label": "DeepSeek V3.2 (high)",
        "short": "DeepSeek V3.2",
        "folder": "20260217_mini-v2.0.0_deepseek-3-2-high",
        "open_weight": True,
        "tc_model": "deepseek/deepseek-r1",
        "total_b": 671.0,
        "active_b": 37.0,
        "default_provider": "SiliconFlow",
        "default_quant": 8,
        "notes": "Mapped to DeepSeek V3/R1 671B/37B Tier-1 InferenceX row (DSA sparse-attn caveat).",
    },
    {
        "key": "kimi-k2-thinking",
        "label": "Kimi K2 Thinking",
        "short": "Kimi K2 Think",
        "folder": "20251210_mini-v1.17.2_kimi-k2-thinking",
        "open_weight": True,
        "tc_model": "moonshotai/kimi-k2.5",
        "total_b": 1000.0,
        "active_b": 32.0,
        "default_provider": "Moonshot AI",
        "default_quant": 4,
        "notes": "Same 1T/32B MoE architecture as Kimi K2.5 (native INT4/FP4).",
    },
    {
        "key": "minimax-m2",
        "label": "MiniMax M2",
        "short": "MiniMax M2",
        "folder": "20251124_mini-v1.17.0_minimax-m2",
        "open_weight": True,
        "tc_model": "minimax/minimax-m2.5",
        "total_b": 230.0,
        "active_b": 10.0,
        "default_provider": "Novita",
        "default_quant": 8,
        "notes": "Same 230B/10B MoE architecture as MiniMax M2.5; OpenRouter logged Novita.",
    },
    {
        "key": "deepseek-v3.2-reasoner",
        "label": "DeepSeek V3.2 Reasoner",
        "short": "DS-V3.2 Reas.",
        "folder": "20251201_mini-v1.17.1_deepseek-v3.2-reasoner",
        "open_weight": True,
        "tc_model": "deepseek/deepseek-r1",
        "total_b": 671.0,
        "active_b": 37.0,
        "default_provider": "DeepSeek",
        "default_quant": 8,
        "notes": "Direct DeepSeek API (CN grid, explicit prompt_cache_hit_tokens); 671B/37B MoE.",
    },
    {
        "key": "devstral-small-2512",
        "label": "Devstral Small 2 (24B)",
        "short": "Devstral 24B",
        "folder": "20251209_mini-v1.17.2_devstral-small-2512",
        "open_weight": True,
        "tc_model": "mistralai/mistral-small-3.1-24b-instruct",
        "total_b": 24.0,
        "active_b": 24.0,
        "default_provider": "Mistral",
        "default_quant": 8,
        "notes": "24B dense (Tier-4 two-term dense fit). Mistral API omits cached_tokens telemetry.",
    },
    {
        "key": "glm-4.6",
        "label": "GLM 4.6 (T=1)",
        "short": "GLM 4.6",
        "folder": "20251201_mini-v1.17.1_glm-4.6",
        "open_weight": True,
        "tc_model": "z-ai/glm-4.5",
        "total_b": 355.0,
        "active_b": 32.0,
        "default_provider": "Z.AI",
        "default_quant": 8,
        "notes": "355B/32B MoE (same size as GLM-4.5, Tier-3 InferenceX transfer).",
    },
    {
        "key": "devstral-2512",
        "label": "Devstral 2 (123B)",
        "short": "Devstral 123B",
        "folder": "20251209_mini-v1.17.2_devstral-2512",
        "open_weight": True,
        "tc_model": "mistralai/mistral-large-2411",
        "total_b": 123.0,
        "active_b": 123.0,
        "default_provider": "Mistral",
        "default_quant": 8,
        "notes": "123B dense (Tier-4 two-term dense fit). Mistral API omits cached_tokens telemetry.",
    },
    # --- Closed frontier anchors (cost/tokens only; CO2e withheld) ---
    {
        "key": "claude-4.5-opus",
        "label": "Claude 4.5 Opus (high)",
        "short": "Claude 4.5 Opus",
        "folder": "20260217_mini-v2.0.0_claude-4-5-opus-high",
        "open_weight": False,
    },
    {
        "key": "gemini-3-flash",
        "label": "Gemini 3 Flash (high)",
        "short": "Gemini 3 Flash",
        "folder": "20260217_mini-v2.0.0_gemini-3-flash-high",
        "open_weight": False,
    },
    {
        "key": "gpt-5.2",
        "label": "GPT 5.2 (high)",
        "short": "GPT 5.2",
        "folder": "20260217_mini-v2.0.0_gpt-5-2-high",
        "open_weight": False,
    },
    {
        "key": "claude-4.5-sonnet",
        "label": "Claude 4.5 Sonnet (high)",
        "short": "Claude 4.5 Sonnet",
        "folder": "20260217_mini-v2.0.0_claude-4-5-sonnet-high",
        "open_weight": False,
    },
    {
        "key": "gpt-5-mini",
        "label": "GPT 5 mini",
        "short": "GPT 5 mini",
        "folder": "20260217_mini-v2.0.0_gpt-5-mini",
        "open_weight": False,
    },
]

SPEC_BY_KEY = {s["key"]: s for s in MODEL_SPECS}

# Standardized reference grids (direct annual intensities from data/annual_intensity.json)
STD_PUE = 1.20
STD_GRIDS = {
    "US-MIDA-PJM": "US-MIDA-PJM",   # US benchmark datacenter grid (~347 g/kWh)
    "FI": "FI",                     # Clean European grid (~72 g/kWh)
}

# Realistic public-pricing proxy for Devstral (Mistral API reported cost=None in SWE-bench)
# Mistral Devstral 2 / Small 2 public pricing (Dec 2025): Small $0.10/$0.30, 123B $0.40/$2.00 per 1M
FALLBACK_PRICING_PER_M = {
    "devstral-small-2512": (0.10, 0.30),
    "devstral-2512": (0.40, 2.00),
}


_TLS = threading.local()


def _http_get_json(url: str, timeout: int = 25, max_bytes: int = 40_000_000) -> dict:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    conns = getattr(_TLS, "conns", None)
    if conns is None:
        conns = {}
        _TLS.conns = conns
    headers = {"User-Agent": "token-trace/0.3", "Accept-Encoding": "gzip", "Connection": "keep-alive"}
    for attempt in range(2):
        conn = conns.get(host)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=timeout)
            conns[host] = conn
        try:
            deadline = time.monotonic() + timeout
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                resp.read()
                raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
            clen = int(resp.getheader("Content-Length") or 0)
            if clen > max_bytes:
                raise ValueError(f"Oversized payload ({clen} bytes): {path}")
            chunks: list[bytes] = []
            got = 0
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Wall-clock deadline ({timeout}s) exceeded: {path}")
                buf = resp.read(262144)
                if not buf:
                    break
                chunks.append(buf)
                got += len(buf)
                if got > max_bytes:
                    raise ValueError(f"Oversized stream (>{max_bytes} bytes): {path}")
            raw = b"".join(chunks)
            if resp.getheader("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(host, None)
            raise
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(host, None)
            if attempt == 1:
                raise
    raise RuntimeError("unreachable")


def _extract_turn_usage(msg: dict) -> tuple[list[int] | None, str | None, float | None]:
    """Extract [prompt_tokens, cached_tokens, output_tokens, reasoning_tokens], provider, cost."""
    if not isinstance(msg, dict):
        return None, None, None
    u = None
    prov = None
    ex = msg.get("extra")
    if isinstance(ex, dict):
        resp = ex.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            u = resp["usage"]
            p = resp.get("provider")
            if isinstance(p, str) and p:
                prov = p
        elif isinstance(ex.get("usage"), dict):
            u = ex["usage"]
    if u is None and isinstance(msg.get("usage"), dict):
        u = msg["usage"]
    if not u:
        return None, prov, None

    p_tok = u.get("prompt_tokens")
    if p_tok is None:
        p_tok = u.get("input_tokens")
    o_tok = u.get("completion_tokens")
    if o_tok is None:
        o_tok = u.get("output_tokens")
    if p_tok is None or o_tok is None:
        return None, prov, None

    p_tok = int(p_tok)
    o_tok = int(o_tok)

    # Cached tokens: check details dicts and top-level fields
    c_tok = None
    p_det = u.get("prompt_tokens_details") or u.get("input_tokens_details")
    if isinstance(p_det, dict) and p_det.get("cached_tokens") is not None:
        c_tok = int(p_det["cached_tokens"])
    elif u.get("prompt_cache_hit_tokens") is not None:
        c_tok = int(u["prompt_cache_hit_tokens"])
    elif u.get("cache_read_input_tokens") is not None:
        c_tok = int(u["cache_read_input_tokens"])

    # Reasoning tokens
    r_tok = 0
    o_det = u.get("completion_tokens_details") or u.get("output_tokens_details")
    if isinstance(o_det, dict) and o_det.get("reasoning_tokens") is not None:
        r_tok = int(o_det["reasoning_tokens"])

    cost = u.get("cost")
    cost_f = float(cost) if isinstance(cost, (int, float)) else None
    # Use -1 sentinel for c_tok when cache telemetry was omitted (None)
    return [p_tok, (-1 if c_tok is None else min(c_tok, p_tok)), o_tok, min(r_tok, o_tok)], prov, cost_f


def _fetch_one_traj(folder: str, iid: str, open_weight: bool) -> dict | None:
    url = f"{S3_BASE}/bash-only/{folder}/trajs/{iid}/{iid}.traj.json"
    try:
        traj = _http_get_json(url, timeout=15)
    except Exception:
        return None

    turns: list[list[int]] = []
    provs: Counter[str] = Counter()
    cost_sum = 0.0
    cost_seen = False
    for m in traj.get("messages", []):
        tup, prov, c = _extract_turn_usage(m)
        if tup is not None:
            turns.append(tup)
        if prov:
            provs[prov] += 1
        if c is not None:
            cost_sum += c
            cost_seen = True

    info_stats = (traj.get("info") or {}).get("model_stats") or {}
    inst_cost = info_stats.get("instance_cost")
    if inst_cost is None and cost_seen:
        inst_cost = cost_sum

    has_cache_tel = any(t[1] >= 0 for t in turns)
    if open_weight:
        # Replace -1 sentinel with 0 in stored turns; record has_cache_telemetry flag
        clean_turns = [[t[0], max(0, t[1]), t[2], t[3]] for t in turns]
        return {
            "turns": clean_turns,
            "has_cache_telemetry": has_cache_tel,
            "providers": dict(provs),
            "traj_cost": round(float(inst_cost), 6) if inst_cost is not None else None,
        }
    else:
        return {
            "n_turns": len(turns),
            "prompt_tokens": sum(t[0] for t in turns),
            "cached_tokens": sum(max(0, t[1]) for t in turns),
            "output_tokens": sum(t[2] for t in turns),
            "reasoning_tokens": sum(t[3] for t in turns),
            "has_cache_telemetry": has_cache_tel,
            "traj_cost": round(float(inst_cost), 6) if inst_cost is not None else None,
        }


def fetch_dataset(n_instances: int = 100, workers: int = 24) -> dict:
    """Fetch leaderboard metadata + deterministic stratified sample of N trajectories."""
    print("Fetching SWE-bench leaderboards.json ...", file=sys.stderr)
    lb_all = _http_get_json(LEADERBOARD_URL, timeout=30)
    verified = [x for x in lb_all["leaderboards"] if x["name"] == "Verified"][0]
    by_folder = {r["folder"]: r for r in verified["results"] if r.get("folder")}

    # Common 500 Verified instance IDs across all target models
    common_ids: set[str] | None = None
    for spec in MODEL_SPECS:
        row = by_folder.get(spec["folder"])
        if not row or not row.get("per_instance_details"):
            raise RuntimeError(f"Missing leaderboard row for {spec['folder']}")
        ids = set(row["per_instance_details"].keys())
        common_ids = ids if common_ids is None else (common_ids & ids)
    assert common_ids is not None
    sorted_ids = sorted(common_ids)
    # Deterministic evenly-spaced stratified sample across sorted repo__issue IDs
    step = len(sorted_ids) / n_instances
    sample_ids = [sorted_ids[int(i * step)] for i in range(n_instances)]
    print(f"Selected {len(sample_ids)} deterministic stratified instances from {len(sorted_ids)} common Verified IDs.", file=sys.stderr)

    models_out: dict[str, dict] = {}
    for spec in MODEL_SPECS:
        row = by_folder[spec["folder"]]
        pid = row["per_instance_details"]
        print(f"Fetching {len(sample_ids)} trajectories for {spec['label']} ({spec['folder']}) ...", file=sys.stderr, flush=True)

        inst_out: dict[str, dict] = {}
        done_n = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_fetch_one_traj, spec["folder"], iid, spec["open_weight"]): iid
                for iid in sample_ids
            }
            for fut in as_completed(futs):
                iid = futs[fut]
                done_n += 1
                res = fut.result()
                if done_n % 125 == 0:
                    print(f"    ... {done_n}/{len(sample_ids)} ({len(inst_out)} ok)", file=sys.stderr, flush=True)
                lb_inst = pid[iid]
                if res is None:
                    continue
                entry = {
                    "resolved": bool(lb_inst.get("resolved")),
                    "lb_cost": lb_inst.get("cost"),
                    "lb_calls": lb_inst.get("api_calls"),
                    **res,
                }
                inst_out[iid] = entry

        sample_resolved = sum(1 for v in inst_out.values() if v["resolved"])
        print(
            f"  -> fetched {len(inst_out)}/{len(sample_ids)}, "
            f"sample resolved {sample_resolved}/{len(inst_out)} ({100*sample_resolved/max(len(inst_out),1):.1f}%) "
            f"vs full-500 {row['resolved']:.1f}%",
            file=sys.stderr,
            flush=True,
        )
        models_out[spec["key"]] = {
            "label": spec["label"],
            "short": spec["short"],
            "folder": spec["folder"],
            "date": row.get("date"),
            "open_weight": spec["open_weight"],
            "resolved_500_pct": row["resolved"],
            "instance_cost_500": row.get("instance_cost"),
            "instance_calls_500": row.get("instance_calls"),
            "instances": {k: inst_out[k] for k in sample_ids if k in inst_out},
        }

    shared_ids = sorted(set.intersection(*(set(m["instances"].keys()) for m in models_out.values())))
    for m in models_out.values():
        m["instances"] = {iid: m["instances"][iid] for iid in shared_ids}
    sample_ids = shared_ids
    payload = {
        "_meta": {
            "checked": dt.date.today().isoformat(),
            "benchmark": "SWE-bench Verified (mini-SWE-agent bash-only)",
            "source_leaderboard": LEADERBOARD_URL,
            "source_trajectories": f"{S3_BASE}/bash-only/",
            "license": "MIT (SWE-bench / SWE-bench/swe-bench.github.io)",
            "n_common_verified": len(sorted_ids),
            "n_sample": len(sample_ids),
            "sampling_method": "full_500_verified_shared" if len(sample_ids) >= 490 else "deterministic_even_stride_over_sorted_repo_instance_ids",
            "api_spend_usd": 0.0,
        },
        "sample_ids": sample_ids,
        "models": models_out,
    }
    with gzip.open(DATA_PATH, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Wrote {DATA_PATH} ({DATA_PATH.stat().st_size / 1024:.1f} KB)", file=sys.stderr)
    return payload


def _infer_prefix_cache_turns(turns: list[list[int]]) -> list[list[int]]:
    """Infer multi-turn prefix cache hits for APIs that omit cached_tokens telemetry."""
    out: list[list[int]] = []
    prev_ctx = 0
    for p_tok, _c_tok, o_tok, r_tok in turns:
        inferred_c = min(prev_ctx, p_tok) if prev_ctx > 0 else 0
        out.append([p_tok, inferred_c, o_tok, r_tok])
        prev_ctx = p_tok + o_tok
    return out


def _turn_it_wh(spec: dict, turns: list[list[int]], *,
                hardware: str | None, provider: str | None,
                quant_bits: int, quant_source: str = "user",
                serving_regime: str = "single_node") -> tuple[float, float, float, int]:
    """Sum turn-by-turn IT energy (lo, mid, hi) in Wh and return representative energy tier.

    Because prefill (quadratic attention) and decode (additive KV-cache reads) are nonlinear in
    context length, each agent turn is evaluated individually at its true context length.
    """
    if not turns:
        return 0.0, 0.0, 0.0, 5
    lo_sum = mid_sum = hi_sum = 0.0
    tiers: Counter[int] = Counter()
    tc_model = spec["tc_model"]
    tot_b = spec["total_b"]
    act_b = spec["active_b"]
    l_star, _ = tc.model_context_profile(tc_model, tot_b, act_b)

    for p_tok, c_tok, o_tok, _r_tok in turns:
        u_tok = max(0, p_tok - c_tok)
        o_eff = max(1, o_tok)
        gen_s = tc._pred_duration_s(act_b, o_eff, u_tok, c_tok, quant_bits, l_star)
        est = tc.estimate_it_energy(
            tc_model, provider, tot_b, act_b,
            o_eff, u_tok, c_tok, gen_s,
            quant_bits, quant_source, widen_quant=False,
            hardware=hardware, apply_idle=True,
            serving_regime=serving_regime,
        )
        lo_sum += est["it_wh_low"]
        mid_sum += est["it_wh_mid"]
        hi_sum += est["it_wh_high"]
        tiers[est["energy_tier"]] += 1

    rep_tier = tiers.most_common(1)[0][0]
    return lo_sum, mid_sum, hi_sum, rep_tier


def _offline_zone_g(z: str) -> float | None:
    entry = tc.ANNUAL_INTENSITY.get(z)
    if entry and entry.get("intensity") is not None:
        return float(entry["intensity"])
    try:
        rz = grid.resolve_zone(z)
        entry = tc.ANNUAL_INTENSITY.get(rz)
        if entry and entry.get("intensity") is not None:
            return float(entry["intensity"])
    except Exception:
        pass
    return None


def _grid_band_for_provider(provider: str) -> tuple[float, float, float, float, float, float]:
    """Return (g_lo, g_mid, g_hi, pue_lo, pue_mid, pue_hi) using offline annual intensities."""
    pz = tc.provider_zones(provider)
    zones = pz[0] if pz else tc.provider_zones("Chutes")[0]
    z_keys: list[str] = []
    vals: list[float] = []
    for z in zones:
        g = _offline_zone_g(z)
        if g is not None:
            z_keys.append(z)
            vals.append(g)
    if not vals:
        z_keys = [z for z in tc.provider_zones("Chutes")[0] if z in tc.FALLBACK_INTENSITY]
        vals = [float(tc.FALLBACK_INTENSITY[z]) for z in z_keys]
    g_lo = min(vals)
    zw = tc.zone_weights(z_keys, provider)
    g_mid, _ = tc.weighted_zone_mean(z_keys, vals, zw)
    g_hi = max(vals)
    (pue_lo, pue_mid, pue_hi), _pue_src = tc.provider_pue_band(provider)
    return g_lo, g_mid, g_hi, pue_lo, pue_mid, pue_hi


def _combine_co2_g(it_lo: float, it_mid: float, it_hi: float,
                   g_lo: float, g_mid: float, g_hi: float,
                   pue_lo: float, pue_mid: float, pue_hi: float) -> tuple[float, float, float]:
    """Log-RSS operational CO2e (g) matching token_carbon.footprint()."""
    if it_mid <= 0:
        return 0.0, 0.0, 0.0
    factors = [
        (it_lo, it_mid, it_hi),
        (pue_lo, pue_mid, pue_hi),
        (g_lo, g_mid, g_hi),
    ]
    co2_mid = (it_mid / 1000.0) * pue_mid * g_mid
    lo_sq = hi_sq = 0.0
    for f_lo, f_mid, f_hi in factors:
        if f_mid > 0:
            if f_lo > 0 and f_lo < f_mid:
                lo_sq += math.log(f_mid / f_lo) ** 2
            if f_hi > f_mid:
                hi_sq += math.log(f_hi / f_mid) ** 2
    co2_lo = co2_mid * math.exp(-math.sqrt(lo_sq))
    co2_hi = co2_mid * math.exp(math.sqrt(hi_sq))
    return co2_lo, co2_mid, co2_hi


def _pareto_frontier(rows: list[dict], x_key: str, y_key: str) -> list[str]:
    """Return keys of non-dominated points (minimize x_key, maximize y_key)."""
    frontier: list[str] = []
    for r in rows:
        x_r = r.get(x_key)
        y_r = r.get(y_key)
        if x_r is None or y_r is None:
            continue
        dominated = False
        for o in rows:
            if o["key"] == r["key"]:
                continue
            x_o = o.get(x_key)
            y_o = o.get(y_key)
            if x_o is None or y_o is None:
                continue
            if x_o <= x_r and y_o >= y_r and (x_o < x_r or y_o > y_r):
                dominated = True
                break
        if not dominated:
            frontier.append(r["key"])
    return frontier


def _share(r: dict) -> str:
    s = r.get("logged_provider_share_pct")
    return f"{s:.0f}%" if s is not None else "default, no records"


def _cov(r: dict) -> str:
    c = r.get("usage_coverage_pct")
    return f"{c:.1f}%" if c is not None else "n/a"


def analyze(dataset: dict, *, n_boot: int = 2000, boot_seed: int = 42) -> dict:
    """Compute per-model energy, CO2e, cost, Pareto frontiers, and 2-stage cascades."""
    pjm_g = float(tc.ANNUAL_INTENSITY["US-MIDA-PJM"]["intensity"])
    fi_g = float(tc.ANNUAL_INTENSITY["FI"]["intensity"])

    model_rows: list[dict] = []
    per_instance_std: dict[str, dict[str, dict]] = {}

    for spec in MODEL_SPECS:
        key = spec["key"]
        mdat = dataset["models"][key]
        insts = mdat["instances"]
        n = len(insts)
        if n == 0:
            raise ValueError(f"{key}: no instances in the dataset (empty intersection); refusing to report per-task means")
        n_res = sum(1 for v in insts.values() if v["resolved"])
        res_pct = 100.0 * n_res / n if n else 0.0

        # Token & cost stats across sample
        prompt_list = []
        cached_list = []
        output_list = []
        reason_list = []
        turns_list = []
        cost_list = []
        prov_counts: Counter[str] = Counter()
        cost_sources: Counter[str] = Counter()
        cache_tel_count = 0
        calls_logged = calls_with_usage = 0
        n_no_provider = 0

        for iid, v in insts.items():
            if spec["open_weight"]:
                t_list = v["turns"]
                p_tot = sum(t[0] for t in t_list)
                c_tot = sum(t[1] for t in t_list)
                o_tot = sum(t[2] for t in t_list)
                r_tot = sum(t[3] for t in t_list)
                n_t = len(t_list)
                for pk, pv in (v.get("providers") or {}).items():
                    prov_counts[pk] += pv
                if not v.get("providers"):
                    n_no_provider += 1
                if v.get("lb_calls") is not None:
                    calls_logged += int(v["lb_calls"])
                    calls_with_usage += n_t
            else:
                p_tot = v["prompt_tokens"]
                c_tot = v["cached_tokens"]
                o_tot = v["output_tokens"]
                r_tot = v["reasoning_tokens"]
                n_t = v["n_turns"]

            if v.get("has_cache_telemetry"):
                cache_tel_count += 1
            prompt_list.append(p_tot)
            cached_list.append(c_tot)
            output_list.append(o_tot)
            reason_list.append(r_tot)
            turns_list.append(n_t)

            c_val, c_src = v.get("lb_cost"), "leaderboard"
            if c_val is None:
                c_val, c_src = v.get("traj_cost"), "trajectory"
            if c_val is None and key in FALLBACK_PRICING_PER_M:
                pin, pout = FALLBACK_PRICING_PER_M[key]
                c_val, c_src = (p_tot * pin + o_tot * pout) / 1e6, "price_proxy"
            if c_val is not None:
                cost_list.append(float(c_val))
                cost_sources[c_src] += 1

        mean_prompt = sum(prompt_list) / n
        mean_cached = sum(cached_list) / n
        mean_output = sum(output_list) / n
        mean_reason = sum(reason_list) / n
        mean_turns = sum(turns_list) / n
        cache_rate_pct = (100.0 * sum(cached_list) / sum(prompt_list)) if sum(prompt_list) else 0.0
        mean_cost = (sum(cost_list) / len(cost_list)) if cost_list else None
        # Per solved task is undefined when nothing was solved; never divide by a floor.
        cost_per_solved = (sum(cost_list) / n_res) if (cost_list and n_res) else None

        row: dict = {
            "key": key,
            "label": spec["label"],
            "short": spec["short"],
            "open_weight": spec["open_weight"],
            "n": n,
            "n_resolved": n_res,
            "resolved_sample_pct": round(res_pct, 1),
            "resolved_500_pct": round(float(mdat["resolved_500_pct"]), 1),
            "mean_turns": round(mean_turns, 1),
            "mean_prompt_k": round(mean_prompt / 1000.0, 1),
            "mean_cached_k": round(mean_cached / 1000.0, 1),
            "cache_rate_pct": round(cache_rate_pct, 1),
            "has_cache_telemetry": cache_tel_count > 0,
            "mean_output_k": round(mean_output / 1000.0, 2),
            "mean_reason_k": round(mean_reason / 1000.0, 2),
            "mean_cost_usd": round(mean_cost, 4) if mean_cost is not None else None,
            "cost_per_solved_usd": round(cost_per_solved, 4) if cost_per_solved is not None else None,
            # Track the cost source actually used per task, not whether a fallback exists.
            "cost_sources": dict(cost_sources),
            "cost_is_proxy": cost_sources.get("price_proxy", 0) > 0,
            "logged_provider": prov_counts.most_common(1)[0][0] if prov_counts else spec.get("default_provider"),
            "logged_provider_share_pct": (round(100.0 * prov_counts.most_common(1)[0][1] / sum(prov_counts.values()), 1)
                                          if prov_counts else None),
            "instances_without_provider": n_no_provider,
            # Turns with usage records / API calls the leaderboard logged (energy covers recorded turns only).
            "usage_coverage_pct": (round(100.0 * calls_with_usage / calls_logged, 1) if calls_logged else None),
            "calls_logged": calls_logged or None,
            "calls_with_usage": calls_with_usage or None,
        }

        if spec["open_weight"]:
            row["total_b"] = spec["total_b"]
            row["active_b"] = spec["active_b"]
            row["quant_bits"] = spec["default_quant"]
            actual_prov = row["logged_provider"] or spec["default_provider"]
            g_lo_p, g_mid_p, g_hi_p, pue_lo_p, pue_mid_p, pue_hi_p = _grid_band_for_provider(actual_prov)

            std_wh_lo = std_wh_mid = std_wh_hi = 0.0
            act_wh_lo = act_wh_mid = act_wh_hi = 0.0
            ag_wh_lo = ag_wh_mid = ag_wh_hi = 0.0
            inferred_cache_wh_mid = 0.0
            tiers_std: Counter[int] = Counter()
            inst_map: dict[str, dict] = {}

            for iid, v in insts.items():
                turns = v["turns"]
                # 1. Standardized H200 FP8 (or native FP4 for Kimi K2.5), batched shared API (B=64)
                s_lo, s_mid, s_hi, s_tier = _turn_it_wh(
                    spec, turns, hardware="H200", provider=None,
                    quant_bits=spec["default_quant"], quant_source="user",
                    serving_regime="single_node",
                )
                std_wh_lo += s_lo
                std_wh_mid += s_mid
                std_wh_hi += s_hi
                tiers_std[s_tier] += 1

                # 2. Dedicated single-stream agent sensitivity (B=1 + unamortized host/idle; arXiv:2609.29707)
                ag_lo, ag_mid, ag_hi, _ = _turn_it_wh(
                    spec, turns, hardware="H200", provider=None,
                    quant_bits=spec["default_quant"], quant_source="user",
                    serving_regime="agentic_single_stream",
                )
                ag_wh_lo += ag_lo
                ag_wh_mid += ag_mid
                ag_wh_hi += ag_hi

                # 3. Actual provider hardware & grid
                a_lo, a_mid, a_hi, _ = _turn_it_wh(
                    spec, turns, hardware=None, provider=actual_prov,
                    quant_bits=spec["default_quant"], quant_source="openrouter",
                )
                act_wh_lo += a_lo
                act_wh_mid += a_mid
                act_wh_hi += a_hi

                # 3. Prefix-cache sensitivity when telemetry omitted
                if not row["has_cache_telemetry"]:
                    inf_turns = _infer_prefix_cache_turns(turns)
                    _, inf_mid, _, _ = _turn_it_wh(
                        spec, inf_turns, hardware="H200", provider=None,
                        quant_bits=spec["default_quant"], quant_source="user",
                    )
                    inferred_cache_wh_mid += inf_mid
                else:
                    inferred_cache_wh_mid += s_mid

                # Per-instance standardized US-PJM CO2e (mid) & cost for cascade simulation
                c_pjm = (s_mid / 1000.0) * STD_PUE * pjm_g
                c_usd = v.get("lb_cost")
                if c_usd is None:
                    c_usd = v.get("traj_cost")
                if c_usd is None and key in FALLBACK_PRICING_PER_M:
                    pin, pout = FALLBACK_PRICING_PER_M[key]
                    p_t = sum(t[0] for t in turns)
                    o_t = sum(t[2] for t in turns)
                    c_usd = (p_t * pin + o_t * pout) / 1e6
                inst_map[iid] = {
                    "resolved": bool(v["resolved"]),
                    "it_wh_mid": s_mid,
                    "co2_pjm_g": c_pjm,
                    "cost_usd": float(c_usd) if c_usd is not None else 0.0,
                }

            per_instance_std[key] = inst_map

            # Standardized H200 mean per task (US-MIDA-PJM & FI)
            m_wh_lo, m_wh_mid, m_wh_hi = std_wh_lo / n, std_wh_mid / n, std_wh_hi / n
            pjm_lo, pjm_mid, pjm_hi = _combine_co2_g(
                m_wh_lo, m_wh_mid, m_wh_hi, pjm_g, pjm_g, pjm_g, STD_PUE, STD_PUE, STD_PUE
            )
            fi_lo, fi_mid, fi_hi = _combine_co2_g(
                m_wh_lo, m_wh_mid, m_wh_hi, fi_g, fi_g, fi_g, STD_PUE, STD_PUE, STD_PUE
            )

            # Actual provider mean per task
            am_lo, am_mid, am_hi = act_wh_lo / n, act_wh_mid / n, act_wh_hi / n
            prov_lo, prov_mid, prov_hi = _combine_co2_g(
                am_lo, am_mid, am_hi, g_lo_p, g_mid_p, g_hi_p, pue_lo_p, pue_mid_p, pue_hi_p
            )

            # Single-stream dedicated agent sensitivity (H200, US-PJM)
            agm_lo, agm_mid, agm_hi = ag_wh_lo / n, ag_wh_mid / n, ag_wh_hi / n
            ag_pjm_lo, ag_pjm_mid, ag_pjm_hi = _combine_co2_g(
                agm_lo, agm_mid, agm_hi, pjm_g, pjm_g, pjm_g, STD_PUE, STD_PUE, STD_PUE
            )

            # Inferred prefix-cache sensitivity (US-PJM)
            inf_pjm_mid = ((inferred_cache_wh_mid / n) / 1000.0) * STD_PUE * pjm_g

            res_frac = n_res / n

            def _per_solved(g: float):
                return round(g / res_frac, 3) if n_res else None
            row.update({
                "energy_tier": tiers_std.most_common(1)[0][0],
                "std_it_wh_mid": round(m_wh_mid, 3),
                "std_pjm_g_lo": round(pjm_lo, 3),
                "std_pjm_g_mid": round(pjm_mid, 3),
                "std_pjm_g_hi": round(pjm_hi, 3),
                "std_pjm_g_per_solved": _per_solved(pjm_mid),
                "agentic_pjm_g_lo": round(ag_pjm_lo, 3),
                "agentic_pjm_g_mid": round(ag_pjm_mid, 3),
                "agentic_pjm_g_hi": round(ag_pjm_hi, 3),
                "agentic_pjm_g_per_solved": _per_solved(ag_pjm_mid),
                "agentic_vs_batched_mult": round(ag_pjm_mid / max(pjm_mid, 1e-9), 2),
                "std_pjm_inferred_cache_g_mid": round(inf_pjm_mid, 3),
                "std_pjm_inferred_cache_g_per_solved": _per_solved(inf_pjm_mid),
                "std_fi_g_mid": round(fi_mid, 3),
                "std_fi_g_per_solved": _per_solved(fi_mid),
                "actual_provider": actual_prov,
                "actual_grid_mid_g_kwh": round(g_mid_p, 1),
                "actual_g_lo": round(prov_lo, 3),
                "actual_g_mid": round(prov_mid, 3),
                "actual_g_hi": round(prov_hi, 3),
                "actual_g_per_solved": _per_solved(prov_mid),
            })

        model_rows.append(row)

    open_rows = [r for r in model_rows if r["open_weight"]]

    # Paired task-level bootstrap (n_boot resamples over the shared instance IDs) for
    # resolve-rate 95% CIs, gCO2e/solved 95% CIs, probabilistic Pareto frontier membership,
    # and exact paired McNemar tests against the top open-weight model (minimax-m2.5).
    sample_ids = list(dataset["sample_ids"])
    n_tot = len(sample_ids)
    # Build per-model boolean resolved arrays for ALL 15 models and CO2 arrays for open models
    res_arr: dict[str, list[int]] = {}
    co2_arr: dict[str, list[float]] = {}
    for spec in MODEL_SPECS:
        k = spec["key"]
        insts = dataset["models"][k]["instances"]
        res_arr[k] = [1 if insts[iid]["resolved"] else 0 for iid in sample_ids]
        if spec["open_weight"]:
            co2_arr[k] = [per_instance_std[k][iid]["co2_pjm_g"] for iid in sample_ids]

    ref_key = "minimax-m2.5"
    for r in model_rows:
        k = r["key"]
        if k == ref_key:
            r["mcnemar_vs_ref_p"] = 1.0
        else:
            n10 = sum(1 for a, b in zip(res_arr[ref_key], res_arr[k]) if a == 1 and b == 0)
            n01 = sum(1 for a, b in zip(res_arr[ref_key], res_arr[k]) if a == 0 and b == 1)
            r["mcnemar_vs_ref_p"] = round(_mcnemar_exact_p(n10, n01), 4)

    open_keys = [r["key"] for r in open_rows]
    boot_res: dict[str, list[float]] = {r["key"]: [] for r in model_rows}
    boot_g_solv: dict[str, list[float]] = {k: [] for k in open_keys}
    pf_counts: Counter[str] = Counter()
    if n_boot > 0 and n_tot > 0:
        rng = random.Random(boot_seed)
        all_keys = [r["key"] for r in model_rows]
        for _ in range(n_boot):
            idxs = [rng.randrange(n_tot) for _ in range(n_tot)]
            # Count frequency of each index (fast O(n) dot product)
            counts = Counter(idxs)
            open_pts: list[tuple[str, float, float]] = []
            for k in all_keys:
                ra = res_arr[k]
                solv = sum(cnt * ra[i] for i, cnt in counts.items())
                pct = 100.0 * solv / n_tot
                boot_res[k].append(pct)
                if k in co2_arr:
                    ca = co2_arr[k]
                    tot_g = sum(cnt * ca[i] for i, cnt in counts.items())
                    gs = tot_g / solv if solv > 0 else float("inf")
                    boot_g_solv[k].append(gs)
                    open_pts.append((k, gs, pct))
            # Determine non-dominated open models on this resample
            for ka, xa, ya in open_pts:
                dom = False
                for kb, xb, yb in open_pts:
                    if kb == ka:
                        continue
                    if xb <= xa and yb >= ya and (xb < xa or yb > ya):
                        dom = True
                        break
                if not dom:
                    pf_counts[ka] += 1

    def _pctile(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        sv = sorted(vals)
        pos = q * (len(sv) - 1)
        lo_i = int(math.floor(pos))
        hi_i = min(len(sv) - 1, lo_i + 1)
        frac = pos - lo_i
        return sv[lo_i] * (1.0 - frac) + sv[hi_i] * frac

    for r in model_rows:
        k = r["key"]
        if boot_res[k]:
            r["res_ci_lo"] = round(_pctile(boot_res[k], 0.025), 1)
            r["res_ci_hi"] = round(_pctile(boot_res[k], 0.975), 1)
        else:
            r["res_ci_lo"] = r["res_ci_hi"] = r["resolved_sample_pct"]
        if r["open_weight"]:
            if boot_g_solv[k]:
                r["pjm_boot_lo"] = round(_pctile(boot_g_solv[k], 0.025), 2)
                r["pjm_boot_hi"] = round(_pctile(boot_g_solv[k], 0.975), 2)
                r["pf_prob_pct"] = round(100.0 * pf_counts[k] / n_boot, 1)
            else:
                r["pjm_boot_lo"] = r["pjm_boot_hi"] = r["std_pjm_g_per_solved"]
                r["pf_prob_pct"] = 0.0

    # Pareto frontiers (open-weight models on standardized H200 US-PJM, actual provider, single-stream agent, and cost)
    pareto_std_task = _pareto_frontier(open_rows, "std_pjm_g_mid", "resolved_sample_pct")
    pareto_std_solved = _pareto_frontier(open_rows, "std_pjm_g_per_solved", "resolved_sample_pct")
    pareto_agentic_solved = _pareto_frontier(open_rows, "agentic_pjm_g_per_solved", "resolved_sample_pct")
    pareto_actual_task = _pareto_frontier(open_rows, "actual_g_mid", "resolved_sample_pct")
    pareto_cost_open = _pareto_frontier(open_rows, "mean_cost_usd", "resolved_sample_pct")
    pareto_cost_all = _pareto_frontier(model_rows, "mean_cost_usd", "resolved_sample_pct")
    pareto_cost_all_solved = _pareto_frontier(model_rows, "cost_per_solved_usd", "resolved_sample_pct")

    # Sensitivity Pareto using inferred prefix cache for APIs omitting cached_tokens telemetry
    pareto_std_inferred = _pareto_frontier(open_rows, "std_pjm_inferred_cache_g_mid", "resolved_sample_pct")
    pareto_std_inferred_solved = _pareto_frontier(open_rows, "std_pjm_inferred_cache_g_per_solved", "resolved_sample_pct")

    # Empirical 2-stage cascades on the exact same 100 instances (test-suite pass/fail gate)
    cascade_pairs = [
        ("devstral-small-2512", "minimax-m2.5"),
        ("devstral-small-2512", "glm-5"),
        ("devstral-small-2512", "deepseek-v3.2"),
        ("deepseek-v3.2-reasoner", "minimax-m2.5"),
        ("glm-4.6", "minimax-m2.5"),
        ("minimax-m2.5", "glm-5"),
        ("minimax-m2.5", "kimi-k2.5"),
        ("minimax-m2.5", "deepseek-v3.2"),
        ("kimi-k2.5", "minimax-m2.5"),
    ]
    cascades: list[dict] = []
    for k1, k2 in cascade_pairs:
        m1 = per_instance_std[k1]
        m2 = per_instance_std[k2]
        ids = sorted(set(m1.keys()) & set(m2.keys()))
        n = len(ids)
        tot_g = 0.0
        tot_cost = 0.0
        solved = 0
        escalated = 0
        for iid in ids:
            tot_g += m1[iid]["co2_pjm_g"]
            tot_cost += m1[iid]["cost_usd"]
            if m1[iid]["resolved"]:
                solved += 1
            else:
                escalated += 1
                tot_g += m2[iid]["co2_pjm_g"]
                tot_cost += m2[iid]["cost_usd"]
                if m2[iid]["resolved"]:
                    solved += 1
        res_pct = 100.0 * solved / n
        g_task = tot_g / n
        g_solved = tot_g / solved if solved else float("inf")   # undefined when nothing solved
        c_task = tot_cost / n
        c_solved = tot_cost / solved if solved else float("inf")
        # Expected performance under a realistic noisy verifier (TPR=0.80 accept pass, FPR=0.20 falsely accept fail),
        # before charging any verifier inference energy.
        tpr, fpr = 0.80, 0.20
        exp_g_noisy = 0.0
        exp_solv_noisy = 0.0
        for iid in ids:
            e1 = m1[iid]["co2_pjm_g"]
            e2 = m2[iid]["co2_pjm_g"]
            r1 = bool(m1[iid]["resolved"])
            r2 = bool(m2[iid]["resolved"])
            if r1:
                exp_g_noisy += e1 + (1.0 - tpr) * e2
                exp_solv_noisy += tpr * 1.0 + (1.0 - tpr) * (1.0 if r2 else 0.0)
            else:
                exp_g_noisy += e1 + (1.0 - fpr) * e2
                exp_solv_noisy += (1.0 - fpr) * (1.0 if r2 else 0.0)
        noisy_res_pct = 100.0 * exp_solv_noisy / n
        noisy_g_solved = exp_g_noisy / exp_solv_noisy if exp_solv_noisy > 0 else float("inf")

        s2_row = next(r for r in open_rows if r["key"] == k2)
        cascades.append({
            "stage1": k1,
            "stage2": k2,
            "label": f"{SPEC_BY_KEY[k1]['short']} -> {SPEC_BY_KEY[k2]['short']}",
            "n": n,
            "resolved_pct": round(res_pct, 1),
            "escalated_pct": round(100.0 * escalated / n, 1),
            "g_per_task": round(g_task, 3),
            "g_per_solved": round(g_solved, 3),
            "cost_per_task": round(c_task, 4),
            "cost_per_solved": round(c_solved, 4),
            "delta_res_vs_s2_pp": round(res_pct - s2_row["resolved_sample_pct"], 1),
            "delta_g_solved_vs_s2_pct": (
                round(100.0 * (g_solved - s2_row["std_pjm_g_per_solved"]) / s2_row["std_pjm_g_per_solved"], 1)
                if (s2_row["std_pjm_g_per_solved"] and math.isfinite(g_solved)) else None
            ),
            "noisy_verifier_tpr": tpr,
            "noisy_verifier_fpr": fpr,
            "noisy_resolved_pct": round(noisy_res_pct, 1),
            "noisy_g_per_solved": round(noisy_g_solved, 3),
        })

    return {
        "meta": dataset["_meta"],
        "pjm_g_kwh": round(pjm_g, 1),
        "fi_g_kwh": round(fi_g, 1),
        "std_pue": STD_PUE,
        "models": model_rows,
        "open_models": open_rows,
        "pareto": {
            "std_pjm_per_task": pareto_std_task,
            "std_pjm_per_solved": pareto_std_solved,
            "agentic_pjm_per_solved": pareto_agentic_solved,
            "std_pjm_inferred_cache": pareto_std_inferred,
            "std_pjm_inferred_cache_solved": pareto_std_inferred_solved,
            "actual_provider_per_task": pareto_actual_task,
            "cost_open": pareto_cost_open,
            "cost_all": pareto_cost_all,
            "cost_all_per_solved": pareto_cost_all_solved,
        },
        "cascades": cascades,
    }


def _svg_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_svg(res: dict) -> str:
    """Generate a clean, self-contained SVG of Resolve Rate vs. gCO2e per solved task."""
    W, H = 960, 560
    ml, mr, mt, mb = 78, 36, 66, 72
    pw, ph = W - ml - mr, H - mt - mb

    open_rows = res["open_models"]
    cascades = res["cascades"]

    # Highlight the Pareto-extending cascades (excluding dominated ones)
    all_pts = [
        {"key": r["key"], "x": r["std_pjm_g_per_solved"], "y": r["resolved_sample_pct"]}
        for r in open_rows
    ] + [
        {"key": "c:" + c["label"], "x": c["g_per_solved"], "y": c["resolved_pct"]}
        for c in cascades
    ]
    ext_pf_keys = set(_pareto_frontier(all_pts, "x", "y"))
    shown_cascades = [
        c for c in cascades
        if ("c:" + c["label"]) in ext_pf_keys or c["label"] in {"MiniMax M2.5 -> DeepSeek V3.2"}
    ]

    # X-axis: log10(gCO2e per solved task) under standardized H200 FP8 (US-PJM)
    xs_all = [r["std_pjm_g_per_solved"] for r in open_rows] + [c["g_per_solved"] for c in shown_cascades]
    x_min = max(1.0, min(xs_all) * 0.65)
    x_max = max(xs_all) * 1.32
    lx_min, lx_max = math.log10(x_min), math.log10(x_max)

    y_min, y_max = 46.0, 86.0

    def sx(v: float) -> float:
        return ml + (math.log10(max(v, 1e-6)) - lx_min) / (lx_max - lx_min) * pw

    def sy(v: float) -> float:
        return mt + (y_max - v) / (y_max - y_min) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif">',
        f'<text x="{ml}" y="30" font-size="18" font-weight="700" fill="#111827">'
        f'SWE-bench Verified: Performance vs. Carbon per Solved Task ($0 Study)</text>',
        f'<text x="{ml}" y="49" font-size="12" fill="#4b5563">'
        f'Standardized H200 deployment on US-PJM ({res["pjm_g_kwh"]} gCO2e/kWh, PUE {res["std_pue"]}), '
        f'N={res["meta"]["n_sample"]} shared instances (mini-SWE-agent bash-only)</text>',
    ]

    # Grid lines
    for yv in range(50, 86, 5):
        yp = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{W-mr}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{yv}%</text>')

    # Log X ticks
    for tick in [10, 20, 30, 50, 100, 200]:
        if x_min <= tick <= x_max:
            xp = sx(tick)
            lines.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{H-mb}" stroke="#e5e7eb" stroke-width="1"/>')
            lines.append(f'<text x="{xp:.1f}" y="{H-mb+20}" text-anchor="middle" font-size="11" fill="#6b7280">{tick} g</text>')

    # Axes border
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1"/>')
    lines.append(
        f'<text x="{ml + pw/2:.1f}" y="{H-18}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">'
        f'Operational Carbon per Solved Task (gCO2e, log scale) — Lower is Better</text>'
    )
    lines.append(
        f'<text x="22" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937" '
        f'transform="rotate(-90 22 {mt + ph/2:.1f})">SWE-bench Verified Resolve Rate (%) — Higher is Better</text>'
    )

    # Combined Pareto frontier curve (single model + test-gated cascades)
    ext_pf_pts = sorted([p for p in all_pts if p["key"] in ext_pf_keys], key=lambda p: p["x"])
    if len(ext_pf_pts) >= 2:
        d = " ".join(
            f'{"M" if i == 0 else "L"} {sx(p["x"]):.1f},{sy(p["y"]):.1f}'
            for i, p in enumerate(ext_pf_pts)
        )
        lines.append(f'<path d="{d}" fill="none" stroke="#059669" stroke-width="2.5" stroke-dasharray="6,4"/>')

    pf_keys = set(res["pareto"]["std_pjm_per_solved"])

    # (dx, dy, anchor) tuned for zero overlap and zero clipping
    label_layout = {
        "minimax-m2.5": (10, -8, "start"),
        "deepseek-v3.2": (10, -6, "start"),
        "glm-5": (10, -6, "start"),
        "kimi-k2.5": (-10, -6, "end"),
        "minimax-m2": (10, -4, "start"),
        "kimi-k2-thinking": (10, 14, "start"),
        "deepseek-v3.2-reasoner": (-10, -10, "end"),
        "devstral-small-2512": (-10, 4, "end"),
        "glm-4.6": (10, 4, "start"),
        "devstral-2512": (-10, -8, "end"),
    }

    for r in open_rows:
        res_frac = max(r["n_resolved"] / r["n"], 1e-6)
        x_lo = sx(r["std_pjm_g_lo"] / res_frac)
        x_mid = sx(r["std_pjm_g_per_solved"])
        x_hi = sx(r["std_pjm_g_hi"] / res_frac)
        yp = sy(r["resolved_sample_pct"])
        is_pf = r["key"] in pf_keys
        color = "#059669" if is_pf else "#2563eb"
        lines.append(f'<line x1="{x_lo:.1f}" y1="{yp:.1f}" x2="{x_hi:.1f}" y2="{yp:.1f}" stroke="{color}" stroke-opacity="0.32" stroke-width="2"/>')
        lines.append(f'<circle cx="{x_mid:.1f}" cy="{yp:.1f}" r="{6.5 if is_pf else 5}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anchor = label_layout.get(r["key"], (10, -6, "start"))
        extra = " [cheapest $0.05]" if r["key"] == "deepseek-v3.2-reasoner" else ""
        lbl = f"{r['short']} ({r['resolved_sample_pct']:.0f}%, {r['std_pjm_g_per_solved']:.1f}g){extra}"
        lines.append(
            f'<text x="{x_mid + dx:.1f}" y="{yp + dy:.1f}" text-anchor="{anchor}" font-size="11" '
            f'font-weight="{"700" if is_pf else "500"}" fill="#111827">{_svg_escape(lbl)}</text>'
        )

    # Frontier-expanding cascades (diamonds)
    c_layout = {
        "Devstral 24B -> MiniMax M2.5": (10, -4, "start"),
        "MiniMax M2.5 -> GLM 5": (-10, 4, "end"),
        "MiniMax M2.5 -> DeepSeek V3.2": (10, 4, "start"),
    }
    for c in shown_cascades:
        xp = sx(c["g_per_solved"])
        yp = sy(c["resolved_pct"])
        pts = f"{xp:.1f},{yp-6.5:.1f} {xp+6.5:.1f},{yp:.1f} {xp:.1f},{yp+6.5:.1f} {xp-6.5:.1f},{yp:.1f}"
        lines.append(f'<polygon points="{pts}" fill="#d97706" stroke="#ffffff" stroke-width="1.3"/>')
        dx, dy, anchor = c_layout.get(c["label"], (10, -6, "start"))
        clbl = f"{c['label']} ({c['resolved_pct']:.0f}%, {c['g_per_solved']:.1f}g)"
        lines.append(
            f'<text x="{xp + dx:.1f}" y="{yp + dy:.1f}" text-anchor="{anchor}" font-size="11" '
            f'font-weight="600" fill="#92400e">{_svg_escape(clbl)}</text>'
        )

    # Legend in empty bottom-left space
    lx, ly = ml + 14, H - mb - 82
    lines.append(f'<rect x="{lx}" y="{ly}" width="268" height="70" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'<circle cx="{lx+16}" cy="{ly+18}" r="5.5" fill="#059669"/>')
    lines.append(f'<text x="{lx+28}" y="{ly+22}" font-size="11" fill="#111827">Single-model Pareto frontier</text>')
    lines.append(f'<circle cx="{lx+16}" cy="{ly+38}" r="4.5" fill="#2563eb"/>')
    lines.append(f'<text x="{lx+28}" y="{ly+42}" font-size="11" fill="#111827">Dominated open-weight model</text>')
    lines.append(f'<polygon points="{lx+16},{ly+52} {lx+21.5},{ly+57.5} {lx+16},{ly+63} {lx+10.5},{ly+57.5}" fill="#d97706"/>')
    lines.append(f'<text x="{lx+28}" y="{ly+61}" font-size="11" fill="#111827">Oracle 2-stage upper bound (hidden test)</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_report(res: dict) -> str:
    meta = res["meta"]
    open_rows = sorted(res["open_models"], key=lambda r: -r["resolved_sample_pct"])
    all_rows = sorted(res["models"], key=lambda r: -r["resolved_sample_pct"])
    pf_std_solved = set(res["pareto"]["std_pjm_per_solved"])
    pf_cost_all = set(res["pareto"]["cost_all"])

    by_solved = sorted(open_rows, key=lambda r: r["std_pjm_g_per_solved"])
    lowest_g_solved = by_solved[0]
    highest_g_solved = by_solved[-1]
    ratio_hi_lo = highest_g_solved["std_pjm_g_per_solved"] / max(lowest_g_solved["std_pjm_g_per_solved"], 1e-6)

    # Frontier open-weight cohort (>= 70% on full 500-instance SWE-bench Verified)
    hi_acc = [r for r in open_rows if r["resolved_500_pct"] >= 70.0]
    hi_clean = min(hi_acc, key=lambda r: r["std_pjm_g_per_solved"])
    hi_dirty = max(hi_acc, key=lambda r: r["std_pjm_g_per_solved"])
    hi_spread = hi_dirty["std_pjm_g_per_solved"] / max(hi_clean["std_pjm_g_per_solved"], 1e-6)

    # Cheapest vs cleanest divergence
    cheapest_open = min(open_rows, key=lambda r: r["cost_per_solved_usd"] or 1e9)
    cheap_vs_clean_std = cheapest_open["std_pjm_g_per_solved"] / lowest_g_solved["std_pjm_g_per_solved"]
    cheap_vs_clean_act = cheapest_open["actual_g_per_solved"] / lowest_g_solved["actual_g_per_solved"]

    best_cascade = max(res["cascades"], key=lambda c: (c["resolved_pct"], -c["g_per_solved"]))
    grid_ratio = res["pjm_g_kwh"] / res["fi_g_kwh"]

    kimi_row = next(r for r in open_rows if r["key"] == "kimi-k2.5")
    glm5_row = next(r for r in open_rows if r["key"] == "glm-5")
    mm2_row = next(r for r in open_rows if r["key"] == "minimax-m2")
    mm25_row = next(r for r in open_rows if r["key"] == "minimax-m2.5")

    lines: list[str] = [
        "# Performance vs. CO2e Pareto Frontier (SWE-bench Verified, $0 Study)",
        "",
        f"*Source snapshot `{meta['checked']}` from public MIT-licensed SWE-bench Verified (`mini-SWE-agent` bash-only) "
        f"evaluation logs (`N = {meta['n_sample']}` deterministic stratified instances shared across all "
        f"{len(res['models'])} models; API spend: `$0.00`).*",
        "",
        "![SWE-bench Verified Performance vs Carbon Pareto Frontier](pareto_swe_bench.svg)",
        "",
        "## Headline findings",
        "",
        f"1. **Carbon per solved task varies by `{ratio_hi_lo:.1f}x` across open-weight coding models** on the exact same "
        f"hardware (`H200`, `US-MIDA-PJM` `{res['pjm_g_kwh']} g/kWh` lifecycle, PUE `{res['std_pue']}`): from "
        f"**`{lowest_g_solved['std_pjm_g_per_solved']:.2f} gCO2e/solved`** ({lowest_g_solved['label']}, "
        f"`{lowest_g_solved['resolved_sample_pct']:.0f}%` sample / `{lowest_g_solved['resolved_500_pct']:.1f}%` full-500) up to "
        f"**`{highest_g_solved['std_pjm_g_per_solved']:.2f} gCO2e/solved`** ({highest_g_solved['label']}, "
        f"`{highest_g_solved['resolved_sample_pct']:.0f}%` sample / `{highest_g_solved['resolved_500_pct']:.1f}%` full-500).",
        f"2. **Within the frontier open-weight cohort (`>= 70%` full-500 Verified), model choice alone creates a "
        f"`{hi_spread:.1f}x` carbon gap:** {hi_clean['label']} (`{hi_clean['resolved_500_pct']:.1f}%` full-500) emits "
        f"**`{hi_clean['std_pjm_g_per_solved']:.2f} g/solved`** versus **`{hi_dirty['std_pjm_g_per_solved']:.2f} g/solved`** "
        f"for {hi_dirty['label']} (`{hi_dirty['resolved_500_pct']:.1f}%` full-500), with Kimi K2.5 "
        f"(`{kimi_row['std_pjm_g_per_solved']:.2f} g/solved`) and GLM 5 (`{glm5_row['std_pjm_g_per_solved']:.2f} g/solved`) "
        f"in between. Active parameter count (`10B` vs `37-40B`), prompt-cache hit rate, and reasoning-token verbosity drive the spread.",
        f"3. **The cheapest model is *not* the lowest-carbon model:** `{cheapest_open['label']}` is the cheapest option in "
        f"the entire 15-model suite (`\\${cheapest_open['cost_per_solved_usd']:.3f}/solved`, sitting on the Cost Pareto "
        f"frontier), yet emits **`{cheap_vs_clean_std:.1f}x` more CO2e per solved task** than `{lowest_g_solved['label']}` "
        f"on standardized H200 (`{cheapest_open['std_pjm_g_per_solved']:.1f}` vs `{lowest_g_solved['std_pjm_g_per_solved']:.1f} g/solved`, "
        f"and **`{cheap_vs_clean_act:.0f}x` more** on actual logged providers) because it generates "
        f"`{cheapest_open['mean_output_k']:.1f}k` output tokens (`{cheapest_open['mean_reason_k']:.1f}k` reasoning) on a `671B/37B` model.",
        f"4. **Single-model Carbon Pareto frontier (`gCO2e/solved`, standardized H200):** "
        f"`{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['std_pjm_per_solved'])}` dominates all 9 other open "
        f"models under literal logged telemetry. Under inferred prefix caching for APIs that omit `cached_tokens` "
        f"(Mistral Devstral), the frontier widens to "
        f"`{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['std_pjm_inferred_cache_solved'])}`.",
        f"5. **Grid siting (`{grid_ratio:.1f}x`, US-PJM `{res['pjm_g_kwh']}` vs Finland `{res['fi_g_kwh']} g/kWh`) stacks "
        f"multiplicatively with model choice:** running `{lowest_g_solved['short']}` on a clean European grid drops carbon "
        f"to **`{lowest_g_solved['std_fi_g_per_solved']:.2f} g/solved`**.",
        f"6. **Oracle 2-stage cascade upper bound (and verifier sensitivity):** Under an *oracle* hidden-test escalation gate "
        f"(upper bound only), `{best_cascade['label']}` reaches **`{best_cascade['resolved_pct']:.0f}%`** "
        f"(`{best_cascade['delta_res_vs_s2_pp']:+.0f} pp` vs Stage 2 alone) at `{best_cascade['g_per_solved']:.2f} g/solved` "
        f"(`{best_cascade['delta_g_solved_vs_s2_pct']:+.1f}%` vs Stage 2). However, under a realistic imperfect verifier "
        f"(`TPR=0.80, FPR=0.20`, excluding verifier inference energy), `{best_cascade['label']}` drops to "
        f"`{best_cascade['noisy_resolved_pct']:.1f}%` at `{best_cascade['noisy_g_per_solved']:.1f} g/solved` — roughly "
        f"matching `{mm25_row['short']}` alone (`{mm25_row['resolved_sample_pct']:.1f}%`) at ~2x its carbon. Deployable "
        f"cascades therefore require a near-oracle verifier.",
        "",
        "## 1. Open-weight Performance vs. Carbon table (turn-by-turn replay)",
        "",
        "Every API turn in each trajectory is replayed individually through `token_carbon.estimate_it_energy()` at its "
        "true `(uncached_prompt, cached_prompt, output)` context length so quadratic attention, KV-cache decode scaling, "
        "and real prompt-cache hit rates are captured accurately. Closed models are excluded from CO2e estimation because "
        "their parameter counts and serving hardware are undisclosed.",
        "",
        "| Model | Arch (Tot/Act) | Tier | Res% [95% CI] | p vs M2.5 | Mean Turns | Cache Hit% | Out+Reas (k) | Std H200 PJM g/solved [boot CI] | Clean FI g/solved | Top logged prov. (share; g/kWh) | Single-provider scenario g/solved | Usage coverage | Pareto (boot%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]

    for r in open_rows:
        arch = (
            f"{r['total_b']:.0f}B dense"
            if r["active_b"] >= 0.99 * r["total_b"]
            else f"{r['total_b']:.0f}B/{r['active_b']:.0f}B MoE"
        )
        cache_str = f"{r['cache_rate_pct']:.1f}%" if r["has_cache_telemetry"] else "omitted*"
        pf_mark = f"**FRONTIER** ({r['pf_prob_pct']:.0f}%)" if r["key"] in pf_std_solved else f"dominated ({r['pf_prob_pct']:.0f}%)"
        p_str = "ref" if r["key"] == "minimax-m2.5" else ("<0.001" if r["mcnemar_vs_ref_p"] < 0.001 else f"{r['mcnemar_vs_ref_p']:.3f}")
        lines.append(
            f"| {r['label']} | {arch} | T{r['energy_tier']} | "
            f"**{r['resolved_sample_pct']:.1f}%** [{r['res_ci_lo']:.1f}–{r['res_ci_hi']:.1f}] | {p_str} | "
            f"{r['mean_turns']:.1f} | {cache_str} | {r['mean_output_k']:.1f}k ({r['mean_reason_k']:.1f}k) | "
            f"**{r['std_pjm_g_per_solved']:.2f}** [{r['pjm_boot_lo']:.1f}–{r['pjm_boot_hi']:.1f}] | "
            f"{r['std_fi_g_per_solved']:.2f} | "
            f"{r['actual_provider']} ({_share(r)}; {r['actual_grid_mid_g_kwh']:.0f}) | {r['actual_g_per_solved']:.2f} | "
            f"{_cov(r)} | {pf_mark} |"
        )

    lines += [
        "",
        "**Single-provider scenario:** the provider of each turn was not retained, so every call of a model is charged to "
        "its most frequent logged provider (share of logged calls shown); runs with no provider records use the configured "
        "default. **Usage coverage** is turns with usage records over API calls the leaderboard logged; energy covers "
        "recorded turns only, so per-task figures are a lower bound where coverage is below 100%.",
    ]

    # Sensitivity note for models with missing cache telemetry
    dev_s = next(r for r in open_rows if r["key"] == "devstral-small-2512")
    dev_l = next(r for r in open_rows if r["key"] == "devstral-2512")
    kimi_t = next(r for r in open_rows if r["key"] == "kimi-k2-thinking")
    lines += [
        "",
        f"\\* **Missing cache-telemetry sensitivity:** Three runs (`Devstral Small 2 (24B)`, `Devstral 2 (123B)`, and "
        f"`Kimi K2 Thinking`) omitted `cached_tokens` in API usage logs, so the main table conservatively assumes `0%` "
        f"prefix caching. Under standard multi-turn prefix caching (`min(prev_ctx, cur_prompt)`), their standardized "
        f"US-PJM footprints fall sharply: **`Devstral Small 2 (24B)` drops from `{dev_s['std_pjm_g_per_solved']:.2f}` to "
        f"`{dev_s['std_pjm_inferred_cache_g_per_solved']:.2f} g/solved`** (joining `MiniMax M2.5` on the lower-accuracy "
        f"end of the Pareto frontier), **`Devstral 2 (123B)` drops from `{dev_l['std_pjm_g_per_solved']:.2f}` to "
        f"`{dev_l['std_pjm_inferred_cache_g_per_solved']:.2f} g/solved`**, and **`Kimi K2 Thinking` drops from "
        f"`{kimi_t['std_pjm_g_per_solved']:.2f}` to `{kimi_t['std_pjm_inferred_cache_g_per_solved']:.2f} g/solved`**. "
        f"Similarly, `MiniMax M2` logged `{mm2_row['cache_rate_pct']:.1f}%` cache hits (`{mm2_row['std_pjm_g_per_solved']:.2f} g/solved`) "
        f"vs `MiniMax M2.5`'s `{mm25_row['cache_rate_pct']:.1f}%` (`{mm25_row['std_pjm_g_per_solved']:.2f} g/solved`) "
        f"on the same `230B/10B` architecture — note that this coincides with a harness upgrade from `mini-SWE-agent v1.17.0` "
        f"to `v2.0.0`, illustrating how strongly prompt-cache behaviour, harness design, and reasoning brevity govern agent carbon.",
        "",
        "## 2. Carbon Pareto vs. Cost Pareto (including closed frontier anchors)",
        "",
        "Does picking the cheapest model give you the lowest-carbon model, and how do open-weight models compare to "
        "closed frontier models on the exact same `mini-SWE-agent` harness?",
        "",
        "| Model | Type | Sample Res% (500-inst) | Mean Turns | Cache Hit% | Out+Reas (k tok) | Mean Cost/task | Cost/solved | Cost Pareto ($/attempted task) | Std H200 PJM g/solved |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in all_rows:
        typ = "Open" if r["open_weight"] else "Closed"
        cache_str = f"{r['cache_rate_pct']:.1f}%" if r["has_cache_telemetry"] else "omitted*"
        c_task = f"\\${r['mean_cost_usd']:.3f}" + ("†" if r["cost_is_proxy"] else "") if r["mean_cost_usd"] is not None else "n/a"
        c_solv = f"\\${r['cost_per_solved_usd']:.3f}" + ("†" if r["cost_is_proxy"] else "") if r["cost_per_solved_usd"] is not None else "n/a"
        pf_c = "**FRONTIER**" if r["key"] in pf_cost_all else "dominated"
        g_solv = f"{r['std_pjm_g_per_solved']:.2f} g" if r["open_weight"] else "*undisclosed*"
        lines.append(
            f"| {r['label']} | {typ} | **{r['resolved_sample_pct']:.0f}%** ({r['resolved_500_pct']:.1f}%) | "
            f"{r['mean_turns']:.1f} | {cache_str} | {r['mean_output_k']:.1f}k ({r['mean_reason_k']:.1f}k) | "
            f"{c_task} | {c_solv} | {pf_c} | {g_solv} |"
        )

    lines += [
        "",
        "† *At least one task's cost came from a price proxy (published Dec-2025 API rates) because the run logged no cost; "
        "unmarked rows use the leaderboard or trajectory cost for every task.*",
        "",
        f"- **Open-weight Cost Pareto frontier (`$/attempted task`):** `{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['cost_open'])}`",
        f"- **All-model Cost Pareto frontier (`$/attempted task`):** `{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['cost_all'])}`",
        f"- **All-model Cost Pareto frontier (`$/solved task`, as plotted on the site):** "
        f"`{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['cost_all_per_solved'])}`",
        f"- **Open-weight Carbon Pareto frontier (`gCO2e/task`, actual logged providers):** "
        f"`{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['actual_provider_per_task'])}`",
        "",
        f"## 3. Oracle 2-stage escalation upper bounds & noisy-verifier sensitivity (same {meta['n_sample']} instances)",
        "",
        f"Because every model was evaluated on the **exact same {meta['n_sample']} SWE-bench Verified repositories**, we can compute the "
        "**oracle upper bound** of 2-stage escalation (escalating on SWE-bench's hidden `FAIL_TO_PASS` `resolved` flag, which "
        "a real agent does not observe) alongside an **imperfect-verifier sensitivity check** (`TPR = 0.80` accepting passing "
        "patches, `FPR = 0.20` falsely accepting failing patches, before charging verifier inference energy). Values use standardized H200 US-PJM.",
        "",
        "| Cascade (Stage 1 -> Stage 2) | Oracle Esc% | Oracle Res% | Oracle g/solved | Delta g/solved vs S2 | Noisy Verifier Res% (TPR 0.8 / FPR 0.2) | Noisy Verifier g/solved | Oracle Cost/solved |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for c in sorted(res["cascades"], key=lambda x: (-x["resolved_pct"], x["g_per_solved"])):
        d_g = f"{c['delta_g_solved_vs_s2_pct']:+.1f}%"
        lines.append(
            f"| {c['label']} | {c['escalated_pct']:.0f}% | **{c['resolved_pct']:.0f}%** | "
            f"**{c['g_per_solved']:.2f} g** | {d_g} | {c['noisy_resolved_pct']:.1f}% | "
            f"{c['noisy_g_per_solved']:.2f} g | \\${c['cost_per_solved']:.3f} |"
        )

    pf_agentic_solved = set(res["pareto"]["agentic_pjm_per_solved"])
    ag_mults = [r["agentic_vs_batched_mult"] for r in open_rows]
    lines += [
        "",
        "## 4. Single-stream agent sensitivity (dedicated server vs. batched cloud API)",
        "",
        "The main tables above model **shared, batched cloud API serving** (`serving_regime='single_node'`, `B = 64`), where "
        "each sequential agent turn shares GPU/host capacity with concurrent API users and local client/sandbox CPU energy is "
        "outside the provider boundary. By contrast, profiling of dedicated single-stream LLM agents on Blackwell hardware "
        "(Luo et al., `arXiv:2609.29707`) shows that GPU-only telemetry misses `41–45%` of total system energy across reasoning "
        "and agentic workloads (higher during subprocess tool-wait gaps), and sequential unbatched agent runs can consume up to "
        "`~63x` more system energy per output token than saturated batched serving.",
        "",
        f"Replaying the exact same `N = {meta['n_sample']}` SWE-bench trajectories under `serving_regime='agentic_single_stream'` "
        f"(`B = 1` unbatched inference plus `1.50x` unamortized host CPU/DRAM and tool-wait idle uplift, band `1.21–2.14x` over "
        f"batched `IT/GPU = {tc.IT_TO_GPU_RATIO:.3f}`) raises standardized H200 US-PJM footprints by **`{min(ag_mults):.1f}x–{max(ag_mults):.1f}x`** "
        f"depending on how weight-read vs. prefill/KV-dominated each model's trajectory is:",
        "",
        "| Model | Arch (Tot/Act) | Batched API (`B=64`) g/solved | Single-Stream Agent (`B=1` + host/idle) g/solved [band] | Agentic / Batched | Single-Stream Pareto |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in open_rows:
        arch = (
            f"{r['total_b']:.0f}B dense"
            if r["active_b"] >= 0.99 * r["total_b"]
            else f"{r['total_b']:.0f}B/{r['active_b']:.0f}B MoE"
        )
        res_f = max(r["n_resolved"] / r["n"], 1e-6)
        ag_lo_s = r["agentic_pjm_g_lo"] / res_f
        ag_hi_s = r["agentic_pjm_g_hi"] / res_f
        pf_a = "**FRONTIER**" if r["key"] in pf_agentic_solved else "dominated"
        lines.append(
            f"| {r['label']} | {arch} | {r['std_pjm_g_per_solved']:.2f} g | "
            f"**{r['agentic_pjm_g_per_solved']:.1f} g** [{ag_lo_s:.1f}–{ag_hi_s:.1f}] | "
            f"{r['agentic_vs_batched_mult']:.1f}x | {pf_a} |"
        )
    lines += [
        "",
        f"- **Single-stream Carbon Pareto frontier (`gCO2e/solved`):** "
        f"`{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['agentic_pjm_per_solved'])}` "
        f"(vs. batched cloud API frontier `{', '.join(SPEC_BY_KEY[k]['short'] for k in res['pareto']['std_pjm_per_solved'])}`).",
        "- **Scope boundary reminder:** Even `agentic_single_stream` covers the inference server only (GPU + unamortized server "
        "CPU/DRAM + tool-wait idle); the separate client laptop or CI container running `pytest` / git sandboxes is excluded.",
        "",
        "## 5. Methodological notes & caveats",
        "",
        "- **Zero API spend, 100% public data:** All trajectories come from the MIT-licensed `SWE-bench/swe-bench.github.io` "
        "leaderboard and public `s3://swe-bench-submissions/bash-only/` bucket. The compact gzipped turn-level dataset is cached in "
        "[swebench_pareto_sample.json.gz](../data/swebench_pareto_sample.json.gz) so this report reproduces offline.",
        "- **SWE-bench Verified contamination & test-suite caveats:** OpenAI discontinued reporting SWE-bench Verified in Feb 2026 "
        "after auditing specification/test flaws and training contamination, and UTBoost documented false passes concentrated in "
        "`django` and `sympy`. Memorised fixes use fewer turns and tokens, which can bias contaminated models favourably on both axes.",
        f"- **Paired bootstrap CIs & single-run variance:** Table 1 reports 95% paired task-bootstrap CIs (`2,000` resamples over "
        f"`N = {meta['n_sample']}` shared tasks), probabilistic Pareto frontier membership (`boot%`), and exact two-sided McNemar "
        "p-values vs `MiniMax M2.5`. Each model has only one evaluation run, so agent run-to-run token variance is unmeasured. Only "
        "API inference energy is counted (container sandbox CPU, tool-wait idle time, and verifier energy are excluded).",
        f"- **Harness & cache-telemetry confounds:** `MiniMax M2` (`{mm2_row['cache_rate_pct']:.1f}%` cache) ran on `mini-SWE-agent v1.17.0` "
        f"while `MiniMax M2.5` (`{mm25_row['cache_rate_pct']:.1f}%` cache) ran on `v2.0.0`, and three runs omitted `cached_tokens` altogether.",
        "- **DeepSeek V3.2 sparse attention caveat:** DeepSeek V3.2 shares V3/R1's `671B/37B` parameter count but adds "
        "DeepSeek Sparse Attention (DSA), which reduces long-context attention FLOPs below the standard V3/R1 `L_star` "
        "curve used here; its true long-context prefill energy may be somewhat lower than reported.",
        "- **Why closed models have no CO2e column:** Without published active/total parameter counts, serving hardware, "
        "or region disclosure, attributing gCO2e to Claude, GPT, or Gemini would rely on unverified rumours. Reporting "
        "their exact token usage and cost alongside `*undisclosed*` carbon highlights the disclosure gap directly.",
        "- **Oracle cascade gate:** Section 3's oracle columns gate on SWE-bench's hidden `resolved` flag and represent a "
        "theoretical upper bound (and `Devstral 24B -> MiniMax M2.5` is a post-hoc union across pairs). As the `TPR 0.8 / FPR 0.2` "
        "columns show, a moderately noisy verifier erases the accuracy/carbon advantage over running `MiniMax M2.5` alone.",
        "",
    ]
    return "\n".join(lines)


RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "pareto_results.json"
SITE_CASCADES = {
    "c:mm-glm5": ("minimax-m2.5", "glm-5"),
    "c:dev-mm": ("devstral-small-2512", "minimax-m2.5"),
    "c:mm-ds": ("minimax-m2.5", "deepseek-v3.2"),
    "c:mm-kimi": ("minimax-m2.5", "kimi-k2.5"),
}


def site_results(res: dict) -> dict:
    """The single versioned result the site, the report and the advisor all read (audit 4)."""
    models: dict[str, dict] = {}
    for r in res["models"]:
        d = {"res": r["resolved_sample_pct"], "res500": r["resolved_500_pct"], "turns": r["mean_turns"],
             "cache": r["cache_rate_pct"], "outK": round(r["mean_output_k"], 1), "reasK": round(r["mean_reason_k"], 1),
             "cost": r["mean_cost_usd"], "costS": r["cost_per_solved_usd"], "cProxy": r["cost_is_proxy"],
             "ciLo": r.get("res_ci_lo"), "ciHi": r.get("res_ci_hi")}
        if r["open_weight"]:
            rf = r["n_resolved"] / r["n"]
            d.update({"pfP": round(r.get("pf_prob_pct", 0.0)), "tier": r["energy_tier"],
                      "pjm": round(r["std_pjm_g_per_solved"], 2),
                      "pjmLo": round(r["std_pjm_g_lo"] / rf, 2), "pjmHi": round(r["std_pjm_g_hi"] / rf, 2),
                      "pjmInf": round(r["std_pjm_inferred_cache_g_per_solved"], 2),
                      "fi": round(r["std_fi_g_per_solved"], 2), "act": round(r["actual_g_per_solved"], 2),
                      "actProv": r["actual_provider"], "actG": round(r["actual_grid_mid_g_kwh"]),
                      "actShare": r.get("logged_provider_share_pct"), "usageCov": r.get("usage_coverage_pct")})
        models[r["key"]] = d
    by_pair = {(c["stage1"], c["stage2"]): c for c in res["cascades"]}
    ratio = res["fi_g_kwh"] / res["pjm_g_kwh"]
    cascades: dict[str, dict] = {}
    for ck, pair in SITE_CASCADES.items():
        c = by_pair.get(pair)
        if not c:
            continue
        cascades[ck] = {"res": c["resolved_pct"], "esc": round(c["escalated_pct"]), "pjm": round(c["g_per_solved"], 2),
                        "fi": round(c["g_per_solved"] * ratio, 2), "act": round(c["g_per_solved"], 2),
                        "costS": round(c["cost_per_solved"], 4), "dRes": c["delta_res_vs_s2_pp"],
                        "dG": c["delta_g_solved_vs_s2_pct"], "nRes": c["noisy_resolved_pct"],
                        "nG": round(c["noisy_g_per_solved"], 2)}
    return {"_meta": {"generator": "scripts/pareto_study.py --write-report", "n_sample": res["meta"]["n_sample"],
                      "pjm_g_kwh": res["pjm_g_kwh"], "fi_g_kwh": res["fi_g_kwh"]},
            "models": models, "cascades": cascades}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SWE-bench Verified Performance vs CO2e Pareto study ($0).")
    ap.add_argument("--fetch", action="store_true", help="Fetch SWE-bench trajectories from public S3.")
    ap.add_argument("--n-instances", type=int, default=500, help="Number of shared Verified instances to fetch (default: all 500).")
    ap.add_argument("--workers", type=int, default=32, help="Parallel S3 download workers.")
    ap.add_argument("--check", action="store_true", help="Check all three generated outputs against the pinned sample.")
    ap.add_argument("--write-report", action="store_true", help="Write Markdown report and SVG chart.")
    args = ap.parse_args(argv)

    if args.check and (args.fetch or args.write_report or not DATA_PATH.exists()):
        ap.error("--check requires the pinned sample without --fetch or --write-report")
    if args.fetch or not (DATA_PATH.exists() or LEGACY_DATA_PATH.exists()):
        dataset = fetch_dataset(n_instances=args.n_instances, workers=args.workers)
    else:
        dataset = load_dataset()

    res = analyze(dataset)

    print(f"\n=== SWE-bench Verified Performance vs CO2e Pareto (N={res['meta']['n_sample']}, H200 US-PJM {res['pjm_g_kwh']} g/kWh) ===")
    for r in sorted(res["open_models"], key=lambda x: -x["resolved_sample_pct"]):
        pf = "*PF*" if r["key"] in res["pareto"]["std_pjm_per_solved"] else "    "
        print(
            f"  {pf} {r['label']:26s} | Res={r['resolved_sample_pct']:4.0f}% (500:{r['resolved_500_pct']:4.1f}%) "
            f"| {r['std_pjm_g_mid']:6.2f} g/task | {r['std_pjm_g_per_solved']:6.2f} g/solved "
            f"| FI:{r['std_fi_g_per_solved']:5.2f} g/s | Act({r['actual_provider']}):{r['actual_g_per_solved']:6.2f} g/s"
        )
    print("\nPareto (std g/solved):", res["pareto"]["std_pjm_per_solved"])
    print("Pareto (std g/task):  ", res["pareto"]["std_pjm_per_task"])
    print("Pareto (inferred c):  ", res["pareto"]["std_pjm_inferred_cache"])
    print("Pareto (cost all):    ", res["pareto"]["cost_all"])
    print("\nTop cascades:")
    for c in sorted(res["cascades"], key=lambda x: (-x["resolved_pct"], x["g_per_solved"]))[:6]:
        print(
            f"  {c['label']:32s} | Res={c['resolved_pct']:4.0f}% ({c['delta_res_vs_s2_pp']:+4.1f}pp) "
            f"| {c['g_per_solved']:6.2f} g/solved ({c['delta_g_solved_vs_s2_pct']:+5.1f}%) | esc={c['escalated_pct']:.0f}%"
        )

    if args.check or args.write_report:
        outputs = {SVG_PATH: build_svg(res), REPORT_PATH: build_report(res),
                   RESULTS_PATH: json.dumps(site_results(res), indent=1, sort_keys=True) + "\n"}
        if args.check:
            stale = [p.name for p, text in outputs.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
            if stale:
                print("Stale Pareto outputs:", ", ".join(stale), file=sys.stderr)
            return int(bool(stale))
        for path, text in outputs.items():
            path.write_text(text, encoding="utf-8")
        print(f"\nWrote {SVG_PATH}, {REPORT_PATH} and {RESULTS_PATH} (run scripts/sync_web_constants.py next)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
