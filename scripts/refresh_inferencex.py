#!/usr/bin/env python3
"""Refresh data/inferencex_power.json from SemiAnalysis InferenceX's public API.

Manual offline helper (never called at runtime). Stdlib only.
Queries both 1k-1k and 8k-1k scenarios across precisions and stores strictly
single-GPU-family rows with both GPU-measured and IT-modeled J/out-tok (no
cross-GPU pooling, no silent basis mixing).

License note: SemiAnalysis InferenceX benchmark data and core repository are
Apache-2.0. This script consumes only the public JSON API.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

API_BASE = "https://inferencex.semianalysis.com/api/v1/views/inference"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "inferencex_power.json"

# OpenRouter canonical model_id -> InferenceX model slug
TARGETS: dict[str, str] = {
    "deepseek/deepseek-r1": "DeepSeek-R1-0528",
    "moonshotai/kimi-k2.5": "Kimi-K2.5",
    "qwen/qwen3.5-397b-a17b": "Qwen-3.5-397B-A17B",
    "z-ai/glm-5": "GLM-5",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "minimax/minimax-m2.5": "MiniMax-M2.5",
}

# Dense TDP-provisioned bridge targets (no measured power in InferenceX yet; stored as basis="gpu_tdp_provisioned").
TDP_TARGETS: dict[str, str] = {
    "meta-llama/llama-3.3-70b-instruct": "Llama-3.3-70B-Instruct-FP8",
}

# Watcher list for upcoming measured dense models (automatically picked up if InferenceX publishes rows).
DENSE_WATCH: dict[str, str] = {
    "qwen/qwen3.8-27b": "Qwen3.8-27B",
}

# Alias model IDs that share identical architecture + precision with a canonical entry.
ALIASES: dict[str, str] = {
    "deepseek/deepseek-r1-0528": "deepseek/deepseek-r1",
    "deepseek/deepseek-chat": "deepseek/deepseek-r1",
    "deepseek/deepseek-chat-v3": "deepseek/deepseek-r1",
    "deepseek/deepseek-chat-v3-0324": "deepseek/deepseek-r1",
    "deepseek/deepseek-v3.1": "deepseek/deepseek-r1",
    "meta-llama/llama-3.1-70b-instruct": "meta-llama/llama-3.3-70b-instruct",
}

SCENARIOS = [
    ("1k-1k", "1k/1k"),
    ("8k-1k", "8k/1k"),
]
PRECISIONS = ["fp4", "fp8", "bf16"]
DEFAULT_LOAD = 64  # requests at once that the estimator assumes (token_carbon.BATCH)


def _binned_median_curve(pairs: list[tuple[float, float]], max_bins: int = 8) -> list[list[float]]:
    """Quantile-binned median speed-vs-energy curve [[tok_s, j_per_out], ...].

    Avoids lower-envelope Pareto collapse (which drops to 1-2 points when one fast config
    also has lowest J/tok) and stays representative of typical configurations at each speed.
    """
    if not pairs:
        return []
    ordered = sorted(pairs, key=lambda p: p[0])
    n = len(ordered)
    if n <= max_bins:
        return [[round(t, 2), round(j, 4)] for t, j in ordered]
    out: list[list[float]] = []
    for i in range(max_bins):
        lo = (i * n) // max_bins
        hi = ((i + 1) * n) // max_bins
        chunk = ordered[lo:hi]
        if not chunk:
            continue
        ts = [p[0] for p in chunk]
        js = [p[1] for p in chunk]
        out.append([round(statistics.median(ts), 2), round(statistics.median(js), 4)])
    return out


def _quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _at_load(points: list[tuple[float, float]], load: int) -> float | None:
    """Median reading at one number of requests at once, or a log-log line between the nearest loads on either side.

    None when the sweep does not reach both sides of that load.
    """
    by_load: dict[float, list[float]] = defaultdict(list)
    for conc, value in points:
        by_load[conc].append(value)
    med = {c: statistics.median(v) for c, v in by_load.items()}
    if load in med:
        return med[load]
    below, above = [c for c in med if 0 < c < load], [c for c in med if c > load]
    if not below or not above:
        return None
    a, b = max(below), min(above)
    share = math.log(load / a) / math.log(b / a)
    return math.exp((1 - share) * math.log(med[a]) + share * math.log(med[b]))


def _power_checked(row: dict) -> bool:
    """Whether InferenceX validated this row's GPU watts. Rows without a verdict are usable but unchecked."""
    return bool(row.get("measuredGpuWatts")) and row.get("unavailableReason") not in {"telemetry", "hardware"}


def gpu_joules_per_output_token(row: dict) -> float | None:
    """GPU joules per output token, counting every GPU that served the request.

    When prefill and decode run on separate GPUs, InferenceX divides output speed by the decode GPUs only,
    while the watts are an average over all of them. Multiply by all GPUs / decode GPUs to count both.
    """
    watts, rate = row.get("measuredGpuWatts"), (row.get("metrics") or {}).get("outputTputPerGpu")
    if not watts or not rate or watts <= 0 or rate <= 0:
        return None
    decode = row.get("decodeGpus") or 0
    if row.get("deployment") == "disagg" and decode <= 0:
        return None  # cannot tell how much of the server the output speed covers
    return watts / rate * ((decode + (row.get("prefillGpus") or 0)) / decode if decode else 1)


def _fetch(ix_model: str, scenario_param: str, precision: str) -> tuple[str, dict | None]:
    qs = urllib.parse.urlencode({
        "model": ix_model,
        "metric": "itModeledJPerOutputToken",
        "scenario": scenario_param,
        "precisions": precision,
        "optimal": "false",
        "best": "false",
    })
    url = f"{API_BASE}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return url, json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [skip] {ix_model} {scenario_param} {precision}: HTTP {e.code}", file=sys.stderr)
        if e.code != 404:
            FAILED.append(url)
        return url, None
    except Exception as e:
        print(f"  [warn] {ix_model} {scenario_param} {precision}: {e}", file=sys.stderr)
        FAILED.append(url)
        return url, None


def _fetch_tdp(ix_model: str, scenario_param: str) -> tuple[str, dict | None]:
    qs = urllib.parse.urlencode({
        "model": ix_model,
        "metric": "y_gpuProvisionedJPerOutputToken",
        "scenario": scenario_param,
        "optimal": "false",
        "best": "false",
        "allPoints": "true",
    })
    url = f"{API_BASE}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return url, json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [skip] {ix_model} {scenario_param} tdp: HTTP {e.code}", file=sys.stderr)
        if e.code != 404:
            FAILED.append(url)
        return url, None
    except Exception as e:
        print(f"  [warn] {ix_model} {scenario_param} tdp: {e}", file=sys.stderr)
        FAILED.append(url)
        return url, None


# Requests that failed (network error or non-404 HTTP status). A 404 is an authoritative "no data";
# anything else means the snapshot would be incomplete, so main() refuses to overwrite (audit 58).
FAILED: list[str] = []


def collect() -> dict:
    models_out: dict[str, dict] = {}
    for or_model, ix_model in {**TARGETS, **DENSE_WATCH}.items():
        rows_out: list[dict] = []
        for scen_param, scen_label in SCENARIOS:
            for prec in PRECISIONS:
                url, payload = _fetch(ix_model, scen_param, prec)
                if not payload:
                    continue
                table_rows = payload.get("tableRows") or []
                if not table_rows:
                    continue
                x_mode = (payload.get("xAxis") or {}).get("mode", "interactivity")
                # Group strictly by single gpu_family + actual row precision
                by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
                for r in table_rows:
                    gpu = (r.get("gpu") or "").lower().strip()
                    r_prec = (r.get("precision") or prec).lower().strip()
                    if not gpu or r_prec != prec:
                        continue
                    by_key[(gpu, r_prec)].append(r)

                for (gpu, r_prec), grp in sorted(by_key.items()):
                    gpu_js: list[float] = []
                    it_js: list[float] = []
                    gpu_pairs: list[tuple[float, float]] = []
                    it_pairs: list[tuple[float, float]] = []
                    by_load: dict[str, list[tuple[float, float]]] = {"gpu_j": [], "it_j": [], "interactivity_tok_s": []}
                    ratios: list[float] = []
                    intvtys: list[float] = []
                    hw_keys: set[str] = set()
                    dates: list[str] = []
                    run_ids: list[str] = []
                    concurrency = [r["concurrency"] for r in grp if r.get("concurrency")]
                    for r in grp:
                        m = r.get("metrics") or {}
                        it_j = m.get("itModeledJPerOutputToken")
                        raw_x = float(r["x"]) if (r.get("x") is not None and r["x"] > 0) else None
                        # Convert e2e latency (s for 1k out tokens) to interactivity tok/s/user when API defaults to e2e
                        tps_val = (1000.0 / raw_x) if (raw_x is not None and x_mode == "e2e") else raw_x
                        gpu_j = gpu_joules_per_output_token(r)
                        if gpu_j is not None:
                            gpu_js.append(gpu_j)
                            if tps_val is not None:
                                gpu_pairs.append((tps_val, gpu_j))
                        if it_j is not None and it_j > 0:
                            it_js.append(float(it_j))
                            if tps_val is not None:
                                it_pairs.append((tps_val, float(it_j)))
                        if gpu_j is not None and it_j is not None and it_j > 0:
                            ratios.append(float(it_j) / gpu_j)
                        if tps_val is not None:
                            intvtys.append(tps_val)
                        if conc := r.get("concurrency"):
                            for key, value in (("gpu_j", gpu_j), ("it_j", it_j), ("interactivity_tok_s", tps_val)):
                                if value is not None and value > 0 and (key != "interactivity_tok_s" or gpu_j is not None):
                                    by_load[key].append((float(conc), float(value)))
                        if r.get("hwKey"):
                            hw_keys.add(r["hwKey"])
                        if r.get("date"):
                            dates.append(str(r["date"]))
                        if r.get("runId") is not None:
                            run_ids.append(str(r["runId"]))

                    if not gpu_js and not it_js:
                        continue
                    if gpu_js and it_js:
                        basis = "both"
                    elif it_js:
                        basis = "it_modeled"
                    else:
                        basis = "gpu_measured"

                    entry: dict = {
                        "gpu_family": gpu,
                        "precision": r_prec,
                        "scenario": scen_label,
                        "basis": basis,
                        "n_points": max(len(it_js), len(gpu_js)),
                        "n_power_checked": sum(_power_checked(r) for r in grp),
                        "frameworks": sorted(hw_keys),
                        "interactivity_tok_s_p50": round(statistics.median(intvtys), 2) if intvtys else None,
                        "run_id": run_ids[-1] if run_ids else None,
                        "date": max(dates) if dates else None,
                        "source": url,
                    }
                    if concurrency:
                        entry["concurrency_p50"] = statistics.median(concurrency)
                    for key, points in by_load.items():
                        if (value := _at_load(points, DEFAULT_LOAD)) is not None:
                            entry[f"{key}_at_{DEFAULT_LOAD}"] = round(value, 4)
                    if gpu_js:
                        entry["gpu_j_p10"] = round(_quantile(gpu_js, 0.10), 4)
                        entry["gpu_j_p25"] = round(_quantile(gpu_js, 0.25), 4)
                        entry["gpu_j_p50"] = round(_quantile(gpu_js, 0.50), 4)
                        entry["gpu_j_p75"] = round(_quantile(gpu_js, 0.75), 4)
                        entry["gpu_j_p90"] = round(_quantile(gpu_js, 0.90), 4)
                        if gpu_pairs:
                            entry["curve_gpu"] = _binned_median_curve(gpu_pairs)
                    if it_js:
                        entry["it_j_p10"] = round(_quantile(it_js, 0.10), 4)
                        entry["it_j_p25"] = round(_quantile(it_js, 0.25), 4)
                        entry["it_j_p50"] = round(_quantile(it_js, 0.50), 4)
                        entry["it_j_p75"] = round(_quantile(it_js, 0.75), 4)
                        entry["it_j_p90"] = round(_quantile(it_js, 0.90), 4)
                        if it_pairs:
                            entry["curve_it"] = _binned_median_curve(it_pairs)
                    if ratios:
                        entry["it_to_gpu_ratio"] = round(statistics.median(ratios), 3)
                    rows_out.append(entry)

        if rows_out:
            models_out[or_model] = {
                "ix_model": ix_model,
                "rows": rows_out,
            }
            print(f"[ok] {or_model} ({ix_model}): {len(rows_out)} single-GPU rows", file=sys.stderr)
        else:
            print(f"[empty] {or_model} ({ix_model}): 0 rows", file=sys.stderr)

    # Dense TDP-provisioned bridge rows (semi-measured: measured throughput + GPU TDP, scaled by measured_to_tdp)
    for or_model, ix_model in TDP_TARGETS.items():
        tdp_rows: list[dict] = []
        for scen_param, scen_label in SCENARIOS:
            url, payload = _fetch_tdp(ix_model, scen_param)
            if not payload:
                continue
            by_gpu: dict[tuple[str, str], list[dict]] = defaultdict(list)
            for s in payload.get("series") or []:
                gpu = (s.get("gpu") or "").lower().strip()
                hw_key = s.get("hwKey") or s.get("framework") or ""
                for pt in s.get("points") or []:
                    prec = (pt.get("precision") or "fp8").lower().strip()
                    y = pt.get("y")
                    if not gpu or y is None or float(y) <= 0:
                        continue
                    by_gpu[(gpu, prec)].append({**pt, "hwKey": hw_key})
            for (gpu, prec), pts in sorted(by_gpu.items()):
                js = [float(p["y"]) for p in pts]
                pairs = [(float(p["x"]), float(p["y"])) for p in pts if p.get("x") and float(p["x"]) > 0]
                intvtys = [p[0] for p in pairs]
                dates = [str(p["date"]) for p in pts if p.get("date")]
                run_ids = [str(p["runId"]) for p in pts if p.get("runId") is not None]
                hw_keys = sorted({p["hwKey"] for p in pts if p.get("hwKey")})
                entry = {
                    "gpu_family": gpu,
                    "precision": prec,
                    "scenario": scen_label,
                    "basis": "gpu_tdp_provisioned",
                    "measured_to_tdp": [0.70, 0.80, 0.95],
                    "n_points": len(js),
                    "frameworks": hw_keys,
                    "interactivity_tok_s_p50": round(statistics.median(intvtys), 2) if intvtys else None,
                    "run_id": run_ids[-1] if run_ids else None,
                    "date": max(dates) if dates else None,
                    "source": url,
                    "gpu_j_p10": round(_quantile(js, 0.10), 4),
                    "gpu_j_p25": round(_quantile(js, 0.25), 4),
                    "gpu_j_p50": round(_quantile(js, 0.50), 4),
                    "gpu_j_p75": round(_quantile(js, 0.75), 4),
                    "gpu_j_p90": round(_quantile(js, 0.90), 4),
                }
                if pairs:
                    entry["curve_gpu"] = _binned_median_curve(pairs)
                tdp_rows.append(entry)
        if tdp_rows:
            models_out[or_model] = {
                "ix_model": ix_model,
                "rows": tdp_rows,
            }
            print(f"[ok-tdp] {or_model} ({ix_model}): {len(tdp_rows)} TDP-provisioned rows", file=sys.stderr)

    # Filter aliases to those whose target was actually populated.
    aliases_out = {k: v for k, v in ALIASES.items() if v in models_out}
    return {
        "_meta": {
            "checked": dt.date.today().isoformat(),
            "source": f"SemiAnalysis InferenceX public API ({API_BASE})",
            "license": "Apache-2.0 (SemiAnalysis InferenceX benchmark data)",
            "description": (
                "Single-GPU-family, single-precision empirical energy per output token (J/out-tok, excl. PUE) "
                "across 1k/1k and 8k/1k scenarios from InferenceX sweeps (p10/p25/p50/p75/p90 across concurrency "
                "and framework configs, the median at 64 requests at once, plus quantile-binned median speed-vs-energy curves)."
            ),
            "it_to_gpu_default_ratio": 1.6,
            "caveat": "No cross-GPU pooling. The estimator reads measured GPU energy wherever a row has it and converts it to whole-server IT energy with token_carbon.hw_it_to_gpu_band() (host base 150 W per GPU plus 1.35 x GPU power; 1.60x on H100, band 1.35-1.86x). InferenceX's modelled node power is used only for rows without a GPU measurement.",
        },
        "aliases": aliases_out,
        "models": models_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Refresh data/inferencex_power.json from InferenceX API")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-partial", action="store_true",
                   help="Write even if some requests failed, keeping the previous entries for models that came back empty")
    args = p.parse_args()
    data = collect()
    if args.dry_run:
        print(json.dumps(data, indent=2)[:4000])
        return
    if not data["models"]:
        sys.exit("Refusing to overwrite output: 0 models fetched (check network access).")
    if FAILED:
        if not args.allow_partial:
            sys.exit(f"Refusing to overwrite output: {len(FAILED)} request(s) failed, so the snapshot would be "
                     "incomplete. Retry, or pass --allow-partial to keep previous entries for the gaps.")
        if args.out.exists():
            prev = json.loads(args.out.read_text())
            for k, v in (prev.get("models") or {}).items():
                data["models"].setdefault(k, v)
            for k, v in (prev.get("aliases") or {}).items():
                data["aliases"].setdefault(k, v)
        data["_meta"]["partial_refresh_failed_requests"] = len(FAILED)
    if args.out.exists():  # written by hand: which basis each kind of row has
        audit = json.loads(args.out.read_text())["_meta"].get("basis_audit")
        if audit:
            data["_meta"]["basis_audit"] = audit
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {args.out} ({len(data['models'])} canonical models, {len(data['aliases'])} aliases)", file=sys.stderr)


if __name__ == "__main__":
    main()
