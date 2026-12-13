#!/usr/bin/env python3
"""Refresh data/mlenergy_v3.json from the ungated ML.ENERGY Benchmark v3 leaderboard JSONs.

Uses Python standard library only. Default mode fetches plain JSON files from
ml-energy/leaderboard pinned to a specific commit (default: 2bdd007).
Optional --with-hf-prompts enriches rows with exact mean prompt_tokens from the
gated Hugging Face dataset (ml-energy/benchmark-v3) when HF_TOKEN and the
optional `mlenergy-data` package are available.

Licence: Apache-2.0, from the ML.ENERGY Benchmark v3 dataset
(huggingface.co/datasets/ml-energy/benchmark-v3) that the leaderboard's scripts/build_data.py
compiles these JSONs from. The leaderboard repository has no LICENSE file of its own.
Citations:
  - Chung et al., The ML.ENERGY Benchmark, NeurIPS 2025 D&B (arXiv:2505.06371)
  - Chung et al., arXiv:2601.22076

Run:
    python3 scripts/refresh_mlenergy.py
    python3 scripts/refresh_mlenergy.py --commit 2bdd007
    python3 scripts/refresh_mlenergy.py --with-hf-prompts
"""
import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "mlenergy_v3.json"
DEFAULT_COMMIT = "2bdd007"
RAW_BASE = "https://raw.githubusercontent.com/ml-energy/leaderboard/{commit}/public/data/models/{filename}"

# Target files at ml-energy/leaderboard@2bdd007:
# (filename, openrouter_model_id, is_dense)
TARGETS: list[tuple[str, str, bool]] = [
    # Dense models (chat + reasoning where available)
    ("meta-llama__Llama-3.1-8B-Instruct__lm-arena-chat.json", "meta-llama/llama-3.1-8b-instruct", True),
    ("meta-llama__Llama-3.1-70B-Instruct__lm-arena-chat.json", "meta-llama/llama-3.1-70b-instruct", True),
    ("meta-llama__Llama-3.3-70B-Instruct__lm-arena-chat.json", "meta-llama/llama-3.3-70b-instruct", True),
    ("meta-llama__Llama-3.1-405B-Instruct__lm-arena-chat.json", "meta-llama/llama-3.1-405b-instruct", True),
    ("meta-llama__Llama-3.1-405B-Instruct-FP8__lm-arena-chat.json", "meta-llama/llama-3.1-405b-instruct", True),
    ("Qwen__Qwen3-8B__lm-arena-chat.json", "qwen/qwen3-8b", True),
    ("Qwen__Qwen3-8B__gpqa.json", "qwen/qwen3-8b", True),
    ("Qwen__Qwen3-14B__lm-arena-chat.json", "qwen/qwen3-14b", True),
    ("Qwen__Qwen3-14B__gpqa.json", "qwen/qwen3-14b", True),
    ("Qwen__Qwen3-32B__lm-arena-chat.json", "qwen/qwen3-32b", True),
    ("Qwen__Qwen3-32B__gpqa.json", "qwen/qwen3-32b", True),
    ("google__gemma-3-12b-it__lm-arena-chat.json", "google/gemma-3-12b-it", True),
    ("google__gemma-3-27b-it__lm-arena-chat.json", "google/gemma-3-27b-it", True),
    # MoE cross-check models
    ("openai__gpt-oss-20b__gpqa.json", "openai/gpt-oss-20b", False),
    ("openai__gpt-oss-120b__gpqa.json", "openai/gpt-oss-120b", False),
    ("Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json", "qwen/qwen3-30b-a3b", False),
    ("Qwen__Qwen3-30B-A3B-Thinking-2507__gpqa.json", "qwen/qwen3-30b-a3b", False),
    ("Qwen__Qwen3-235B-A22B-Instruct-2507__lm-arena-chat.json", "qwen/qwen3-235b-a22b", False),
    ("Qwen__Qwen3-235B-A22B-Instruct-2507-FP8__lm-arena-chat.json", "qwen/qwen3-235b-a22b", False),
    ("Qwen__Qwen3-235B-A22B-Thinking-2507__gpqa.json", "qwen/qwen3-235b-a22b", False),
    ("Qwen__Qwen3-235B-A22B-Thinking-2507-FP8__gpqa.json", "qwen/qwen3-235b-a22b", False),
    ("meta-llama__Llama-4-Maverick-17B-128E-Instruct-FP8__lm-arena-chat.json", "meta-llama/llama-4-maverick", False),
    ("meta-llama__Llama-4-Scout-17B-16E-Instruct__lm-arena-chat.json", "meta-llama/llama-4-scout", False),
    ("deepseek-ai__DeepSeek-V3.1__lm-arena-chat.json", "deepseek/deepseek-v3.1", False),
    ("deepseek-ai__DeepSeek-R1-0528__gpqa.json", "deepseek/deepseek-r1", False),
]

PREC_NORM = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "fp8": "fp8",
    "float8": "fp8",
    "mxfp4": "mxfp4",
    "fp4": "fp4",
}

# Known non-monotonic scheduling artefacts in ML.ENERGY v3 sweeps (model_id, task, gpu_model, num_gpus, max_num_seqs)
KNOWN_ARTEFACTS: set[tuple[str, str, str, int, int]] = {
    ("meta-llama/Llama-3.1-8B-Instruct", "lm-arena-chat", "B200", 1, 128),
}


# Requests that failed (network error or non-404 HTTP status). A 404 is an authoritative "no data";
# anything else means the snapshot would be incomplete, so main() refuses to overwrite (audit 58).
FAILED: list[str] = []


def _fetch_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "grams-per-token/0.3"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [skip] {url}: HTTP {e.code}", file=sys.stderr)
        if e.code != 404:
            FAILED.append(url)
        return None
    except Exception as e:
        print(f"  [warn] {url}: {e}", file=sys.stderr)
        FAILED.append(url)
        return None


def _norm_precision(raw: str | None, model_id: str) -> str:
    s = (raw or "").strip().lower()
    if s in PREC_NORM:
        return PREC_NORM[s]
    if "fp8" in s or "fp8" in model_id.lower():
        return "fp8"
    if "fp4" in s or "gpt-oss" in model_id.lower():
        return "mxfp4"
    return s or "bf16"


# Pinned so the optional importer names one release to install, not whatever was published last.
# Another installed version still runs, with a warning.
MLENERGY_DATA_VERSION = "0.5.0"


def _load_hf_prompt_lengths() -> dict[tuple[str, str, str, int, int], float]:
    """Optional Step-9 enrichment: pull mean prompt_tokens from ml-energy/benchmark-v3."""
    if not os.environ.get("HF_TOKEN"):
        sys.exit("--with-hf-prompts requires HF_TOKEN (accept terms at huggingface.co/datasets/ml-energy/benchmark-v3).")
    try:
        from mlenergy.data.records import LLMRuns  # type: ignore
    except ImportError:
        sys.exit(f"--with-hf-prompts requires optional package `mlenergy-data` (`pip install mlenergy-data=={MLENERGY_DATA_VERSION}`).")
    import importlib.metadata
    installed = importlib.metadata.version("mlenergy-data")
    if installed != MLENERGY_DATA_VERSION:
        print(f"warning: mlenergy-data {installed} is installed; this importer pins {MLENERGY_DATA_VERSION}.", file=sys.stderr)
    out: dict[tuple[str, str, str, int, int], float] = {}
    for r in LLMRuns.from_hf():
        if not getattr(r, "is_stable", True):
            continue
        pt = getattr(r, "avg_prompt_len", None) or getattr(r, "prompt_tokens", None)
        if pt is None:
            continue
        key = (r.model_id, r.task, str(r.gpu_model).upper(), int(r.num_gpus), int(r.max_num_seqs))
        out[key] = round(float(pt), 1)
    return out


def collect(commit: str, with_hf_prompts: bool = False) -> dict:
    hf_prompts = _load_hf_prompt_lengths() if with_hf_prompts else {}
    rows_out: list[dict] = []
    source_tag = f"ml-energy/leaderboard@{commit}"

    for fname, or_model, is_dense in TARGETS:
        url = RAW_BASE.format(commit=commit, filename=fname)
        payload = _fetch_json(url)
        if not payload:
            continue
        model_id = payload.get("model_id") or fname.split("__")[0]
        task = payload.get("task") or fname.split("__")[-1].replace(".json", "")
        prec = _norm_precision(payload.get("weight_precision"), model_id)
        tot_b = payload.get("total_params_billions")
        act_b = payload.get("activated_params_billions")
        configs = payload.get("configurations") or []
        kept = 0
        for c in configs:
            j = c.get("energy_per_token_joules")
            if j is None or float(j) <= 0:
                continue
            gpu = str(c.get("gpu_model") or "").upper().strip()
            if gpu not in {"H100", "B200"}:
                continue
            n_gpus = int(c.get("num_gpus") or 1)
            tp = int(c.get("tensor_parallel") or c.get("tp") or n_gpus)
            max_seqs = int(c.get("max_num_seqs") or 0)
            if max_seqs <= 0:
                continue
            art_key = (model_id, task, gpu, n_gpus, max_seqs)
            row = {
                "model_id": model_id,
                "openrouter_id": or_model,
                "is_dense": is_dense,
                "precision": prec,
                "total_params_b": round(float(tot_b), 2) if tot_b is not None else None,
                "active_params_b": round(float(act_b), 2) if act_b is not None else None,
                "task": task,
                "gpu_model": gpu,
                "num_gpus": n_gpus,
                "tp": tp,
                "max_num_seqs": max_seqs,
                "avg_batch_size": round(float(c.get("avg_batch_size") or max_seqs), 2),
                "energy_per_token_joules": round(float(j), 5),
                "avg_output_len": round(float(c["avg_output_len"]), 1) if c.get("avg_output_len") is not None else None,
                "median_itl_ms": round(float(c["median_itl_ms"]), 3) if c.get("median_itl_ms") is not None else None,
                "avg_power_watts": round(float(c["avg_power_watts"]), 1) if c.get("avg_power_watts") is not None else None,
                "basis": "gpu_measured",
                "source": source_tag,
                "known_artefact": art_key in KNOWN_ARTEFACTS,
            }
            if art_key in hf_prompts:
                row["avg_prompt_len"] = hf_prompts[art_key]
            rows_out.append(row)
            kept += 1
        print(f"[ok] {model_id} ({task}, {prec}): {kept} rows", file=sys.stderr)

    # Sort deterministically
    rows_out.sort(key=lambda r: (r["model_id"], r["task"], r["gpu_model"], r["num_gpus"], r["max_num_seqs"]))

    # Mark >5% J/token increases at higher concurrency for inspection only. They are kept in every
    # statistic: only KNOWN_ARTEFACTS (documented with independent evidence) are excluded.
    by_series: dict[tuple[str, str, str, int], list[dict]] = {}
    for r in rows_out:
        by_series.setdefault((r["model_id"], r["task"], r["gpu_model"], r["num_gpus"]), []).append(r)
    for series in by_series.values():
        prev_j = None
        for r in series:
            j = r["energy_per_token_joules"]
            if prev_j is not None and j > prev_j * 1.05:
                r["non_monotonic"] = True
            else:
                prev_j = j

    return {
        "_meta": {
            "checked": dt.date.today().isoformat(),
            "source": f"https://github.com/ml-energy/leaderboard/tree/{commit}/public/data/models",
            "commit": commit,
            "license": "Apache-2.0, the licence of the ML.ENERGY Benchmark v3 dataset (https://huggingface.co/datasets/ml-energy/benchmark-v3), from which ml-energy/leaderboard's scripts/build_data.py compiles these JSONs; the leaderboard repository itself has no LICENSE file",
            "citations": [
                "Chung, J.-W. et al. (2025), The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization, NeurIPS 2025 D&B (arXiv:2505.06371).",
                "Chung, J.-W. et al. (2026), arXiv:2601.22076.",
            ],
            "basis": "gpu_measured",
            "prefill_folded_in": True,
            "serving_stack": "vLLM 0.11.1 (chunked prefill, steady-state Zeus GPU energy)",
            "reference_chat_context_tokens": 700,
            "caveat": (
                "GPU-only steady-state energy per output token (Zeus/NVML) with chunked prefill folded into the window. "
                "Convert to whole-server IT energy with token_carbon.it_to_gpu_band() (1.60x on H100, band 1.35-1.86x). "
                "Prompt lengths are not in the ungated leaderboard JSON; run with --with-hf-prompts and HF_TOKEN to populate avg_prompt_len."
            ),
        },
        "rows": rows_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Refresh data/mlenergy_v3.json from ml-energy/leaderboard JSONs")
    p.add_argument("--commit", default=DEFAULT_COMMIT, help="Pinned git commit in ml-energy/leaderboard")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--with-hf-prompts", action="store_true", help="Also pull avg_prompt_len from gated HF dataset")
    p.add_argument("--allow-partial", action="store_true",
                   help="Write even if some requests failed, keeping the previous rows of models that came back empty")
    args = p.parse_args()
    data = collect(args.commit, with_hf_prompts=args.with_hf_prompts)
    if not data["rows"]:
        sys.exit("Refusing to overwrite output: 0 rows fetched (check network access).")
    if FAILED:
        if not args.allow_partial:
            sys.exit(f"Refusing to overwrite output: {len(FAILED)} request(s) failed, so the snapshot would be "
                     "incomplete. Retry, or pass --allow-partial to keep previous rows for the gaps.")
        if args.out.exists():
            got = {(r["model_id"], r["task"]) for r in data["rows"]}
            prev = json.loads(args.out.read_text()).get("rows") or []
            data["rows"].extend(r for r in prev if (r["model_id"], r["task"]) not in got)
        data["_meta"]["partial_refresh_failed_requests"] = len(FAILED)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {args.out} ({len(data['rows'])} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
