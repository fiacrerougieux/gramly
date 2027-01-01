#!/usr/bin/env python3
"""Generate and verify browser and dashboard estimator inputs from Python and JSON.

Eliminates manual constant drift between token_carbon.py / data/*.json and the web page.
Standard library only.

Usage:
    python3 scripts/sync_web_constants.py          # regenerate assets and script URLs
    python3 scripts/sync_web_constants.py --check  # exit non-zero for any stale output
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import html as _html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from disclosure import TIERS, USAGE_CRITERIA, grade_level, provider_scores, tier_for_share  # noqa: E402
import label  # noqa: E402
import report  # noqa: E402
import router  # noqa: E402
import token_carbon as tc  # noqa: E402
from scripts.site_assets import versioned  # noqa: E402

HTML_PATH = ROOT / "docs" / "estimator.js"
INDEX_HTML_PATH = ROOT / "docs" / "calculator.html"
DC_POWER_JSON_PATH = ROOT / "data" / "dc_power_hierarchy.json"
DC_POWER_JS_PATH = ROOT / "docs" / "dc-power-data.js"
BOUNDARY_GAPS_PATH = ROOT / "data" / "boundary_gaps.json"
BEGIN_MARKER = "// >>> BEGIN GENERATED CONSTANTS (scripts/sync_web_constants.py) >>>"
END_MARKER = "// <<< END GENERATED CONSTANTS <<<"

# Web calculator model catalogue: (display_name, openrouter_id)
WEB_MODELS: list[tuple[str, str]] = [
    ("Llama 3.1 8B", "meta-llama/llama-3.1-8b-instruct"),
    ("Qwen3 14B", "qwen/qwen3-14b"),
    ("Mistral Small 3.1", "mistralai/mistral-small-3.1-24b-instruct"),
    ("Gemma 3 27B", "google/gemma-3-27b-it"),
    ("Gemma 4 26B A4B", "google/gemma-4-26b-a4b-it"),
    ("Gemma 4 31B", "google/gemma-4-31b-it"),
    ("Qwen3 32B", "qwen/qwen3-32b"),
    ("Llama 3.3 70B", "meta-llama/llama-3.3-70b-instruct"),
    ("Llama 3.1 405B", "meta-llama/llama-3.1-405b-instruct"),
    ("Llama 4 Maverick", "meta-llama/llama-4-maverick"),
    ("Qwen3 235B A22B", "qwen/qwen3-235b-a22b"),
    ("Qwen3.5 397B A17B", "qwen/qwen3.5-397b-a17b"),
    ("DeepSeek V3 / R1", "deepseek/deepseek-r1"),
    ("Kimi K2.5", "moonshotai/kimi-k2.5"),
    ("GLM-5", "z-ai/glm-5"),
    ("MiniMax M2.5", "minimax/minimax-m2.5"),
    ("gpt-oss-120b", "openai/gpt-oss-120b"),
    ("Qwen3 Coder 30B A3B", "qwen/qwen3-coder-30b-a3b-instruct"),
    ("Qwen3 Coder 480B A35B", "qwen/qwen3-coder"),
]

# Prices come from data/list_prices.json (dated OpenRouter list prices, the same file the usage
# report reads), so the page and the report cannot quote different prices for one model.
LIST_PRICES_PATH = ROOT / "data" / "list_prices.json"
# Page models listed there only under a dated id.
PRICE_ALIASES = report.PRICE_ALIASES
# Page models OpenRouter no longer lists: indicative USD per 1M tokens (prompt, completion), and the
# page labels them "indicative" rather than "list".
UNLISTED_PRICES_PER_M: dict[str, tuple[float, float]] = {
    "meta-llama/llama-3.1-405b-instruct": (0.80, 1.00),
}


def power_shares() -> dict[str, dict[int, float]]:
    """Implied share of the GPU power limit by batch size, where it is above 1."""
    out: dict[str, dict[int, float]] = {}
    for model in tc.MOE_ROUTING:
        for regime in ("single_node", "interactive", "single_stream") if model in tc.MODELS else ():
            gen = {"model": model, "native_tokens_prompt": 500, "native_tokens_completion": 500}
            used = tc.footprint(gen, zones=["DE"], offline=True, serving_regime=regime).provenance
            if (used["implied_gpu_power_share"] or 0) > 1:
                out.setdefault(model, {})[used["batch"]] = used["implied_gpu_power_share"]
    return out


def web_prices(path: Path = LIST_PRICES_PATH) -> tuple[dict[str, list[float]], dict[str, str], str]:
    """(prices per page model, basis 'list' or 'indicative' per model, the list's as-of date)."""
    lp = json.loads(path.read_text())
    prices: dict[str, list[float]] = {}
    basis: dict[str, str] = {}
    for _, mid in WEB_MODELS:
        row = report.list_price(mid, rows=lp["models"])
        if row and row.get("input") is not None and row.get("output") is not None:
            prices[mid], basis[mid] = [row["input"], row["output"]], "list"
        elif mid in UNLISTED_PRICES_PER_M:
            prices[mid], basis[mid] = list(UNLISTED_PRICES_PER_M[mid]), "indicative"
        else:
            raise SystemExit(f"No list price for {mid} in {path.name}: check report.PRICE_ALIASES or "
                             "UNLISTED_PRICES_PER_M in scripts/sync_web_constants.py")
    return prices, basis, lp["_meta"]["as_of"]


# Web calculator provider presets: (display_name, provider_name, tag)
WEB_PROVIDERS: list[tuple[str, str, str]] = [
    ("Amazon Bedrock · eu-north-1 (Stockholm)", "Amazon Bedrock", "amazon-bedrock/eu-north-1"),
    ("Nebius · Finland", "Nebius", "nebius/eu-north1"),
    ("Mistral · eu (FR)", "Mistral", "mistral/eu"),
    ("Amazon Bedrock · eu-west-1", "Amazon Bedrock", "amazon-bedrock/eu-west-1"),
    ("Google Vertex · europe-west4", "Google", "google-vertex/europe-west4"),
    ("Google Vertex · us", "Google", "google-vertex/us"),
    ("Google AI Studio (TPU)", "Google AI Studio", "google-ai-studio/global"),
    ("Amazon Bedrock · us", "Amazon Bedrock", "amazon-bedrock/us"),
    ("Azure · Global Standard", "Azure", "azure/global"),
    ("Crusoe", "Crusoe", "crusoe"),
    ("CoreWeave", "CoreWeave", "coreweave"),
    ("DeepInfra", "DeepInfra", "deepinfra"),
    ("Fireworks · us", "Fireworks", "fireworks/us"),
    ("Together · us", "Together", "together/us"),
    ("OpenAI (US + ERCOT BTM)", "OpenAI", "openai"),
    ("Groq", "Groq", "groq"),
    ("Cerebras", "Cerebras", "cerebras"),
    ("SambaNova", "SambaNova", "sambanova"),
    ("Tenstorrent", "Tenstorrent", "tenstorrent"),
    ("xAI (TVA + BTM gas)", "xAI", "xai"),
    ("Alibaba (SG)", "Alibaba", "alibaba"),
    ("DeepSeek (H800)", "DeepSeek", "deepseek"),
    ("Chutes", "Chutes", "chutes"),
    ("Scaleway Serverless · Paris", "Scaleway Serverless", "scaleway/paris"),
    ("Relace", "Relace", "relace"),
    ("Morph", "Morph", "morph"),
    ("Wafer", "Wafer", "wafer"),
    ("Particle AI", "Particle AI", "particle-ai"),
    ("InferenceNet", "InferenceNet", "inference-net"),
    ("Sail Research", "Sail Research", "sail-research"),
    ("Pareto Inference", "Pareto Inference", "pareto-inference"),
    ("Pearl Research", "Pearl Research", "pearl-research"),
    ("Claude Platform on AWS", "Claude Platform on AWS", "claude-on-aws"),
    ("ModelRun", "ModelRun", "modelrun"),
    ("Modular", "Modular", "modular"),
]

def _serves_obj(pe: dict, tag: str) -> dict | None:
    """Dated served-model catalogue for a web preset's tag region, or None when unchecked."""
    sv = pe.get("serves")
    if not sv or "/" not in tag:
        return None
    for seg in tag.lower().split("/")[1:]:
        cat = sv.get(seg)
        if isinstance(cat, dict):
            return {"m": list(cat.get("models", [])), "n": dict(cat.get("notes", {})), "d": sv.get("as_of")}
    return None


# Browser region names use a colon after the cloud name. Keep the pinned
# mapping in one place, independent of the machine's downloaded region map.
CLOUD_MAP = {key.replace("-", ":", 1): zone for key, zone in tc.grid.REGION_FALLBACK.items()}

HW_SHORT_LABELS: dict[str, str] = {
    "h100": "NVIDIA H100",
    "h800": "NVIDIA H800",
    "h200": "NVIDIA H200",
    "b200": "NVIDIA B200",
    "b300": "NVIDIA B300",
    "gb200": "NVIDIA GB200",
    "gb300": "NVIDIA GB300",
    "mi355x": "AMD MI355X",
    "mi300x": "AMD MI300X",
    "mi325x": "AMD MI325X",
    "tpu_v4": "Google TPU v4",
    "tpu_v5e": "Google TPU v5e",
    "tpu_v5p": "Google TPU v5p",
    "tpu_v6e": "Google TPU v6e",
    "tpu_v7": "Google TPU v7 Ironwood",
    "trainium2": "AWS Trainium2",
    "trainium3": "AWS Trainium3",
    "ascend_910c": "Huawei Ascend 910C",
    "ascend_950pr": "Huawei Ascend 950PR (est.)",
    "zhenwu_810e": "Alibaba Zhenwu 810E (est.)",
    "rtx6000pro": "NVIDIA RTX PRO 6000 (est.)",
    "h100_nvl": "NVIDIA H100 NVL (est.)",
    "a100": "NVIDIA A100 (est.)",
    "vr200": "NVIDIA Vera Rubin (est.)",
    "h20": "NVIDIA H20 (est.)",
    "maia200": "Microsoft Maia 200 (est.)",
}


# Chip logo: [short code, family motif] for the page's chip badges (original marks, not vendor logos).
HW_LOGO: dict[str, list[str]] = {
    "h100": ["H100", "nv"], "h800": ["H800", "nv"], "h200": ["H200", "nv"], "b200": ["B200", "nv"],
    "b300": ["B300", "nv"], "gb200": ["GB200", "nv"], "gb300": ["GB300", "nv"], "vr200": ["VR200", "nv"],
    "h20": ["H20", "nv"], "mi300x": ["MI300X", "amd"], "mi325x": ["MI325X", "amd"], "mi355x": ["MI355X", "amd"],
    "tpu_v4": ["v4", "tpu"], "tpu_v5e": ["v5e", "tpu"], "tpu_v5p": ["v5p", "tpu"], "tpu_v6e": ["v6e", "tpu"],
    "tpu_v7": ["v7", "tpu"], "trainium2": ["Trn2", "trn"], "trainium3": ["Trn3", "trn"],
    "ascend_910c": ["910C", "asc"], "ascend_950pr": ["950PR", "asc"],
    "zhenwu_810e": ["810E", "zw"], "rtx6000pro": ["PRO6K", "nv"], "h100_nvl": ["NVL", "nv"], "a100": ["A100", "nv"], "maia200": ["M200", "maia"],
}
NON_GPU_LOGO = {"groq": ["LPU", "lpu"], "cerebras": ["WSE-3", "wse"], "sambanova": ["RDU", "rdu"], "tenstorrent": ["TT", "tt"]}


def _js(obj) -> str:
    # Em-dashes in verbatim quotes are escaped so the page source passes the CI prose check; they still render.
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("\u2014", "\\u2014")


def _weights_dict(spec) -> dict[str, float]:
    if isinstance(spec, str):
        return {spec.lower(): 1.0}
    tot = sum(spec.values()) or 1.0
    return {k.lower(): round(float(v) / tot, 4) for k, v in spec.items()}


def model_tuple(lbl: str, mid: str) -> list:
    """The JS estimator's positional model record, including local attention layers."""
    tot_b, act_b = tc.MODELS[mid]
    nat_bits = tc.QUANT_TO_BITS.get(tc.MODEL_NATIVE_QUANT.get(mid), tc.QUANT_BITS)
    arch = tc.model_arch(mid, tot_b, act_b)
    l_star, _ = tc.model_context_profile(mid, tot_b, act_b)
    kv_bytes = int(round(tc.model_kv_bytes_per_tok(mid, tot_b, act_b)))
    rt = list(tc.MOE_ROUTING[mid]) if mid in tc.MOE_ROUTING else None
    kv_loc_b, kv_win = tc.model_kv_local(mid)
    kv_loc = [int(round(kv_loc_b)), int(kv_win)] if kv_loc_b > 0 and kv_win > 0 else None
    return [lbl, mid, tot_b, act_b, nat_bits, arch, int(l_star), kv_bytes, rt, kv_loc]


def dashboard_grid(provider: str | None, day: str | None) -> dict:
    """Annual grid inputs for a dashboard call without an endpoint tag."""
    candidates, confidence = tc.candidate_zones(provider, at_iso=day)
    pue, source = tc.provider_pue_band(provider, zones=candidates)
    zones = list(dict.fromkeys(CLOUD_MAP.get(z, z) for z in candidates))
    spec = tc.provider_btm_spec(provider)
    bands = [tc.blend_zone_intensity({"zone": z, "carbonIntensity": tc.ANNUAL_INTENSITY[z]["intensity"],
                                      "basis": tc.ANNUAL_INTENSITY[z]["basis"]}, spec, day) for z in zones]
    mid, weighted = tc.weighted_zone_mean(zones, [b[1] for b in bands], tc.zone_weights(zones, provider))
    entry = tc.PROVIDER_ZONES.get(provider or "", {})
    if entry.get("annual_span"):
        bands.extend((a["intensity"],) * 3 for a in tc.ANNUAL_INTENSITY.values())
    alt = entry.get("pue_alternative")
    conf = f"provider table: {confidence}" if confidence else "unknown – range over default candidates"
    ng = tc.PROVIDER_HARDWARE["non_gpu_profiles"].get(provider, {})
    quality = tc.data_quality({
        "grid_missing_zones": entry.get("unresolved_region"),
        "model_size_source": "published", "pue_source": source,
        "hardware_source": tc.resolve_hardware(provider, "", 1, 1)["hardware_source"],
        "embodied_basis": ng.get("embodied_status", "unreported_proxy"),
    }, conf)
    # Python 3.12 changed floating-point summation. Drop sub-nanogram
    # differences so generated profiles and cache revisions stay portable.
    return {**({"annualSpan": True} if entry.get("annual_span") else {}),
            "zones": sorted(zones), "conf": conf, "pueBand": pue, "quality": quality,
            "grid": {**({"alternative": tc.provider_pue_band(alt)[0]} if alt else {}),
                     "lo": min(b[0] for b in bands), "md": round(mid, 9), "hi": max(b[2] for b in bands)},
            "gridWeighting": "capacity_prior" if weighted else "equal"}


def dashboard_profile(provider: str | None) -> dict:
    """Evaluate the Python resolver only at changes of site availability or onsite power."""
    entry = tc.PROVIDER_ZONES.get(provider, {})
    periods = list(entry.get("zone_dates", {}).values())
    for plant in entry.get("btm", {}).get("onsite_gen", []):
        periods.extend(plant.get("phases", []))
    starts = {period["start_date"] for period in periods if period.get("start_date")}
    for period in periods:
        if end := period.get("end_date"):
            starts.add((datetime.date.fromisoformat(end) + datetime.timedelta(days=1)).isoformat())
    dated = []
    if starts:
        for day in sorted(starts | {"0001-01-01"}, reverse=True):
            dated.append({"since": day, **dashboard_grid(provider, day)})

    def hardware(model: str) -> dict:
        return {"hwMoe": tc.resolve_hardware(provider, model, 100, 10)["weights"],
                "hwDen": tc.resolve_hardware(provider, model, 1, 1)["weights"]}

    fleet = hardware("")
    gemini = hardware("google/gemini-")
    return {**fleet, "gemini": gemini if gemini != fleet else None,
            "chip": tc.NON_GPU_PROVIDERS.get(provider), "defaultGrid": dashboard_grid(provider, None),
            "dated": dated}


def sync_dashboard_profiles(check_only: bool) -> bool:
    """The npm fallback has no Python process at runtime. Keep its priors in Python."""
    path = ROOT / "app/src/estimator_profiles.ts"
    if not (ROOT / "app").is_dir():  # Python sdists exclude the dashboard.
        return True
    web_ids = {mid for _, mid in WEB_MODELS}
    lines = [
        "// Generated by scripts/sync_web_constants.py from the Python estimator and curated tables.",
        "// Do not edit by hand. Newest dated grid first. Undated calls use defaultGrid.",
        f"export const PRICE_ALIASES: Record<string, string> = {_js(report.PRICE_ALIASES)};",
        f"export const MODEL_ALIASES: Record<string, string> = {_js(tc._MODEL_ALIASES)};",
        "export const EXTRA_MODELS = [",
        *(f"  {_js(model_tuple(mid, mid))}," for mid in tc.MODELS if mid not in web_ids),
        "];",
        "export const PROVIDER_PROFILES = {",
        *(f"  {_js(name or '')}: {_js(dashboard_profile(name))}," for name in (None, *tc.PROVIDER_ZONES)),
        "};",
    ]
    generated = "\n".join(lines) + "\n"
    # The importer can reuse an unchanged file only if its estimator inputs
    # still match. Normalise line endings as we do for browser asset URLs.
    revision = hashlib.sha256(generated.encode())
    for name in ("docs/estimator.js", "token_carbon.py", "grid.py", "report.py",
                 "app/sidecar/emissions_server.py", "app/src/js_fallback.ts", "app/src/importers/speeds.ts", "data/model_speeds.json",
                 "data/closed_model_sizes.json", "data/list_prices.json"):
        revision.update((ROOT / name).read_text(encoding="utf-8").encode())
    generated += f'export const ESTIMATOR_REVISION = "{revision.hexdigest()[:16]}";\n'
    if path.exists() and path.read_text(encoding="utf-8") == generated:
        return True
    if check_only:
        return False
    path.write_text(generated, encoding="utf-8")
    return True


def build_generated_block() -> str:
    lines: list[str] = [BEGIN_MARKER]

    # 1. Core physics & embodied constants
    lines.append(
        f"const A={tc.ALPHA},BE={tc.BETA},G={tc.GAMMA},"
        f"LIFE={tc.LIFETIME_S},LIFE_LO={tc.LIFETIME_S_LOW},LIFE_HI={tc.LIFETIME_S_HIGH},"
        f"SRV_EMB_KG={tc.SERVER_EMBODIED_KG},GPU_EMB_KG={tc.GPU_EMBODIED_KG},"
        f"INFRA_UP={_js(list(tc.INFRA_EMBODIED_UPLIFT_BAND))},COVERAGE={_js(list(tc.RANGE_COVERAGE))};"
    )
    lines.append(
        f"const D_AW={tc.DENSE_A_W_J_PER_GB},D_C={tc.DENSE_C_J_PER_B_TOK_H100},"
        f"D_MIN_B={tc.DENSE_MIN_PARAMS_B},ML_REF_CTX={tc.MLENERGY_REF_CONTEXT},"
        f"ML_FOLD_IN={tc.MLENERGY_FOLDED_IN_PER_OUT},KAPPA_MOE={tc.KAPPA_MOE_GPU},"
        f"KV_BETA={tc.KV_BETA_J_PER_GB};"
    )
    lines.append(
        f"const D_B_BAND={_js(list(tc.DENSE_BATCH_BAND))},"
        f"D_FIT={_js(list(tc.DENSE_FIT_RESIDUAL_BAND))},"
        f"KAPPA_BAND={_js(list(tc.KAPPA_MOE_BAND))},"
        f"FP4_PEN={_js(list(tc.FP4_EMULATION_PENALTY_BAND))};"
    )
    lines.append(f"const SERVICE_KEYS={_js(tc.PROVIDER_ALIASES)};")
    lines.append(f"const SPECIALIST_SERVICES={_js(tc.SPECIALIST_PROVIDERS)};")
    lines.append(f"const SPECIALIST_MODELS={_js(tc.CATALOGUE['specialist_models'])};")
    lines.append(f"const ROUTE_SUFFIXES={_js(sorted(tc.OPENROUTER_MODEL_SUFFIXES))};")
    lines.append(f"const SERVER_PROFILES={_js(tc.SERVER_PROFILES)};")
    lines.append(f"const ENERGY_METHODS={_js(tc.ENERGY_METHODS)},SERVER_SPREAD={_js(tc.SERVER_SPREAD)};")
    lines.append(
        f"const REGIMES={_js(tc.SERVING_REGIME_BATCH)},"
        f"AGENTIC_HOST={_js(list(tc.AGENTIC_SINGLE_STREAM_HOST_BAND))},"
        f"UNSHARED_LOAD={_js(list(router.UNSHARED_LOAD_BAND_DEFAULT))};"
    )
    lines.append(f"const QBYTES={_js(tc.QUANT_TO_BYTES)};")
    lines.append(
        f"const PRE_WH_B={tc.PREFILL_WH_PER_B_ACTIVE_BF16},"
        f"MFU={_js(list(tc.PREFILL_MFU_BAND))},"
        f"CREAD={_js(list(tc.CACHE_READ_FRACTION_BAND))};"
    )
    lines.append(
        f"const IDLE={_js([tc.IDLE_OVERHEAD_LOW, tc.IDLE_OVERHEAD_MID, tc.IDLE_OVERHEAD_HIGH_B64])},"
        f"IT_RATIO={_js(list(tc.IT_TO_GPU_RATIO_BAND))},"
        f"SRV_SLOPE={tc.SERVER_GPU_SLOPE},SRV_BASE_W={tc.SERVER_NON_GPU_W};"
    )
    lines.append(f"const LOAD_SCENARIOS={_js([list(c) for c in tc.LOAD_SCENARIOS])},"
                 f"LOAD_NOTE={_js(tc.LOAD_SCENARIO_NOTE)};")
    pue_cls = {k: list(v) for k, v in tc.PUE_CLASS_BANDS.items()}
    lines.append(f"const PUE_CLS={_js(pue_cls)};")
    lines.append(f"const PUE_DEF={_js(list(tc.DEFAULT_PUE_BAND))};")
    contexts = {arch: tc.ARCH_DEFAULT_CONTEXT[arch][0] for arch in tc.FALLBACK_KV}
    lines.append(f"const SIZE_CONTEXT={_js(contexts)},SIZE_KV={_js(tc.FALLBACK_KV)},"
                 f"SIZE_BAND={_js(tc.UNLISTED_SIZE_BAND)};")

    # 2. Annual zone intensities & cloud mapping
    zi = {z: e["intensity"] for z, e in tc.ANNUAL_INTENSITY.items()}
    direct_z = [
        z for z, e in tc.ANNUAL_INTENSITY.items()
        if "direct" in (e.get("basis") or "") and "lifecycle" not in (e.get("basis") or "")
    ]
    lines.append(f"const ZI={_js(zi)};")
    lines.append(f"const DIRECT_Z=new Set({_js(direct_z)});")
    lines.append(f"const CLOUD={_js(CLOUD_MAP)};")
    gr = {k: tc._DB["groups"][k] for k in ("US", "EU", "GLOBAL")}
    gr_w = {k: tc.GROUP_WEIGHTS[k] for k in ("US", "EU", "GLOBAL") if k in tc.GROUP_WEIGHTS}
    lines.append(f"const GR={_js(gr)};")
    lines.append(f"const GR_W={_js(gr_w)};")

    # 3. Hardware table & non-GPU bands
    hw_specs = tc.PROVIDER_HARDWARE["hardware"]
    hw_lines = ["const HW={"]
    hw_items = list(hw_specs.items())
    for idx, (k, sp) in enumerate(hw_items):
        entry = {
            "lbl": HW_SHORT_LABELS.get(k, sp["label"]),
            "memGb": sp["mem_gb"],
            "tdp": sp["tdp_w"],
            "embQuality": tc.data_quality({"embodied_basis": sp.get("embodied_basis", "primary_pcf")}, "")["embodied"],
            "itRatio": tc.hw_it_to_gpu_ratio(k),
            "rackProfile": sp["rack_profile"],
            "gpuEmbKg": sp["gpu_embodied_kg"],
            "srvEmbKg": sp["server_embodied_kg"],
            "lifeYr": sp.get("lifetime_years"),
            "allIn": bool(sp.get("embodied_includes_host_and_dc")),
            "fp4": bool(sp["fp4_native"]),
            "moe": sp["mult_moe"],
            "dense": sp["mult_dense"],
            "logo": HW_LOGO.get(k, [k.upper()[:6], "nv"]),
            "est": bool(sp.get("evidence_grade")),
        }
        if sp.get("opt_in"):
            entry["opt"] = True
        comma = "," if idx < len(hw_items) - 1 else ""
        hw_lines.append(f" {k}:{_js(entry)}{comma}")
    hw_lines.append("};")
    lines.extend(hw_lines)

    ng_profs = tc.PROVIDER_HARDWARE.get("non_gpu_profiles", {})
    non_gpu_bands = {k.lower(): v["mult_band"] for k, v in ng_profs.items()}
    non_gpu_emb = {k.lower(): v["embodied_kg_per_slot_band"] for k, v in ng_profs.items() if v.get("embodied_kg_per_slot_band")}
    prov_life = {k.lower(): v for k, v in tc.PROVIDER_LIFETIME_YEARS.items()}
    lines.append(f"const NON_GPU_LOGO={_js(NON_GPU_LOGO)};")
    lines.append(f"const NON_GPU_BANDS={_js(non_gpu_bands)},NON_GPU_EMB={_js(non_gpu_emb)},PROV_LIFE={_js(prov_life)};")

    # 4. Models: [name, id, totalB, activeB, nativeBits, arch, Lstar, kvBytesPerTok, routing, kvLocal]
    lines.append("// [name, id, totalB, activeB, nativeBits, arch, Lstar, kvBytesPerTok, routing, kvLocal=[bytesPerTok,window]|null]")
    m_lines = ["const MODELS=["]
    for idx, (lbl, mid) in enumerate(WEB_MODELS):
        row = model_tuple(lbl, mid)
        comma = "," if idx < len(WEB_MODELS) - 1 else ""
        m_lines.append(f" {_js(row)}{comma}")
    m_lines.append("];")
    lines.extend(m_lines)
    prices, basis, as_of = web_prices()
    lines.append(f"// USD per 1M tokens [prompt, completion]: OpenRouter list prices as of {as_of}"
                 " (data/list_prices.json), or indicative where MODEL_PRICE_BASIS says so")
    lines.append(f"const MODEL_PRICES={_js(prices)};")
    cached = {mid: report.cache_read_price(row) for mid in prices if (row := report.list_price(mid))}
    lines.append(f"const MODEL_CACHE_READ={_js(cached)};")
    lines.append(f"const MODEL_PRICE_BASIS={_js(basis)};")
    lines.append(f"const MODEL_CAVEATS={_js(tc.MODEL_CAVEATS)};")
    lines.append(f"const POWER_SHARE={_js(power_shares())};  // models and batch sizes that imply more power than the GPUs allow")
    lines.append(f"const PRICES_AS_OF={_js(as_of)};")

    # 5. Single-GPU InferenceX rows [gpu, precBits, scenario, basis, p25, p50, p75, nPoints, at64]
    lines.append("// Single-GPU InferenceX rows [gpu, precBits, scenario, basis, p25, p50, p75, nPoints, at64]")
    ix_out: dict[str, list] = {}
    for mid in tc.INFERENCEX_POWER:
        if mid not in tc.MODELS:
            continue
        rows = []
        for r in tc.INFERENCEX_POWER[mid].get("rows", []):
            if r.get("basis") == "gpu_tdp_provisioned":
                continue
            use_it = r.get("gpu_j_p50") is None and r.get("it_j_p50") is not None   # as tc._row_it_j
            pref = "it_j_" if use_it else "gpu_j_"
            rows.append([
                r["gpu_family"],
                tc.QUANT_TO_BITS.get(r["precision"], 16),
                r["scenario"],
                "it" if use_it else "gpu",
                round(float(r.get(f"{pref}p25", r[f"{pref}p10"])), 4),
                round(float(r[f"{pref}p50"]), 4),
                round(float(r.get(f"{pref}p75", r[f"{pref}p90"])), 4),
                int(r["n_points"]),
                r.get(f"{pref}at_{tc.BATCH}"),
            ])
        ix_out[mid] = rows
    lines.append(f"const IX_ROWS={_js(ix_out)};")
    lines.append(f"const IX_ALIASES={_js(tc.INFERENCEX_ALIASES)};")
    lines.append(
        'const IX_SHOW=['
        '["openai/gpt-oss-120b","b200",4],["openai/gpt-oss-120b","h200",4],'
        '["deepseek/deepseek-r1","b200",4],["deepseek/deepseek-r1","h200",8],'
        '["moonshotai/kimi-k2.5","b200",4],["z-ai/glm-5","b200",8],'
        '["qwen/qwen3.5-397b-a17b","b200",8],["minimax/minimax-m2.5","h100",8]'
        '];'
    )

    # 6. BTM specs & providers (exact pueBand & pueSrc computed by token_carbon.provider_pue_band)
    lines.append('const P=d=>d.flatMap(z=>z[0]=="@"?GR[z.slice(1)]:[z]);')

    def _btm_obj(prov_name: str) -> dict | None:
        b = tc.provider_btm_spec(prov_name)
        if not b:
            return None
        return {
            "zones": list(b["zones"]),
            "f": b["f_btm"],
            "efDir": b["ef_direct"],
            "efLife": b["ef_lifecycle"],
        }

    xai_btm = _btm_obj("xAI")
    oai_btm = _btm_obj("OpenAI")
    lines.append(
        f'const BTM_XAI={{zones:new Set({_js(xai_btm["zones"])}),f:{_js(xai_btm["f"])},'
        f'efDir:{_js(xai_btm["efDir"])},efLife:{_js(xai_btm["efLife"])}}};'
    )
    lines.append(
        f'const BTM_OAI={{zones:new Set({_js(oai_btm["zones"])}),f:{_js(oai_btm["f"])},'
        f'efDir:{_js(oai_btm["efDir"])},efLife:{_js(oai_btm["efLife"])}}};'
    )

    pdefs = tc.PROVIDER_HARDWARE.get("provider_defaults", {})
    gf = tc.PROVIDER_HARDWARE.get("global_fallback", {})
    lines.append("// [name, tag, conf, pueBand, pueSrc, zones, hwLargeMoe, hwDense, chip, btm, serves, zw, provider, disclosure, quality]")
    lines.append("// serves: {m: model slugs offered pay-per-token, n: {slug: note}, d: as-of date} or null if unchecked")
    disclosure = json.loads((ROOT / "data" / "disclosure.json").read_text(encoding="utf-8"))
    scores = provider_scores(disclosure)
    label_info = {
        "pue_categories": {p: c for p in tc.PROVIDER_ZONES
                           if (c := tc.pue_meter_boundary(p)["pue_category"]) != "undisclosed"},
        "spec_version": label.LABEL_SPEC_VERSION,
        "estimator_version": tc.__version__,
        "grid_vintage": tc._ANNUAL_DB["_meta"]["fetched"],
        "disclosure_as_of": disclosure["_meta"]["as_of"],
    }
    lines.append(f"const LABEL_INFO={_js(label_info)};")
    lines.append("const METER_BOUNDARIES=" + _js({k: v["it_boundary"] for k, v in tc.METER_BOUNDARIES.items()}) + ";")
    lines.append("const RACK_ARCH=" + _js({k: v["archetype_id"] for k, v in tc.RACK_PROFILES.items()}) + ";")
    lines.append("const DISCLOSURE_TIERS=" + _js([code for code, _, _ in TIERS]) + ";")
    overrides = {src: tc.data_quality({"hardware_source": src}, "")["hardware"]
                 for src in ("provider_model_override", "user", "gemini_tpu_assumption")}
    size_quality = {src: tc.data_quality({"model_size_source": src}, "")["model_size"]
                    for src in ("published", "user_override", "user_estimated")}
    lines.append(f"const DQ_SIZE={_js(size_quality)};")
    lines.append(f"const DQ_ENERGY={_js(tc._DQ_TIER)},DQ_HW_OVERRIDE={_js(overrides)};")
    model_hw: dict[str, dict] = {}
    for override in tc.PROVIDER_HARDWARE.get("provider_model_overrides", []):
        for model in override["models"]:
            model_hw.setdefault(override["provider"], {})[model] = _weights_dict(override["hardware"])
    lines.append(f"const MODEL_HW={_js(model_hw)};")
    alternatives = {n: tc.provider_pue_band(e["pue_alternative"])[0] for n, e in tc.PROVIDER_ZONES.items()
                    if e.get("pue_alternative")}
    gaps = [n for n, e in tc.PROVIDER_ZONES.items() if e.get("annual_span")]
    lines.append(f"const PUE_ALTERNATIVES={_js(alternatives)},ANNUAL_SPAN={_js(gaps)},"
                 f"NO_GRID_DATA={_js([n for n, e in tc.PROVIDER_ZONES.items() if e.get('unresolved_region')])};")
    p_lines = ["const PROV=["]
    for idx, (disp, pname, tag) in enumerate(WEB_PROVIDERS):
        pe = tc.PROVIDER_ZONES[pname]
        tag_arg = tag if "/" in tag else None
        raw_zones, conf_full = tc.provider_zones(pname, tag_arg)
        conf_base = conf_full.split()[0]
        pue_band, pue_src = tc.provider_pue_band(pname, zones=raw_zones)
        if pname in tc.NON_GPU_PROVIDERS:
            hw_moe = {"h100": 1.0}
            hw_den = {"h100": 1.0}
            chip = ng_profs.get(pname, {}).get("label", tc.NON_GPU_PROVIDERS[pname])
        else:
            pd = pdefs.get(pname)
            hw_moe = _weights_dict(pd["large_moe"] if pd else gf["large_moe"])
            hw_den = _weights_dict(pd["dense_or_small"] if pd else gf["dense_or_small"])
            chip = None
        btm_ref = "BTM_XAI" if pname == "xAI" else ("BTM_OAI" if pname == "OpenAI" else "null")
        # Keep original raw tag/zone list (compact @US / @EU / @GLOBAL when matching)
        z_src = raw_zones
        if raw_zones == tc._DB["groups"]["US"]:
            z_src = ["@US"]
        elif raw_zones == tc._DB["groups"]["EU"]:
            z_src = ["@EU"]
        elif raw_zones == tc._DB["groups"]["GLOBAL"]:
            z_src = ["@GLOBAL"]
        resolved_z = list(dict.fromkeys(CLOUD_MAP.get(z, z) for z in raw_zones))
        weights = tc.zone_weights(resolved_z, pname)
        # Reference the shared group only when it is the estimator's chosen
        # prior. A complete provider-specific weighting takes precedence.
        group = z_src[0][1:] if len(z_src) == 1 and z_src[0].startswith("@") else None
        if weights and group and weights == gr_w.get(group):
            zw_js = f"GR_W[{_js(group)}]"
        else:
            zw_js = _js({z: weights[z] for z in resolved_z} if weights else None)
        sv = _serves_obj(pe, tag)
        score = scores.get(pname.lower())
        disc = ({"tier": score["tier"], "pts": score["points"], "max": score["max_points"],
                 "pct": score["share_pct"]} if score else None)
        # Offline presets use published model sizes. Actual energy tier, GPU mix,
        # and user/model hardware overrides are only known at calculation time.
        quality = tc.data_quality({
            "grid_missing_zones": pe.get("unresolved_region"),
            "model_size_source": "published", "pue_source": pue_src,
            "hardware_source": tc.resolve_hardware(pname, "", 1, 1)["hardware_source"],
            "embodied_basis": ng_profs.get(pname, {}).get("embodied_status", "unreported_proxy"),
        }, conf_full)
        row_prefix = (
            f"[{_js(disp)},{_js(tag)},{_js(conf_base)},{_js(list(pue_band))},{_js(pue_src)},"
            f"{_js(z_src)},{_js(hw_moe)},{_js(hw_den)},{_js(chip)},{btm_ref},{_js(sv)},{zw_js},"
            f"{_js(pname)},{_js(disc)},{_js(quality)}]"
        )
        comma = "," if idx < len(WEB_PROVIDERS) - 1 else ""
        p_lines.append(f" {row_prefix}{comma}")
    p_lines.append("].map(([name,tag,conf,pueBand,pueSrc,z,hwMoe,hwDen,chip,btm,serves,zw,provider,disclosure,quality],idx)=>{")
    p_lines.append(" const raw=P(z);const zones=[...new Set(raw.map(x=>CLOUD[x]||x))];")
    p_lines.append(' const puePub=pueSrc.startsWith("published");')
    p_lines.append(" return{idx,name,provider,disclosure,quality,tag,conf,pue:pueBand[1],pueBand,pueSrc,puePub,zones,zw,hwMoe,hwDen,chip,btm,serves,src:raw};")
    p_lines.append("});")
    lines.extend(p_lines)

    # 6b. Provider renewable contracts (accounting overlay only; never changes the physical estimate)
    proc_js = {}
    for disp, pname, tag in WEB_PROVIDERS:
        pr = tc.provider_procurement(pname)
        if pr:
            proc_js[tag] = {"m": pr.get("matching"), "claim": pr.get("claim"), "yr": pr.get("report_year"),
                            "src": pr.get("source"), "cfe": pr.get("hourly_cfe") == "google"}
    gcp_regions = sorted({z.split(":", 1)[1] for _, pname, tag in WEB_PROVIDERS
                          for z in tc.provider_zones(pname, tag if "/" in tag else None)[0] if z.startswith("gcp:")})
    cfe_js = {r: tc.GOOGLE_CFE[r] for r in gcp_regions if r in tc.GOOGLE_CFE}
    lines.append(f"const PROC={_js(proc_js)};")
    lines.append(f"const CFE={_js(cfe_js)},CFE_YEAR={_js(tc.GOOGLE_CFE_YEAR)},EF_GAS={tc.EF_GAS_LIFECYCLE};")

    # 6c. Amortised training (data/training.json via token_carbon.training_view): g per token, separate line
    train_js = {}
    for slug in sorted(tc.TRAINING["models"]):
        v = tc.training_view(slug, 1)
        if v:
            train_js[slug] = {"g": [float(f"{v[k]:.4g}") for k in ("g_low", "g_mid", "g_high")],
                              "by": v["trainer"], "t": v["tco2e_final_run"], "n": v["lifetime_tokens"],
                              "scope": v["scope"], "src": v["src"]}
    lines.append(f"const TRAIN={_js(train_js)};")

    # 7. Provider confidence summary counts (derived directly from provider_zones.json)
    conf_counts = {"official": 0, "declared": 0, "reported": 0, "inferred": 0, "unknown": 0}
    for e in tc.PROVIDER_ZONES.values():
        c = e.get("confidence", "unknown")
        if c in conf_counts:
            conf_counts[c] += 1
    conf_js = [
        ["official", conf_counts["official"], "var(--teal)"],
        ["declared", conf_counts["declared"], "color-mix(in srgb,var(--teal) 55%,var(--bg))"],
        ["reported", conf_counts["reported"], "color-mix(in srgb,var(--teal) 25%,var(--bg))"],
        ["inferred", conf_counts["inferred"], "color-mix(in srgb,var(--teal) 12%,var(--bg))"],
        ["unknown", conf_counts["unknown"], "transparent;box-shadow:inset 0 0 0 1px var(--mute)"],
    ]
    lines.append(f"const CONF={_js(conf_js)};")

    # 8. SWE-bench Pareto study results: one versioned file feeds the site, report and advisor (audit 4)
    pr_path = HTML_PATH.parent.parent / "data" / "pareto_results.json"
    pr = json.loads(pr_path.read_text())
    lines.append(f"const PARETO_NUM={_js(pr['models'])},PARETO_CASC_NUM={_js(pr['cascades'])};")
    lines.append(END_MARKER)
    return "\n".join(lines)


PARETO_OPEN_META: list[tuple[str, str, bool, bool]] = [
    # (key, display_label, has_cache_telemetry, is_cost_trap)
    ("minimax-m2.5", "MiniMax M2.5 (high)", True, False),
    ("glm-5", "GLM 5 (high)", True, False),
    ("kimi-k2.5", "Kimi K2.5 (high)", True, False),
    ("deepseek-v3.2", "DeepSeek V3.2 (high)", True, False),
    ("kimi-k2-thinking", "Kimi K2 Thinking", False, False),
    ("minimax-m2", "MiniMax M2", True, False),
    ("deepseek-v3.2-reasoner", "DeepSeek V3.2 Reasoner", True, True),
    ("devstral-small-2512", "Devstral Small 2 (24B)", False, False),
    ("glm-4.6", "GLM 4.6 (T=1)", True, False),
    ("devstral-2512", "Devstral 2 (123B)", False, False),
]


def _esc(val: object) -> str:
    # Escape HTML entities and replace literal em-dashes with numeric entities so
    # docs/calculator.html keeps zero literal U+2014 characters while rendering verbatim quotes.
    return _html.escape(str(val), quote=True).replace("\u2014", "&#8212;")


def _fmt_dmy(date_str: str) -> str:
    if not date_str:
        return ""
    parts = date_str.split("-")
    year = int(parts[0])
    month = int(parts[1]) if len(parts) >= 2 else 1
    if len(parts) >= 3:
        dt = datetime.date(year, month, int(parts[2]))
        return f"{dt.day} {dt.strftime('%b %Y')}"
    dt = datetime.date(year, month, 1)
    return dt.strftime("%b %Y")


def _fmt_mg(v: float) -> str:
    return str(round(v)) if v >= 10 else f"{v:.1f}"


def build_static_html_blocks() -> dict[str, str]:
    """Pre-render static HTML fallback blocks for docs/calculator.html so crawlers, curl and
    no-JS readers see the scorecard, SWE-bench Pareto table and endpoint table immediately."""
    blocks: dict[str, str] = {}

    # 1. Disclosure scorecard blocks (from data/scorecard.json)
    sc_path = ROOT / "data" / "scorecard.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        lbl = {
            "location": "Where it runs",
            "pue": "PUE",
            "hardware": "Chips",
            "model_size": "Model size",
            "per_request_energy": "Energy per request",
            "accounting": "Emissions accounting",
            "water_embodied": "Water, embodied",
            "training": "Training",
        }
        crit = sc["_meta"]["criteria"]
        rub = sc["_meta"]["rubric"]
        as_of = sc["_meta"]["as_of"]
        ref = sc["_meta"]["reference_request"]
        rows = sc["rows"]

        all_mg = [
            b[k] * 1000.0
            for r in rows
            for b in r["bars"].values()
            for k in ("lo", "hi")
            if b[k] > 0
        ]
        a_log = math.log10(min(all_mg) * 0.85)
        b_log = math.log10(max(all_mg) * 1.15)

        def x_pct(g_val: float) -> str:
            return f"{(math.log10(max(g_val * 1000.0, 1e-9)) - a_log) / (b_log - a_log) * 72:.2f}"

        def sc_cell(c: str, r: dict) -> str:
            g, mix = r["grades"][c], r["mix"] if c in USAGE_CRITERIA else []
            if g["g"] == "na":
                return f'<td class="na" aria-label="{_esc(lbl[c])}: not applicable">–</td>'
            n = grade_level(r["scored"][c])
            lab = f"{lbl[c]}: {n} of 3, {rub[c][n]}"
            if mix:
                lab = f"{lbl[c]}: {r['scored'][c]} of 3, averaged over the models in use"
            squares = "".join('<i class="on"></i>' if i <= n else "<i></i>" for i in range(1, 4))
            m = f'<span class="m" aria-hidden="true">{squares}</span>'
            tip_parts = []
            if mix:
                g = {"src": "./index.html#company-" + re.sub("[^a-z0-9]+", "-", r["name"].lower()).strip("-") + f"-{c}",
                     "note": ". ".join(f"{m['name']} {m['weight']:.0%} of use, {m['grades'][c]} of 3" for m in mix) + "."}
            if g.get("quote"):
                tip_parts.append(f'“{g["quote"]}”')
            if g.get("date"):
                tip_parts.append(f"({_fmt_dmy(g['date'])})")
            if g.get("checked"):
                tip_parts.append(f"Checked {_fmt_dmy(g['checked'])}.")
            if g.get("note"):
                tip_parts.append(g["note"])
            tip = " ".join(tip_parts)
            if g.get("src"):
                return f'<td><a href="{_esc(g["src"])}" title="{_esc(tip)}" aria-label="{_esc(lab)}">{m}</a></td>'
            return f'<td><span title="{_esc(tip or rub[c][0])}" aria-label="{_esc(lab)}">{m}</span></td>'

        def sc_bar(r: dict) -> str:
            def seg(k: str, cls: str, label: str) -> str:
                b = r["bars"][k]
                left = float(x_pct(b["lo"]))
                width = max(0.8, float(x_pct(b["hi"])) - left)
                return (
                    f'<span class="{cls}" style="left:{left:.2f}%;width:{width:.2f}%" '
                    f'title="{_esc(label)} · {_esc(b["energy_method"])} · {_fmt_mg(b["lo"] * 1000)}–{_fmt_mg(b["hi"] * 1000)} mg"></span>'
                )

            bn, bt, bf = r["bars"]["name_only"], r["bars"]["today"], r["bars"]["full"]
            aria = (
                f"Estimate from name only {_fmt_mg(bn['lo'] * 1000)} to {_fmt_mg(bn['hi'] * 1000)} mg; "
                f"from what it publishes ({bt['energy_method']}) {_fmt_mg(bt['lo'] * 1000)} to {_fmt_mg(bt['hi'] * 1000)} mg; "
                f"with location, PUE and chip {_fmt_mg(bf['lo'] * 1000)} to {_fmt_mg(bf['hi'] * 1000)} mg"
            )
            return (
                f'<div class="bar" role="img" aria-label="{_esc(aria)}">'
                f'{seg("name_only", "k0", "Name only")}'
                f'{seg("today", "k1", "What it publishes today")}'
                f'{seg("full", "k2", "With location, PUE and chip")}'
                f'<em>{_fmt_mg(bt["lo"] * 1000)}–{_fmt_mg(bt["hi"] * 1000)} mg</em></div>'
            )

        ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000) if a_log <= math.log10(t) <= b_log]
        axis_html = (
            '<div class="ax" aria-hidden="true">'
            + "".join(
                f'<b style="left:{(math.log10(t) - a_log) / (b_log - a_log) * 72:.2f}%">{t}</b>'
                for t in ticks
            )
            + "</div>"
        )

        def sc_table(role: str, cols: list[str]) -> str:
            head = (
                "<thead><tr><th scope=\"col\">Company</th>"
                + "".join(f'<th scope="col">{_esc(lbl[c])}</th>' for c in cols)
                + '<th scope="col">Published</th><th scope="col" class="est">Same request, estimated (mg CO₂e)</th></tr></thead>'
            )
            body_rows = []
            for idx, r in enumerate(rows):
                if r["role"] != role:
                    continue
                sub = "<small>own models: size unpublished</small>" if role == "maker" and not r["own_models_estimable"] else ""
                cells = "".join(sc_cell(c, r) for c in cols)
                body_rows.append(
                    f'<tr id="sc-r-{idx}"><th scope="row">{_esc(r["name"])}{sub}</th>'
                    f'{cells}<td class="cnt">{r["published"]} of {r["applicable"]}</td>'
                    f"<td>{sc_bar(r)}</td></tr>"
                )
            return (
                head
                + f"<tbody>{''.join(body_rows)}</tbody>"
                + f'<tfoot><tr><td colspan="{len(cols) + 2}"></td><td>{axis_html}</td></tr></tfoot>'
            )

        def share(r: dict) -> float:
            return r["points"] / r["max_points"]

        def tier_code(r: dict) -> str:
            return tier_for_share(share(r), estimable=r["own_models_estimable"])[0]

        tier_html = []
        for (t_code, t_lab, _), shade in zip(TIERS, (88, 70, 52, 36, 24, 14), strict=True):
            rs = sorted(
                [(idx, r) for idx, r in enumerate(rows) if tier_code(r) == t_code],
                key=lambda ir: (-share(ir[1]), ir[1]["name"]),
            )
            if rs:
                cell_parts = []
                for idx, r in rs:
                    tip_lines = "\n".join(
                        f"{lbl[c]}: {r['scored'][c]} of 3"
                        for c in crit
                        if r["grades"][c]["g"] != "na"
                    )
                    if not r.get("own_models_estimable", True) and share(r) >= 0.30:
                        tip_lines += "\nTier C cap applies. Neither model size nor per-request energy through the API is disclosed."
                    role_lbl = "maker" if r["role"] == "maker" else "host"
                    cap_tag = " (capped)" if (not r.get("own_models_estimable", True) and share(r) >= 0.30) else ""
                    cell_parts.append(
                        f'<a class="co" role="listitem" href="#sc-r-{idx}" title="{_esc(tip_lines)}">'
                        f'{_esc(r["name"])}<small>{role_lbl} · {round(share(r) * 100)}%{cap_tag}</small></a>'
                    )
                cells = "".join(cell_parts)
            else:
                cells = '<span class="none">No companies in this tier.</span>'
            dk = " dk" if shade >= 50 else ""
            tier_html.append(
                f'<div class="tr{dk}" style="--t:{shade}%"><div class="lab"><b>{t_code}</b><span>{_esc(t_lab)}</span></div>'
                f'<div class="cells">{cells}</div></div>'
            )

        makers = [r for r in rows if r["role"] == "maker"]
        num_words = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
        c_word = num_words[len(crit)] if len(crit) < len(num_words) else str(len(crit))
        energy_n = sum(r["grades"]["per_request_energy"].get("evidence_kind") == "product_statistic" for r in makers)
        full_n = sum(r["grades"]["per_request_energy"]["g"] >= 2 for r in makers)
        api_n = sum(1 for r in rows if r["grades"]["per_request_energy"]["g"] == 3)
        where_n = sum(1 for r in rows if isinstance(r["grades"]["location"]["g"], int) and r["grades"]["location"]["g"] >= 2)
        location_api = sum(r["grades"]["location"]["g"] == 3 for r in rows)
        trn_n = sum(1 for r in makers if isinstance(r["grades"]["training"]["g"], int) and r["grades"]["training"]["g"] >= 1)
        blocks["SC_LEDE"] = _esc(
            f"{c_word} disclosures, graded 0 to 3 from what each company has published itself, as of {_fmt_dmy(as_of)}. "
            f"{where_n} of {len(rows)} companies disclose a region or grid zone. "
            f"{location_api} {'reports' if location_api == 1 else 'report'} the location of each request in the API or logs. "
            f"{energy_n} of {len(makers)} model makers {'publishes' if energy_n == 1 else 'publish'} the electricity of a typical query, "
            f"and {full_n or 'none'} {'says' if full_n <= 1 else 'say'} how long that query is. {api_n or 'None'} of all {len(rows)} companies {'returns' if api_n == 1 else 'return'} measured energy through the API. "
            f"{trn_n or 'None'} of {len(makers)} {'publishes' if trn_n == 1 else 'publish'} the training emissions of their current main model."
        )
        blocks["SC_TIER"] = "".join(tier_html)
        blocks["SC_TIER_NOTE"] = _esc(
            f"The tier is the share of points each company got, as of {_fmt_dmy(as_of)}. "
            "Model size, energy per request and location count 4x because they change the CO2e the most. "
            "Hardware counts 2x. PUE, Scope 2 accounting, water and manufacturing, and training count 1x. "
            "Model size and training are averaged over a maker's most used models on OpenRouter. If size averages below 2 and there is no energy through the API, a maker can't get above Tier C. "
            "Hover a name for its grades, or click it for the detail."
        )
        pz_path = ROOT / "data" / "provider_zones.json"
        pz_count = len(json.loads(pz_path.read_text(encoding="utf-8")).get("providers", {})) if pz_path.exists() else 0
        blocks["PROV_COUNT"] = f"{pz_count} mapped"
        blocks["SC_MAKER"] = sc_table("maker", crit)
        blocks["SC_HOST"] = sc_table("host", [c for c in crit if c not in ("model_size", "training")])

        figs = [(r["name"], f) for r in makers for f in r.get("published_figures", [])]
        silent = [r["name"] for r in makers if not r.get("published_figures")]
        fig_items = []
        for name, f in figs:
            parts = []
            if f.get("wh") is not None:
                parts.append(f"{f['wh']} Wh")
            if f.get("g_co2e") is not None:
                parts.append(f"{f['g_co2e']} g CO₂e")
            if f.get("ml_water") is not None:
                parts.append(f"{f['ml_water']} mL water")
            basis = f.get("basis") or f.get("what") or ""
            fig_items.append(
                f'<li><b>{_esc(name)}</b>: {_esc(", ".join(parts))}, {_esc(basis)} '
                f'(<a href="{_esc(f["src"])}">{_esc(_fmt_dmy(f.get("date", "")))}</a>)</li>'
            )
        silent_html = (
            f'<p class="small mute" style="margin-top:6px">These publish no figure per request: {_esc(", ".join(silent))}.</p>'
            if silent
            else ""
        )
        blocks["SC_FIGS"] = f"<b>What the makers say one request uses</b><ul>{''.join(fig_items)}</ul>{silent_html}"
        blocks["SC_FOOT"] = (
            f"Bars: one reference request ({_esc(ref['model'].split('/')[1])}, {ref['tokens_prompt']} tokens in, "
            f"{ref['tokens_completion']} out) on each company, estimated three ways. Grey is if we only know the name "
            "(worldwide grid mix, default PUE, average chips). Black uses what the company publishes. Red is what would be left if it "
            "published location, PUE and chip. The red part comes from our energy model, so only a measured figure per request would "
            "shrink it. Hover a square for the quote behind the grade, or click it for the source. We check every source monthly. Data: "
            '<a href="https://github.com/fiacrerougieux/gramly/blob/main/data/scorecard.csv">CSV</a> · '
            '<a href="https://github.com/fiacrerougieux/gramly/blob/main/data/disclosure.json">grades and quotes</a> · '
            'Missed something? <a href="https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml">Send a correction</a>.'
        )

    # 2. SWE-bench Verified Pareto table rows (from data/pareto_results.json)
    pr_path = ROOT / "data" / "pareto_results.json"
    if pr_path.exists():
        pr = json.loads(pr_path.read_text(encoding="utf-8"))["models"]
        p_rows = []
        for k, disp, has_c, is_trap in PARETO_OPEN_META:
            if k in pr:
                d = pr[k]
                p_rows.append((k, disp, has_c, is_trap, d))
        p_rows.sort(key=lambda r: -r[4]["res"])
        # Non-dominated frontier on (pjm low, res high)
        pf_keys = set()
        for k, _, _, _, a in p_rows:
            dom = any(
                bk != k and b["pjm"] <= a["pjm"] and b["res"] >= a["res"] and (b["pjm"] < a["pjm"] or b["res"] > a["res"])
                for bk, _, _, _, b in p_rows
            )
            if not dom:
                pf_keys.add(k)
        max_pjm = max((d["pjm"] for _, _, _, _, d in p_rows), default=1.0)
        tr_list = []
        for k, disp, has_c, is_trap, d in p_rows:
            is_pf = k in pf_keys
            sel = ' class="sel"' if k == "minimax-m2.5" else ""
            res_w = d["res"] / 86.0 * 54.0
            pjm_w = max(4.0, min(60.0, d["pjm"] / max_pjm * 60.0))
            bar_cls = "" if is_pf else "c"
            status = (
                '<span class="ptag" style="margin:0">Frontier</span>'
                if is_pf
                else ('<span class="ptag warn" style="margin:0">Cost trap</span>' if is_trap else "")
            )
            tc_str = f"{d['turns']:.0f}t · {d['cache']:.0f}%" if has_c else f"{d['turns']:.0f}t · n/a"
            proxy_mark = "†" if d.get("cProxy") else ""
            tr_list.append(
                f'<tr data-pk="{_esc(k)}"{sel}>'
                f"<td><b>{_esc(disp)}</b></td>"
                f'<td><span class="mbar"><i style="width:{res_w:.1f}px"></i>{d["res"]:.1f}%</span></td>'
                f'<td><span class="mbar"><i class="{bar_cls}" style="width:{pjm_w:.1f}px"></i>{d["pjm"]:.1f} g</span></td>'
                f"<td>{d['fi']:.2f} g</td>"
                f"<td>${d['costS']:.3f}{proxy_mark}</td>"
                f'<td class="mute">{tc_str}</td>'
                f"<td>{status}</td></tr>"
            )
        blocks["PARETO_TBODY"] = "".join(tr_list)

    # 3. Endpoint attribution ranking rows (mirrors #rank in docs/calculator.html)
    rk = []
    for idx, (disp, pname, tag) in enumerate(WEB_PROVIDERS):
        tag_arg = tag if "/" in tag else None
        raw_zones, conf_full = tc.provider_zones(pname, tag_arg)
        conf_base = conf_full.split()[0]
        pue_band, _ = tc.provider_pue_band(pname, zones=raw_zones)
        resolved = list(dict.fromkeys(CLOUD_MAP.get(z, z) for z in raw_zones))
        btm = tc.provider_btm_spec(pname) if pname in ("xAI", "OpenAI") else None
        with tc.grid.offline_mode(pinned=True):
            bs = [tc.blend_zone_intensity(tc.grid_intensity(z), btm) for z in resolved]
        lo_i = min(b[0] for b in bs)
        hi_i = max(b[2] for b in bs)
        md_i, _ = tc.weighted_zone_mean(resolved, [b[1] for b in bs], tc.zone_weights(resolved, pname))
        if tc.PROVIDER_ZONES[pname].get("annual_span"):
            values = [a["intensity"] for a in tc.ANNUAL_INTENSITY.values()]
            lo_i, hi_i = min(lo_i, min(values)), max(hi_i, max(values))
        eff = round(hi_i * pue_band[2])
        rk.append((eff, md_i * pue_band[1], idx, tag, conf_base, pue_band, bool(btm), lo_i, md_i, hi_i))
    rk.sort(key=lambda x: (x[0], x[1]))

    def rk_x(v: float) -> str:
        return f"{min(100.0, v / 720.0 * 100.0):.1f}"

    rk_html = []
    for eff, _, idx, tag, conf_base, pue_band, has_btm, lo_i, md_i, hi_i in rk:
        badge = '<span class="badge">on-site gas</span>' if has_btm else ""
        pue_txt = f"{pue_band[1]:.2f}" if pue_band[0] == pue_band[2] else f"{pue_band[0]:.2f}–{pue_band[2]:.2f}"
        w = max(0.6, float(rk_x(hi_i)) - float(rk_x(lo_i)))
        rk_html.append(
            f'<div class="row pick" data-p="{idx}">'
            f'<span class="n">{_esc(tag)}{badge}<small>{_esc(conf_base)} · PUE {pue_txt}</small></span>'
            f'<span class="track"><span class="ln" style="left:{rk_x(lo_i)}%;width:{w:.1f}%"></span>'
            f'<span class="m" style="left:{rk_x(md_i)}%"></span>'
            f'<span class="hi" style="left:{rk_x(hi_i)}%"></span></span>'
            f'<span class="val">{eff}</span></div>'
        )
    blocks["RANK_ROWS"] = "".join(rk_html)

    if BOUNDARY_GAPS_PATH.exists():
        bg = json.loads(BOUNDARY_GAPS_PATH.read_text(encoding="utf-8"))
        gap_rows = []
        for g in bg.get("gaps", []):
            code = str(g.get("bias_code", "either"))
            status = str(g.get("status", ""))
            cat = "Outside our boundary" if g.get("category") == "boundary" else "Depends on what you run"
            gap_rows.append(
                f'<tr>'
                f'<th scope="row">{_esc(g["item"])}'
                f'<small class="gap-meta">{_esc(cat)} · {_esc(status)}</small></th>'
                f'<td>{_esc(g["magnitude"])}</td>'
                f'<td><span class="bias-pill bias-{_esc(code)}">{_esc(g["bias_label"])}</span></td>'
                f'<td>{_esc(g["rationale"])} <b>What to do:</b> {_esc(g["action"])}</td>'
                f'</tr>'
            )
        blocks["BOUNDARY_GAPS"] = (
            '<thead><tr>'
            '<th scope="col">What we leave out</th>'
            '<th scope="col">How big it can be</th>'
            '<th scope="col">What it does to our number</th>'
            '<th scope="col">Why, and what you can do</th>'
            '</tr></thead><tbody>'
            + "".join(gap_rows)
            + '</tbody>'
        )
    return blocks


def sync_static_html(check_only: bool = False) -> bool:
    if not INDEX_HTML_PATH.exists():
        return True
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    updated = html
    blocks = build_static_html_blocks()
    for name, body in blocks.items():
        b_mark = f"<!-- >>> BEGIN GENERATED {name} >>> -->"
        e_mark = f"<!-- <<< END GENERATED {name} <<< -->"
        if b_mark not in updated or e_mark not in updated:
            raise RuntimeError(f"Missing static HTML sync markers for {name} in {INDEX_HTML_PATH}")
        start = updated.index(b_mark)
        end = updated.index(e_mark) + len(e_mark)
        updated = updated[:start] + b_mark + body + e_mark + updated[end:]
    if updated == html:
        return True
    if check_only:
        return False
    INDEX_HTML_PATH.write_text(updated, encoding="utf-8")
    return True


def _validate_power_tree(node: dict, path: str = "") -> float:
    here = f"{path}/{node['id']}" if path else str(node["id"])
    share = float(node["share_of_facility_active"])
    children = node.get("children")
    if children:
        total = sum(_validate_power_tree(c, here) for c in children)
        if abs(total - share) > 1e-6:
            raise RuntimeError(
                f"Conservation error at {here} in {DC_POWER_JSON_PATH}: "
                f"children sum to {total:.6f} != parent {share:.6f}"
            )
    return share


def sync_dc_power_js(check_only: bool = False) -> bool:
    if not DC_POWER_JSON_PATH.exists():
        return True
    payload = json.loads(DC_POWER_JSON_PATH.read_text(encoding="utf-8"))
    for arch in payload.get("archetypes", []):
        root_share = _validate_power_tree(arch["tree"], arch["id"])
        if abs(root_share - 1.0) > 1e-6:
            raise RuntimeError(f"Root share for {arch['id']} is {root_share:.6f}, expected 1.0")
    generated = (
        "// GENERATED by scripts/sync_web_constants.py from data/dc_power_hierarchy.json.\n"
        "// Do not edit by hand.\n"
        "(function(root){\n"
        f"root.DC_POWER_DATA={_js(payload)};\n"
        "})(typeof window!==\"undefined\"?window:globalThis);\n"
    )
    current = DC_POWER_JS_PATH.read_text(encoding="utf-8") if DC_POWER_JS_PATH.exists() else None
    if current == generated:
        return True
    if check_only:
        return False
    DC_POWER_JS_PATH.write_text(generated, encoding="utf-8")
    return True


def sync_estimator_urls(check_only: bool = False) -> bool:
    """Keep each page's inline code paired with the estimator it expects."""
    asset = versioned("estimator.js")
    ok = True
    for path, prefix in ((INDEX_HTML_PATH, ""), (ROOT / "docs/lab/label.html", "../")):
        page = path.read_text(encoding="utf-8")
        updated, count = re.subn(
            r'<script src="' + re.escape(prefix) + r'estimator\.js(?:\?v=[a-f0-9]+)?">',
            f'<script src="{prefix}{asset}">', page,
        )
        if count != 1:
            raise RuntimeError(f"Expected one estimator script in {path}")
        if updated != page:
            if check_only:
                ok = False
            else:
                path.write_text(updated, encoding="utf-8")
    return ok


def sync_html(check_only: bool = False) -> bool:
    js_ok = True
    html = HTML_PATH.read_text(encoding="utf-8")
    if BEGIN_MARKER not in html or END_MARKER not in html:
        raise RuntimeError(f"Missing sync markers in {HTML_PATH}")
    start = html.index(BEGIN_MARKER)
    end = html.index(END_MARKER) + len(END_MARKER)
    current = html[start:end]
    generated = build_generated_block()
    if current != generated:
        if check_only:
            js_ok = False
        else:
            updated = html[:start] + generated + html[end:]
            HTML_PATH.write_text(updated, encoding="utf-8")
    static_ok = sync_static_html(check_only=check_only)
    dc_ok = sync_dc_power_js(check_only=check_only)
    urls_ok = sync_estimator_urls(check_only=check_only)
    dashboard_ok = sync_dashboard_profiles(check_only=check_only)
    return js_ok and static_ok and dc_ok and urls_ok and dashboard_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync browser estimator data, calculator tables and dashboard profiles.")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any generated value or script URL is stale.")
    args = ap.parse_args()
    ok = sync_html(check_only=args.check)
    if args.check:
        if ok:
            print("OK: estimator data, calculator tables, script URLs and dashboard profiles are current.")
            return 0
        print("FAIL: estimator data, tables, script URLs or dashboard profiles are stale. Run: python3 scripts/sync_web_constants.py", file=sys.stderr)
        return 1
    print("Updated estimator data, calculator tables, script URLs and dashboard profiles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
