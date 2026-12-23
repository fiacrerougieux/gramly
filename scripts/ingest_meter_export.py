#!/usr/bin/env python3
"""Validate, score, and ingest operator-contributed paired meter exports.

Reuses Gramly's settlement meter-scope rules (`router._meter_reading`) so every
contributed record declares:
  - metered_scope: 'facility' | 'it' | 'gpu'
  - metered_attribution: 'request' | 'allocated' | 'shared_window'
  - metered_share: (0, 1] when metered_attribution == 'shared_window'
  - meter_type: 'external_ac' (PDU, wattmeter) | 'server_sensor' (BMC, power supply) | 'gpu_sensor'
  - n_gpus: GPUs in the metered server or servers

Records with scope 'facility' or 'it', valid attribution and an external AC meter enter the standing
whole-server Observed vs Predicted table in `scripts/calibration_leaderboard.py`.
Server-sensor and GPU records are kept as separate evidence and never replace
whole-server AC wall power.

Usage:
    python3 scripts/ingest_meter_export.py --validate
    python3 scripts/ingest_meter_export.py --from-reconcile path/to/reconcile.json \
        --id op-h200-qwen3-235b-interactive --operator "Example Lab" \
        --model qwen/qwen3-235b-a22b --hardware h200 --n-gpus 8 --meter-type external_ac --precision fp8 \
        --serving-regime interactive --license CC-BY-4.0 --provenance-url https://...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import router  # noqa: E402
import token_carbon as tc  # noqa: E402

REGISTRY_PATH = ROOT / "data" / "metered_exports.json"

REQUIRED_FIELDS = (
    "id",
    "operator",
    "model",
    "hardware",
    "precision",
    "serving_regime",
    "metered_scope",
    "metered_attribution",
    "metered_energy_wh",
    "meter_type",
    "n_gpus",
    "output_tokens",
    "provenance_url",
    "license",
)

METER_TYPES = ("external_ac", "server_sensor", "gpu_sensor")


def _finite_pos(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return num


def validate_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate one paired meter export and run settlement meter-scope checks.

    Returns a normalised dict with `meter_check` (from `router._meter_reading`),
    `wall_eligible` (True iff an external AC meter covers scope 'it' or 'facility' and meter_check['used']),
    and `observed_it_j_per_out_tok` (or `observed_gpu_j_per_out_tok` for GPU scope).
    """
    if not isinstance(rec, dict):
        raise ValueError("Record must be a JSON object")
    missing = [k for k in REQUIRED_FIELDS if rec.get(k) in (None, "")]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    if rec.get("synthetic") is True:
        raise ValueError("Synthetic records cannot enter the metered ground-truth registry")

    regime = str(rec["serving_regime"]).strip()
    if regime not in tc.SERVING_REGIME_BATCH:
        raise ValueError(f"Unknown serving_regime: {regime}")

    meter_type = str(rec["meter_type"]).strip().lower()
    if meter_type not in METER_TYPES:
        raise ValueError(f"meter_type must be one of: {', '.join(METER_TYPES)}")
    n_gpus = _finite_pos(rec["n_gpus"], "n_gpus")
    if not n_gpus.is_integer():
        raise ValueError("n_gpus must be a whole number")
    if str(rec["precision"]).strip().lower() not in tc.QUANT_TO_BITS:
        raise ValueError(f"Unknown precision: {rec['precision']}")

    out_tok = _finite_pos(rec["output_tokens"], "output_tokens")
    prompt_tok = float(rec.get("prompt_tokens") or 0)
    cached_tok = float(rec.get("cached_tokens") or 0)
    if not (math.isfinite(prompt_tok) and prompt_tok >= 0):
        raise ValueError("prompt_tokens must be non-negative")
    if not (math.isfinite(cached_tok) and 0 <= cached_tok <= max(prompt_tok, 0.0)):
        raise ValueError("cached_tokens must be between 0 and prompt_tokens")

    pue = rec.get("pue")
    pue_val: float | None = None
    if pue is not None:
        pue_val = _finite_pos(pue, "pue")
        if pue_val < 1.0:
            raise ValueError("pue must be >= 1.0")

    # Apply the exact same settlement meter-scope rules as router.py
    meter_check = router._meter_reading(rec, pue_val if pue_val is not None else 1.0)
    if meter_check is None:
        raise ValueError("metered_energy_wh missing")
    scope = meter_check["scope"]
    if meter_check["reason"] in ("not_a_number", "no_scope", "no_attribution", "shared_window_unallocated"):
        raise ValueError(f"Meter check failed: {meter_check['reason']}")

    if (scope == "gpu") != (meter_type == "gpu_sensor"):
        raise ValueError("gpu_sensor goes with metered_scope 'gpu', and the other meter types with 'it' or 'facility'")

    # Compute attributed Wh at the record's native measurement boundary
    attributed_wh = float(meter_check["reading_wh"])
    if meter_check["attribution"] == "shared_window":
        attributed_wh *= float(meter_check["share"])

    # Convert to server IT / AC wall boundary (before PUE) when comparing to IT/wall models
    wall_eligible = bool(meter_check["used"] and scope in ("it", "facility") and meter_type == "external_ac")
    observed_it_j: float | None = None
    observed_facility_j: float | None = None
    observed_gpu_j: float | None = None
    if scope == "it":
        observed_it_j = attributed_wh * 3600.0 / out_tok
        if pue_val is not None:
            observed_facility_j = observed_it_j * pue_val
    elif scope == "facility":
        observed_facility_j = attributed_wh * 3600.0 / out_tok
        observed_it_j = (observed_facility_j / pue_val) if pue_val is not None else observed_facility_j
    elif scope == "gpu":
        observed_gpu_j = attributed_wh * 3600.0 / out_tok

    return {
        "id": str(rec["id"]),
        "operator": str(rec["operator"]),
        "model": str(rec["model"]),
        "hardware": str(rec["hardware"]).lower(),
        "precision": str(rec["precision"]).lower(),
        "serving_regime": regime,
        "observed_batch": float(rec["observed_batch"]) if rec.get("observed_batch") is not None else None,
        "meter_type": meter_type,
        "n_gpus": int(n_gpus),
        "metered_scope": scope,
        "metered_attribution": meter_check["attribution"],
        "metered_share": meter_check["share"],
        "metered_energy_wh": float(meter_check["reading_wh"]),
        "attributed_wh": round(attributed_wh, 6),
        "pue": pue_val,
        "prompt_tokens": int(round(prompt_tok)),
        "cached_tokens": int(round(cached_tok)),
        "output_tokens": int(round(out_tok)),
        "n_requests": int(rec["n_requests"]) if rec.get("n_requests") is not None else None,
        "window_s": float(rec["window_s"]) if rec.get("window_s") is not None else None,
        "provenance_url": str(rec["provenance_url"]),
        "license": str(rec["license"]),
        "date": str(rec.get("date") or ""),
        "notes": str(rec.get("notes") or ""),
        "meter_check": meter_check,
        "wall_eligible": wall_eligible,
        "observed_it_j_per_out_tok": round(observed_it_j, 4) if observed_it_j is not None else None,
        "observed_facility_j_per_out_tok": round(observed_facility_j, 4) if observed_facility_j is not None else None,
        "observed_gpu_j_per_out_tok": round(observed_gpu_j, 4) if observed_gpu_j is not None else None,
    }


def score_record(norm: dict[str, Any]) -> dict[str, Any]:
    """Compare a validated paired meter export against Gramly's default and regime predictions."""
    model = norm["model"]
    arch = tc.MODELS.get(model)
    if arch is not None:
        total_b, active_b = float(arch[0]), float(arch[1])
    else:
        total_b = float(norm.get("total_params_b") or 0)
        active_b = float(norm.get("active_params_b") or total_b)
        if total_b <= 0 or active_b <= 0:
            raise ValueError(f"Model {model!r} is not in token_carbon.MODELS; provide total_params_b and active_params_b")

    hw = norm["hardware"] if norm["hardware"] in tc.PROVIDER_HARDWARE["hardware"] else None
    out_tok = norm["output_tokens"]
    prompt_tok = norm["prompt_tokens"]
    cached_tok = norm["cached_tokens"]
    uncached_in = max(0, prompt_tok - cached_tok)
    ls, _ = tc.model_context_profile(model, total_b, active_b)
    bits = tc.QUANT_TO_BITS[norm["precision"]]
    seconds = tc._pred_duration_s(active_b, out_tok, uncached_in, cached_tok, bits, ls)

    def _run(regime: str) -> dict[str, float]:
        est = tc.estimate_it_energy(
            model,
            None,
            total_b,
            active_b,
            out_tok,
            uncached_in,
            cached_tok,
            seconds,
            bits,
            "user",
            False,
            hardware=hw,
            apply_idle=False,
            serving_regime=regime,
        )
        return {
            "lo_j": round(est["it_wh_low"] * 3600.0 / out_tok, 4),
            "mid_j": round(est["it_wh_mid"] * 3600.0 / out_tok, 4),
            "hi_j": round(est["it_wh_high"] * 3600.0 / out_tok, 4),
        }

    pred_default = _run("single_node")
    pred_regime = _run(norm["serving_regime"])
    obs = norm["observed_it_j_per_out_tok"]
    ratio_default = round(pred_default["mid_j"] / obs, 3) if (obs and obs > 0) else None
    in_band_default = bool(pred_default["lo_j"] <= obs <= pred_default["hi_j"]) if (obs and obs > 0) else None
    return {
        **norm,
        "pred_default_single_node": pred_default,
        "pred_declared_regime": pred_regime,
        "ratio_default_vs_observed": ratio_default,
        "in_band_default": in_band_default,
    }


def record_from_reconcile(
    reconcile_summary: dict[str, Any],
    *,
    record_id: str,
    operator: str,
    model: str,
    hardware: str,
    precision: str,
    serving_regime: str,
    provenance_url: str,
    license_id: str,
    meter_type: str,
    n_gpus: int | None,
    pue: float | None = None,
    date: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Convert a `studies/server_meter/reconcile.py` JSON output into a registry record."""
    if reconcile_summary.get("synthetic") is True:
        raise ValueError("Refusing to ingest a synthetic reconcile.py summary")
    return {
        "id": record_id,
        "operator": operator,
        "model": model,
        "hardware": hardware,
        "precision": precision,
        "serving_regime": serving_regime,
        "meter_type": meter_type,
        "n_gpus": n_gpus,
        "metered_scope": "it",
        "metered_attribution": "allocated",
        "metered_energy_wh": float(reconcile_summary["ac_Wh"]),
        "pue": pue,
        "prompt_tokens": int(reconcile_summary["successful_prompt_tokens"]),
        "cached_tokens": int(reconcile_summary["successful_cached_tokens"]),
        "output_tokens": int(reconcile_summary["successful_output_tokens"]),
        "n_requests": int(reconcile_summary["successful_tasks"]),
        "window_s": float(reconcile_summary["window_s"]),
        "provenance_url": provenance_url,
        "license": license_id,
        "date": date,
        "notes": notes,
        "synthetic": False,
    }


def load_registry(path: Path = REGISTRY_PATH) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, validate, and split registry records into (AC wall records, sensor and GPU evidence)."""
    if not path.exists():
        return [], []
    raw = json.loads(path.read_text(encoding="utf-8"))
    wall_recs: list[dict[str, Any]] = []
    gpu_recs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in raw.get("records", []):
        norm = validate_record(rec)
        if norm["id"] in seen_ids:
            raise ValueError(f"Duplicate metered export id: {norm['id']}")
        seen_ids.add(norm["id"])
        if norm["wall_eligible"]:
            wall_recs.append(score_record(norm))
        else:
            gpu_recs.append(norm)
    return wall_recs, gpu_recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate or convert operator paired meter exports.")
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH, help="Path to metered_exports.json")
    ap.add_argument("--validate", action="store_true", help="Validate all records in the registry")
    ap.add_argument("--from-reconcile", type=Path, help="Convert a studies/server_meter/reconcile.py JSON output")
    ap.add_argument("--id", dest="record_id")
    ap.add_argument("--operator")
    ap.add_argument("--model")
    ap.add_argument("--hardware")
    ap.add_argument("--meter-type", choices=METER_TYPES, help="What took the reading")
    ap.add_argument("--n-gpus", type=int, help="GPUs in the metered server or servers")
    ap.add_argument("--precision", default="fp8")
    ap.add_argument("--serving-regime", default="interactive")
    ap.add_argument("--provenance-url")
    ap.add_argument("--license", dest="license_id", default="CC-BY-4.0")
    ap.add_argument("--pue", type=float, default=None)
    ap.add_argument("--date", default="")
    ap.add_argument("--notes", default="")
    args = ap.parse_args(argv)

    if args.from_reconcile:
        summary = json.loads(args.from_reconcile.read_text(encoding="utf-8"))
        rec = record_from_reconcile(
            summary,
            record_id=args.record_id or "",
            operator=args.operator or "",
            model=args.model or "",
            hardware=args.hardware or "",
            precision=args.precision,
            serving_regime=args.serving_regime,
            provenance_url=args.provenance_url or "",
            license_id=args.license_id,
            meter_type=args.meter_type or "",
            n_gpus=args.n_gpus,
            pue=args.pue,
            date=args.date,
            notes=args.notes,
        )
        validate_record(rec)
        print(json.dumps(rec, indent=2))
        return 0

    wall_recs, gpu_recs = load_registry(args.registry)
    print(
        f"Metered exports registry OK: {len(wall_recs)} wall/IT records, "
        f"{len(gpu_recs)} sensor or GPU evidence records."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
