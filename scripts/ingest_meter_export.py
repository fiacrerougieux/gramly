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

Freeze the prediction before reading the meter, so the result is a test and not a fit:
    python3 scripts/ingest_meter_export.py --predict --model qwen/qwen3-235b-a22b --hardware h200 \
        --precision fp8 --serving-regime interactive --n-requests 20 --prompt-tokens 20000 --output-tokens 10000 > prediction.json

Usage:
    python3 scripts/ingest_meter_export.py --validate
    python3 scripts/ingest_meter_export.py --from-reconcile path/to/reconcile.json \
        --id op-h200-qwen3-235b-interactive --operator "Example Lab" \
        --model qwen/qwen3-235b-a22b --hardware h200 --n-gpus 8 --meter-type external_ac --precision fp8 \
        --serving-regime interactive --license CC-BY-4.0 --provenance-url https://...
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
    "n_requests",
    "provenance_url",
    "license",
)

SHAPE_TOLERANCE = 0.2  # how far a run's average request may be from the one predicted
METER_TYPES = ("external_ac", "server_sensor", "gpu_sensor")


def _finite_pos(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return num


def predict(spec: dict[str, Any]) -> dict[str, Any]:
    """Server electricity per output token for a planned run, stamped so it can be checked against a later reading."""
    if spec["model"] not in tc.MODELS:
        raise ValueError(f"Model {spec['model']!r} is not in token_carbon.MODELS")
    if spec["hardware"] not in tc.PROVIDER_HARDWARE["hardware"]:
        raise ValueError(f"Unknown hardware: {spec['hardware']}")
    if spec["precision"] not in tc.QUANT_TO_BITS:
        raise ValueError(f"Unknown precision: {spec['precision']}")
    _finite_pos(spec["output_tokens"], "output_tokens")
    _finite_pos(spec["n_requests"], "n_requests")
    if not 0 <= spec["cached_tokens"] <= spec["prompt_tokens"]:
        raise ValueError("cached_tokens must be between 0 and prompt_tokens")
    scored = score_record({**spec, "observed_it_j_per_out_tok": None})
    mid = scored["pred_default_single_node"]["mid_j"]
    return {
        **spec,
        "made_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "estimator_version": tc.__version__,
        "estimator_sha256": hashlib.sha256(Path(tc.__file__).read_bytes()).hexdigest(),
        "unit": "J per output token, whole-server electricity before PUE",
        "default": scored["pred_default_single_node"],
        "declared_regime": scored["pred_declared_regime"],
        "by_load": {key: {"lo_j": round(mid * lo, 4), "hi_j": round(mid * hi, 4)} for key, _, lo, hi, _ in tc.LOAD_SCENARIOS},
    }


def _check_prediction(pred: Any, rec: dict[str, Any]) -> dict[str, Any]:
    """A frozen prediction must describe the same run and come before its date."""
    if not isinstance(pred, dict) or not pred.get("estimator_sha256"):
        raise ValueError("prediction must be the output of --predict")
    for key in ("model", "hardware", "precision", "serving_regime"):
        if str(pred.get(key)).strip().lower() != str(rec[key]).strip().lower():
            raise ValueError(f"prediction and record disagree on {key}")
    _finite_pos((pred.get("default") or {}).get("mid_j"), "prediction default mid_j")
    # Energy per output token depends on the shape of a request, so a forecast for another shape is not a test.
    shapes = []
    for name, row in (("prediction", pred), ("record", rec)):
        requests = _finite_pos(row.get("n_requests"), f"{name} n_requests")
        shapes.append([float(row.get(key) or 0) / requests for key in ("prompt_tokens", "cached_tokens", "output_tokens")])
    for key, ahead, seen in zip(("prompt_tokens", "cached_tokens", "output_tokens"), *shapes, strict=True):
        # Cached tokens are compared against the prompt, where a small count matters little.
        if abs(ahead - seen) > SHAPE_TOLERANCE * (max(shapes[0][0], shapes[1][0]) if key == "cached_tokens" else max(ahead, seen)):
            raise ValueError(f"prediction and record disagree on {key} per request ({ahead:.0f} and {seen:.0f})")
    try:
        made, ran = dt.datetime.fromisoformat(str(pred["made_at"])).date(), dt.date.fromisoformat(str(rec.get("date")))
    except (KeyError, ValueError) as exc:
        raise ValueError("a record with a prediction needs made_at and an ISO date") from exc
    if made > ran:
        raise ValueError("the prediction was made after the run, so it is not a test")
    return pred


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
    n_requests = _finite_pos(rec["n_requests"], "n_requests")
    if not n_requests.is_integer():
        raise ValueError("n_requests must be a whole number")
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
    elif str(rec.get("metered_scope") or "").strip().lower() == "facility":
        raise ValueError("a facility reading needs pue, or its cooling would count as server electricity")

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
        "n_requests": int(n_requests),
        "window_s": float(rec["window_s"]) if rec.get("window_s") is not None else None,
        "provenance_url": str(rec["provenance_url"]),
        "license": str(rec["license"]),
        "date": str(rec.get("date") or ""),
        "notes": str(rec.get("notes") or ""),
        "prediction": _check_prediction(rec["prediction"], rec) if rec.get("prediction") else None,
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
    # Score an average request. The window's total would look like one request with an enormous context.
    n = norm["n_requests"]
    out_tok, prompt_tok, cached_tok = (max(1, round(norm["output_tokens"] / n)), round(norm["prompt_tokens"] / n),
                                       round(norm["cached_tokens"] / n))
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
        "ratio_frozen_vs_observed": round(norm["prediction"]["default"]["mid_j"] / obs, 3) if obs and norm.get("prediction") else None,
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
    ap.add_argument("--predict", action="store_true", help="Print a stamped prediction for a planned run")
    ap.add_argument("--prediction", type=Path, help="Attach a saved --predict result to the converted record")
    ap.add_argument("--prompt-tokens", type=int, default=0)
    ap.add_argument("--cached-tokens", type=int, default=0)
    ap.add_argument("--output-tokens", type=int, default=0)
    ap.add_argument("--n-requests", type=int, default=0, help="Requests that share the token totals")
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

    if args.predict:
        try:
            out = predict({"model": tc.resolve_model_id(args.model or ""), "hardware": (args.hardware or "").lower(),
                           "precision": args.precision.lower(), "serving_regime": args.serving_regime,
                           "prompt_tokens": args.prompt_tokens, "cached_tokens": args.cached_tokens,
                           "output_tokens": args.output_tokens, "n_requests": args.n_requests})
        except (KeyError, ValueError) as exc:
            ap.error(str(exc))
        print(json.dumps(out, indent=2))
        return 0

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
        if args.prediction:
            rec["prediction"] = json.loads(args.prediction.read_text(encoding="utf-8"))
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
