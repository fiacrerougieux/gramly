#!/usr/bin/env python3
"""Threaded local HTTP emissions & pricing sidecar backed by grams-per-token.

Wraps report.estimate_call(), report.call_cost(), and token_carbon.footprint()
so closed-model size bands are combined in quadrature (matching the published
usage report) and open-weight models use exact token_carbon.footprint() parity.
"""
from __future__ import annotations

import hmac
import json
import os
import socketserver
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure parent repo root (grams-per-token) is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import report  # noqa: E402
import token_carbon as tc  # noqa: E402
import usage_import as ui  # noqa: E402

CUSTOM_SIZES_PATH = Path(
    os.environ.get("CUSTOM_SIZES_PATH", str(Path(__file__).resolve().parents[1] / "data" / "custom_sizes.json"))
)


def _load_custom_sizes() -> dict[str, dict[str, float]]:
    if not CUSTOM_SIZES_PATH.exists():
        return {}
    try:
        data = json.loads(CUSTOM_SIZES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_custom_sizes(sizes: dict[str, dict[str, float]]) -> None:
    CUSTOM_SIZES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_SIZES_PATH.write_text(json.dumps(sizes, indent=2, sort_keys=True), encoding="utf-8")


def _has_live_grid_keys() -> bool:
    return any(
        os.environ.get(k)
        for k in ("EIA_API_KEY", "ENTSOE_API_KEY", "OPENELECTRICITY_API_KEY", "ELECTRICITYMAPS_API_KEY")
    )


def _normalize_model(raw_model: str, provider: str | None) -> str:
    m = (raw_model or "").strip()
    if not m:
        return "unknown"
    if "/" in m:
        return report.listed_model(ui.model_slug(m, m.split("/", 1)[0]))
    low = m.lower()
    maker = ""
    if "claude" in low:
        maker = "anthropic"
    elif low.startswith(("gpt-", "o1", "o3", "o4", "codex")):
        maker = "openai"
    elif "gemini" in low:
        maker = "google"
    elif "deepseek" in low:
        maker = "deepseek"
    elif "qwen" in low:
        maker = "qwen"
    elif "llama" in low:
        maker = "meta-llama"
    elif "mistral" in low:
        maker = "mistralai"
    elif provider:
        maker = provider.lower().split()[0]
    return ui.model_slug(m, maker) if maker else low


def _estimate_one(item: dict[str, Any], custom_sizes: dict[str, dict[str, float]], offline: bool) -> dict[str, Any]:
    raw_model = str(item.get("model") or "unknown")
    provider = item.get("provider") or item.get("provider_name")
    provider = str(provider).strip().lower() if provider else None
    if provider in ui.LOCAL_CODEX_PROVIDERS:
        return {"ok": True, "size_kind": "none", "notes": ["Local inference excluded from cloud estimates."]}
    provider = tc.provider_key(provider)
    reason = tc.unsupported_workload(raw_model, provider, item.get("workload"))
    if reason:
        return {"ok": False, "size_kind": "unavailable", "error": f"Unsupported workload: {reason}"}
    agent = str(item.get("agent") or "pi")
    if agent in {"gemini-cli", "antigravity"} and "/" not in raw_model:
        slug, _ = ui._google_tool_slug(raw_model)
    else:
        slug = _normalize_model(raw_model, provider)

    tokens_prompt = int(item.get("input_tokens") or item.get("native_tokens_prompt") or 0)
    tokens_cached = int(item.get("cache_read_tokens") or item.get("native_tokens_cached") or 0)
    tokens_cache_write = int(item.get("cache_write_tokens") or 0)
    tokens_out = int(item.get("output_tokens") or item.get("native_tokens_completion") or 0)
    tokens_reasoning = int(item.get("reasoning_tokens") or item.get("native_tokens_reasoning") or 0)
    gen_ms = item.get("generation_time_ms") or item.get("generation_time")
    created_at = item.get("created_at")

    # Importers report total prompt tokens, including cache activity.
    tokens_prompt = max(0, tokens_prompt)
    tokens_cached = min(tokens_prompt, max(0, tokens_cached))
    tokens_cache_write = min(tokens_prompt - tokens_cached, max(0, tokens_cache_write))
    tokens_out = max(0, tokens_out)
    tokens_reasoning = min(tokens_out, max(0, tokens_reasoning))

    call = ui.Call(
        call_id=str(item.get("id") or "span"),
        agent=agent,
        model_raw=raw_model,
        model=slug,
        provider=str(provider) if provider else None,
        created_at=str(created_at) if created_at else None,
        tokens_prompt=tokens_prompt,
        tokens_cached=tokens_cached,
        tokens_cache_write=tokens_cache_write,
        tokens_out=tokens_out,
        tokens_reasoning=tokens_reasoning,
        generation_time_ms=float(gen_ms) if gen_ms is not None else None,
    )

    raw_cost = report.call_cost(call)
    cost_usd = raw_cost[0] if isinstance(raw_cost, tuple) else raw_cost

    # If zero tokens, return zero footprint cleanly
    if tokens_prompt == 0 and tokens_out == 0:
        return {
            "ok": True,
            "model_slug": slug,
            "cost_usd": 0.0,
            "co2e_g_low": 0.0,
            "co2e_g_mid": 0.0,
            "co2e_g_high": 0.0,
            "embodied_g": 0.0,
            "energy_wh": 0.0,
            "energy_wh_low": 0.0,
            "energy_wh_high": 0.0,
            "size_kind": "none",
            "size_tier": None,
            "size_co2e_g_low": 0.0,
            "size_co2e_g_high": 0.0,
            "size_evidence": None,
            "size_class": None,
            "size_pairs": None,
            "size_basis": None,
            "size_floor": None,
            "location_confidence": "none",
            "zones": [],
            "grid": {},
            "pue": [],
            "data_quality": {},
            "hardware": None,
            "notes": ["Zero tokens"],
        }

    # Check explicit total_b / active_b or user custom override
    override = custom_sizes.get(slug) or custom_sizes.get(raw_model)
    total_b = item.get("total_b") or (override.get("total_b") if override else None)
    active_b = item.get("active_b") or (override.get("active_b") if override else None)

    if total_b is not None and active_b is not None:
        try:
            gen = {
                "model": slug,
                "provider_name": provider,
                "created_at": created_at,
                "native_tokens_prompt": tokens_prompt,
                "native_tokens_cached": tokens_cached,
                "native_tokens_completion": tokens_out,
                "native_tokens_reasoning": tokens_reasoning,
            }
            if gen_ms is not None:
                gen["generation_time"] = float(gen_ms)
            fp = tc.footprint(
                gen,
                total_b=float(total_b),
                active_b=float(active_b),
                offline=offline,
            )
            return {
                "ok": True,
                "model_slug": slug,
                "cost_usd": cost_usd,
                "co2e_g_low": fp.usage_g_low,
                "co2e_g_mid": fp.usage_g_mid,
                "co2e_g_high": fp.usage_g_high,
                "embodied_g": fp.embodied_g,
                "energy_wh": fp.energy_wh,
                "energy_wh_low": fp.energy_wh_low,
                "energy_wh_high": fp.energy_wh_high,
                "size_kind": "custom",
                "size_tier": f"custom ({total_b}B/{active_b}B)",
                "size_co2e_g_low": fp.usage_g_mid,
                "size_co2e_g_high": fp.usage_g_mid,
                "size_evidence": None,
                "size_class": None,
                "size_pairs": None,
                "size_basis": None,
                "size_floor": None,
                "location_confidence": fp.location_confidence,
                "zones": [z["zone"] for z in fp.zones if z.get("carbonIntensity") is not None],
                "grid": {
                    z["zone"]: [round(z["carbonIntensity"], 1), z.get("source")]
                    for z in fp.zones
                    if z.get("carbonIntensity") is not None
                },
                "pue": [round(x, 3) for x in fp.pue_band],
                "data_quality": fp.data_quality,
                "hardware": fp.provenance.get("hardware_class"),
                "grid_weighting": fp.provenance.get("grid_weighting", "equal"),
                "energy_method": fp.provenance["energy_method"],
                "notes": fp.notes,
            }
        except Exception as e:
            return {"ok": False, "error": str(e), "model_slug": slug, "cost_usd": cost_usd}

    est = report.estimate_call(call, offline=offline)
    if "err" in est:
        return {"ok": False, "error": est["err"], "model_slug": slug, "cost_usd": cost_usd}

    notes: list[str] = []
    if est["kind"] == "estimated":
        notes.append(f"Estimated closed-model size (tier: {est['tier']}); size & serving spreads combined in quadrature.")
    else:
        notes.append("Published open-weight model parameter counts.")
        if caveat := tc.MODEL_CAVEATS.get(tc.resolve_model_id(slug)):
            notes.append(caveat)
    if (est.get("power_share") or 0) > 1:
        notes.append(f"Check this estimate: its modelled energy and speed imply {est['power_share']:.0%} of the GPUs' power limit "
                     "at batch 64, which a server cannot sustain. The energy is probably too high.")
    if offline:
        notes.append("Offline annual grid averages used (no live grid API key configured).")
    grid_weighting = est.get("grid_weighting", "equal")
    if grid_weighting == "capacity_prior":
        notes.append("Grid midpoint weighted by operating-capacity prior (range spans full min-max candidate envelope).")
    notes.append("Experimental range estimate from grams-per-token; not metered or audited GHG accounting.")

    return {
        "ok": True,
        "model_slug": slug,
        "cost_usd": cost_usd,
        "co2e_g_low": est["lo"],
        "co2e_g_mid": est["mid"],
        "co2e_g_high": est["hi"],
        "embodied_g": est["emb"],
        "energy_wh": est["wh_mid"],
        "energy_wh_low": est["wh_lo"],
        "energy_wh_high": est["wh_hi"],
        "energy_method": est["energy_method"],
        "size_kind": est["kind"],
        "size_tier": est["tier"],
        "size_co2e_g_low": est.get("size_lo", est["mid"]),
        "size_co2e_g_high": est.get("size_hi", est["mid"]),
        "size_evidence": est.get("size_evidence"),
        "size_class": est.get("size_class"),
        "size_pairs": est.get("size_pairs"),
        "size_basis": est.get("size_basis"),
        "size_floor": est.get("size_floor"),
        "location_confidence": est.get("loc", "unknown"),
        "zones": est.get("zones", []),
        "grid": est.get("grid", {}),
        "pue": est.get("pue", []),
        "data_quality": est.get("dq", {}),
        "hardware": est.get("hw"),
        "grid_weighting": grid_weighting,
        "notes": notes,
    }


class EmissionsHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("EMISSIONS_DEBUG"):
            super().log_message(format, *args)

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self) -> bool:
        if self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"] or "Origin" in self.headers:
            self._send_json(403, {"error": "Forbidden origin or host"})
            return False
        auth = self.headers.get("Authorization", "")
        if not hmac.compare_digest(auth.encode(), b"Bearer " + self.server.token):
            self._send_json(401, {"error": "Authentication required"})
            return False
        return True

    def _read_json(self) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        if self.headers.get_content_type() != "application/json" or not 0 < length <= 16 * 1024 * 1024:
            raise ValueError("Expected a JSON body up to 16 MiB")
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:
        if not self._authorized():
            return
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "version": getattr(tc, "__version__", "unknown"),
                    "models": len(getattr(tc, "MODELS", {})),
                    "live_grid": _has_live_grid_keys(),
                },
            )
            return
        if self.path == "/sizes":
            sizes_file = REPO_ROOT / "data" / "closed_model_sizes.json"
            defaults = json.loads(sizes_file.read_text(encoding="utf-8")) if sizes_file.exists() else {}
            self._send_json(
                200,
                {
                    "ok": True,
                    "tiers": defaults.get("tiers", {}),
                    "custom": _load_custom_sizes(),
                    "caveat": defaults.get("_meta", {}).get("caveat", ""),
                },
            )
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        try:
            req = self._read_json()
            if not isinstance(req, dict):
                raise ValueError("Expected an object")
        except Exception as e:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {e}"})
            return

        offline = not _has_live_grid_keys()
        offline = offline or bool(req.get("offline"))

        if self.path == "/estimate":
            custom = _load_custom_sizes()
            item = req.get("gen") if isinstance(req.get("gen"), dict) else req
            if "total_b" in req:
                item = {**item, "total_b": req["total_b"], "active_b": req.get("active_b")}
            self._send_json(200, _estimate_one(item, custom, offline))
            return

        if self.path == "/estimate-batch":
            items = req.get("items") or []
            if not isinstance(items, list):
                self._send_json(400, {"ok": False, "error": "items must be a list"})
                return
            custom = _load_custom_sizes()
            results = [_estimate_one(it, custom, offline) for it in items]
            self._send_json(200, {"ok": True, "results": results})
            return

        if self.path == "/sizes":
            model = str(req.get("model") or "").strip()
            if not model:
                self._send_json(400, {"ok": False, "error": "model is required"})
                return
            custom = _load_custom_sizes()
            if req.get("delete"):
                custom.pop(model, None)
            else:
                total_b = float(req["total_b"])
                active_b = float(req["active_b"])
                if total_b <= 0 or active_b <= 0 or active_b > total_b:
                    self._send_json(400, {"ok": False, "error": "total_b >= active_b > 0 required"})
                    return
                custom[model] = {"total_b": total_b, "active_b": active_b}
            _save_custom_sizes(custom)
            self._send_json(200, {"ok": True, "custom": custom})
            return

        self._send_json(404, {"ok": False, "error": "Not found"})


class LocalServer(ThreadingHTTPServer):
    """HTTPServer looks up the host's name when it binds, which can take longer on macOS than the dashboard waits."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main() -> None:
    port = int(os.environ.get("EMISSIONS_PORT", "8787"))
    token = os.environ.pop("EMISSIONS_TOKEN", "")
    if not token:
        raise SystemExit("EMISSIONS_TOKEN is required")
    server = LocalServer(("127.0.0.1", port), EmissionsHandler)
    server.token = token.encode()
    print(f"GRAMLY_READY {server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
