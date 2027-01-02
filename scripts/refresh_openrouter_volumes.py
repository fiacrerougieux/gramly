#!/usr/bin/env python3
"""Refresh OpenRouter daily token volumes (CC BY 4.0) and compute traffic-weighted fleet gCO2e/1M tokens.

Consumes OpenRouter's free Data API `/api/v1/datasets/rankings-daily` (requires any
OPENROUTER_API_KEY env var or macOS keychain entry `openrouter-api-key`).
Preserves `meta.as_of` and mandatory CC BY 4.0 attribution. Zero third-party dependencies.

Usage:
    python3 scripts/refresh_openrouter_volumes.py                    # fetch trailing 30 days
    python3 scripts/refresh_openrouter_volumes.py --days 90          # fetch trailing 90 days
    python3 scripts/refresh_openrouter_volumes.py --fixture raw.json # offline transform test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc

API_URL = "https://openrouter.ai/api/v1/datasets/rankings-daily"
OUT_PATH = ROOT / "data" / "openrouter_token_volumes.json"
DEFAULT_PROMPT_SHARE = 0.75  # Assumed prompt:completion split (3:1) because rankings-daily combines both.


def fetch_rankings_daily(api_key: str, *, days: int = 30, timeout: int = 30) -> dict[str, Any]:
    end_d = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    start_d = end_d - dt.timedelta(days=max(1, min(days, 365)) - 1)
    qs = urllib.parse.urlencode({"start_date": start_d.isoformat(), "end_date": end_d.isoformat()})
    req = urllib.request.Request(
        f"{API_URL}?{qs}",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "grams-per-token/0.4",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _model_g_per_million_tokens(model_id: str, prompt_share: float = DEFAULT_PROMPT_SHARE) -> tuple[float, float, float] | None:
    """Estimate (low, mid, high) operational gCO2e per 1M combined tokens using global fallback fleet & grid."""
    canon = tc.resolve_model_id(model_id)
    if canon not in tc.MODELS:
        return None
    total_b, active_b = tc.MODELS[canon]
    _, q_src, q_bits, widen = tc.assumed_precision(canon)

    # Representative single call scaled to 1M tokens (2k prompt / ~667 out) avoids 1M-token quadratic blowup.
    # Both counts come from one fixed representative total, so the request mix equals prompt_share
    # at every accepted share (no denominator floor).
    ref_total = 2667
    ref_in = min(ref_total - 1, max(1, int(round(ref_total * prompt_share))))
    ref_out = ref_total - ref_in
    scale = 1_000_000.0 / (ref_in + ref_out)
    l_star, _ = tc.model_context_profile(canon, total_b, active_b)
    pred_s = tc._pred_duration_s(active_b, ref_out, ref_in, 0, q_bits, l_star)

    est = tc.estimate_it_energy(
        canon, None, total_b, active_b, ref_out, ref_in, 0, pred_s,
        q_bits, q_src, widen,
    )
    pue_lo, pue_mid, pue_hi = tc.DEFAULT_PUE_BAND
    # Median of DEFAULT_CANDIDATES annual lifecycle intensity (~277-415 g/kWh)
    cand_i = [tc.ANNUAL_INTENSITY[z]["intensity"] for z in tc.DEFAULT_CANDIDATES if z in tc.ANNUAL_INTENSITY]
    i_lo, i_mid, i_hi = min(cand_i), statistics.median(cand_i), max(cand_i)
    e_mid = pue_mid * est["it_wh_mid"] * scale
    e_lo = pue_lo * est["it_wh_low"] * scale
    e_hi = pue_hi * est["it_wh_high"] * scale
    return (
        round(i_lo * e_lo / 1000.0, 2),
        round(i_mid * e_mid / 1000.0, 2),
        round(i_hi * e_hi / 1000.0, 2),
    )


def build_volume_summary(payload: dict[str, Any], *, prompt_share: float = DEFAULT_PROMPT_SHARE) -> dict[str, Any]:
    """Aggregate rankings-daily rows into CC BY 4.0 attributed model shares & fleet gCO2e/1M tokens."""
    meta = payload.get("meta")
    rows = payload.get("data")
    if not isinstance(meta, dict) or not isinstance(meta.get("as_of"), str) or not meta["as_of"].strip():
        raise ValueError("rankings-daily response is missing meta.as_of")
    if not isinstance(rows, list):
        raise ValueError("rankings-daily response is missing its data array")
    as_of = meta["as_of"]

    by_model: dict[str, int] = defaultdict(int)
    dates: set[str] = set()
    other_tokens = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        d = r.get("date")
        if d:
            dates.add(str(d))
        slug = str(r.get("model_permaslug") or r.get("model") or "").strip()
        toks = int(r.get("total_tokens") or 0)
        if toks <= 0:
            continue
        if not slug or slug.lower() == "other":
            other_tokens += toks
        else:
            by_model[slug] += toks

    total_tokens = sum(by_model.values()) + other_tokens
    models_out: list[dict[str, Any]] = []
    matched_tokens = 0
    weighted_g_lo = weighted_g_mid = weighted_g_hi = 0.0

    for slug, toks in sorted(by_model.items(), key=lambda x: -x[1]):
        canon = tc.resolve_model_id(slug)
        in_catalog = canon in tc.MODELS
        g_band = _model_g_per_million_tokens(canon, prompt_share=prompt_share) if in_catalog else None
        share = (toks / total_tokens) if total_tokens > 0 else 0.0
        if g_band is not None:
            matched_tokens += toks
            weighted_g_lo += toks * g_band[0]
            weighted_g_mid += toks * g_band[1]
            weighted_g_hi += toks * g_band[2]
        models_out.append({
            "model_permaslug": slug,
            "canonical_model": canon if in_catalog else None,
            "total_tokens": toks,
            "token_share": round(share, 6),
            "in_open_catalog": in_catalog,
            "g_per_1m_tokens_band": list(g_band) if g_band else None,
        })

    fleet_band = (
        [
            round(weighted_g_lo / matched_tokens, 2),
            round(weighted_g_mid / matched_tokens, 2),
            round(weighted_g_hi / matched_tokens, 2),
        ]
        if matched_tokens > 0 else None
    )
    return {
        "_meta": {
            "checked": dt.date.today().isoformat(),
            "as_of": as_of,
            "source": f"Source: OpenRouter (openrouter.ai/rankings), as of {as_of}.",
            "license": "CC BY 4.0 (OpenRouter Data API; Licensed under CC BY 4.0)",
            "source_url": "https://openrouter.ai/rankings",
            "upstream_meta": meta,
            "date_range": [min(dates), max(dates)] if dates else [],
            "n_days": len(dates),
            "assumed_prompt_share": prompt_share,
            "caveat": (
                "rankings-daily combines prompt and completion tokens under each upstream provider's tokenizer "
                "and omits provider breakdown. Fleet gCO2e/1M tokens covers catalog-matched open-weight models only "
                "and assumes a representative prompt:completion split."
            ),
        },
        "summary": {
            "total_tokens": total_tokens,
            "other_tokens": other_tokens,
            "open_catalog_matched_tokens": matched_tokens,
            "open_catalog_matched_share": round(matched_tokens / total_tokens, 4) if total_tokens > 0 else 0.0,
            "fleet_g_per_1m_tokens_band": fleet_band,
        },
        "models": models_out,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Refresh OpenRouter CC BY 4.0 daily token volumes")
    p.add_argument("--days", type=int, default=30, help="Trailing days to fetch (max 365)")
    p.add_argument("--prompt-share", type=float, default=DEFAULT_PROMPT_SHARE)
    p.add_argument("--fixture", type=Path, default=None, help="Offline JSON fixture matching rankings-daily response")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--dry-run", action="store_true", help="Print JSON to stdout instead of writing file")
    args = p.parse_args(argv)
    if not 0.0 < args.prompt_share < 1.0:
        p.error("--prompt-share must be between 0 and 1, exclusive")

    if args.fixture:
        raw = json.loads(args.fixture.read_text(encoding="utf-8"))
    else:
        key = tc.secret("openrouter-api-key", "OPENROUTER_API_KEY")
        if not key:
            print("OPENROUTER_API_KEY not set (and no keychain item 'openrouter-api-key'); pass --fixture for offline mode.", file=sys.stderr)
            return 2
        try:
            raw = fetch_rankings_daily(key, days=args.days)
        except urllib.error.HTTPError as exc:
            print(f"OpenRouter rankings request failed with HTTP {exc.code}: {exc.reason}.", file=sys.stderr)
            return 1
        except urllib.error.URLError as exc:
            print(f"Could not reach OpenRouter rankings: {exc.reason}.", file=sys.stderr)
            return 1

    summary = build_volume_summary(raw, prompt_share=args.prompt_share)
    txt = json.dumps(summary, indent=2) + "\n"
    if args.dry_run:
        print(txt)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
        print(f"Wrote {args.out} ({len(summary['models'])} models, as_of={summary['_meta']['as_of']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
