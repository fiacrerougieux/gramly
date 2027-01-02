#!/usr/bin/env python3
"""Count the weight precision hosts report for open-weight models on OpenRouter.

The counts back the precision we assume when nobody states one (token_carbon.assumed_precision).
Needs the network:
    python3 scripts/refresh_served_precision.py
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402

API = "https://openrouter.ai/api/v1/models"
OUT = ROOT / "data" / "served_precision.json"


def get(url: str) -> dict:
    with urlopen(Request(url, headers={"User-Agent": "python"}), timeout=30) as response:
        return json.load(response)


def count(endpoints: list[dict]) -> dict[str, int]:
    """Endpoints by bits per weight. An unstated or unknown name counts as "unstated"."""
    bits = Counter(str(tc.QUANT_TO_BITS.get(str(e.get("quantization") or "").lower(), "unstated")) for e in endpoints)
    return dict(sorted(bits.items()))


def build(models: dict[str, list[dict]], as_of: str) -> dict:
    counts = {m: count(endpoints) for m, endpoints in sorted(models.items()) if endpoints}
    total: Counter[str] = Counter()
    for c in counts.values():
        total.update(c)
    return {
        "_meta": {
            "source": API + "/{model}/endpoints",
            "as_of": as_of,
            "scope": "Open-weight models (those with a Hugging Face id), without the :free style variants",
            "limit": "What hosts report to OpenRouter. We haven't checked it. Each endpoint counts once, whatever its traffic.",
        },
        "endpoints_by_bits": dict(sorted(total.items())),
        "models": counts,
    }


def main() -> None:
    ids = [m["id"] for m in get(API)["data"] if m.get("hugging_face_id") and ":" not in m["id"]]
    with ThreadPoolExecutor(6) as pool:
        found = pool.map(lambda m: get(f"{API}/{m}/endpoints")["data"]["endpoints"], ids)
        data = build(dict(zip(ids, found, strict=True)), date.today().isoformat())
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(OUT.relative_to(ROOT), data["endpoints_by_bits"])


if __name__ == "__main__":
    main()
