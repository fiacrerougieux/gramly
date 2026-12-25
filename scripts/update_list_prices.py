"""Pin list prices for the usage report from OpenRouter's public model list (no key, no user data).

    python3 scripts/update_list_prices.py            # fetch and rewrite data/list_prices.json
    python3 scripts/update_list_prices.py FILE.json  # rebuild from a saved /api/v1/models response

Prices are list prices per million tokens as OpenRouter shows them; ":batch" variants and models
without a prompt or completion price are skipped. The report labels every cost figure as a
list-price estimate, and "API-equivalent" for subscription use.

OpenRouter shows the cheapest live host, whose input price can be far below everyone else's. When output
costs more than MAX_RATIO times input, the row takes the model maker's own price; if there is none, nothing
is written. Models that OpenRouter has withdrawn keep their last price, so old logs still have a cost.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "list_prices.json"
URL = "https://openrouter.ai/api/v1/models"
MAKERS = ("anthropic/", "openai/", "google/", "x-ai/", "mistralai/", "deepseek/", "qwen/",
          "moonshotai/", "z-ai/", "meta-llama/", "minimax/")


MAX_RATIO = 25
MAKER_HOSTS = {"moonshotai/": "Moonshot AI", "qwen/": "Alibaba", "z-ai/": "Z.AI", "deepseek/": "DeepSeek",
               "minimax/": "Minimax", "mistralai/": "Mistral"}


def _per_mtok(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f * 1e6, 6) if f >= 0 else None


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "grams-per-token"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _row(p: dict) -> dict:
    return {"input": _per_mtok(p.get("prompt")), "output": _per_mtok(p.get("completion")),
            "cache_read": _per_mtok(p.get("input_cache_read")), "cache_write": _per_mtok(p.get("input_cache_write"))}


def implausible(row: dict) -> bool:
    return row["output"] > MAX_RATIO * row["input"]


def maker_price(mid: str, get=_get) -> dict | None:
    """The cheapest plausible price the model's own maker charges, or None."""
    host = MAKER_HOSTS.get(mid.split("/")[0] + "/")
    rows = [_row(e.get("pricing") or {}) for e in get(f"{URL}/{mid}/endpoints")["data"]["endpoints"]
            if host and e.get("provider_name") == host]
    rows = [r for r in rows if r["input"] and r["output"] and not implausible(r)]
    return min(rows, key=lambda r: r["input"]) if rows else None


def build(models: list[dict], old: dict | None = None, get=_get) -> dict:
    rows: dict[str, dict] = {}
    maker_priced: list[str] = []
    for m in models:
        mid = str(m.get("id", ""))
        if not mid.startswith(MAKERS) or ":" in mid:
            continue
        p = m.get("pricing") or {}
        row = _row(p)
        if not row["input"] or not row["output"]:
            continue
        if implausible(row):
            fixed = maker_price(mid, get)
            if fixed is None:
                raise ValueError(f"{mid}: output {row['output']} is over {MAX_RATIO}x input {row['input']} and its "
                                 "maker lists no price; check it by hand")
            row = fixed
            maker_priced.append(mid)
        rows[mid] = row
    withdrawn = sorted(set(old or {}) - set(rows))
    rows.update({mid: (old or {})[mid] for mid in withdrawn})
    return {"_meta": {"source": URL, "as_of": date.today().isoformat(), "unit": "USD per million tokens",
                      "note": "List prices as shown by OpenRouter; batch variants excluded. A missing cache_read "
                              "or cache_write price is charged at the input price.",
                      "maker_priced": sorted(maker_priced), "withdrawn_last_known": withdrawn},
            "models": dict(sorted(rows.items()))}


def main(argv: list[str]) -> int:
    if argv:
        raw = json.loads(Path(argv[0]).read_text())
    else:
        raw = _get(URL)
    old = json.loads(OUT.read_text())["models"] if OUT.exists() else {}
    table = build(raw.get("data", []), old)
    OUT.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {len(table['models'])} models to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
