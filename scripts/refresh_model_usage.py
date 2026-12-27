#!/usr/bin/env python3
"""Refresh each maker's model mix from OpenRouter, and list models we have not graded.

Reads the last 30 full days of OpenRouter's daily rankings (CC BY 4.0) and writes, for each maker in
data/disclosure.json, the most used text models that together cover 80% of its listed tokens. Run it
every week: the window slides, so new models enter within days and one week cannot swing a score.

The rankings list only the 50 most used models a day. A maker seen on fewer than MIN_DAYS days gets no
mix and keeps its main model's score. It never changes a grade.

Needs OPENROUTER_API_KEY or the macOS keychain entry `openrouter-api-key`. The check for new models
reads the public model list and needs no key, so it still runs and is reported when the key is missing.

Usage:
    python3 scripts/refresh_model_usage.py                       # report only
    python3 scripts/refresh_model_usage.py --update              # also rewrite the usage in data/disclosure.json
    python3 scripts/refresh_model_usage.py --report usage.md     # write the report to a file
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts.refresh_openrouter_volumes import fetch_rankings_daily  # noqa: E402

DISCLOSURE = ROOT / "data" / "disclosure.json"
MODELS_URL = "https://openrouter.ai/api/v1/models"
SOURCE = "https://openrouter.ai/rankings"
WINDOW_DAYS = 30
COVER = 0.8
MOST_MODELS = 5
MIN_DAYS = 5
MAKERS = {
    "ai21": "AI21 Labs (Jamba)", "amazon": "Amazon Nova", "anthropic": "Anthropic", "baidu": "Baidu (ERNIE)",
    "bytedance-seed": "ByteDance (Seed)", "cohere": "Cohere", "deepseek": "DeepSeek", "google": "Google (Gemini)",
    "meta": "Meta (Llama)", "meta-llama": "Meta (Llama)", "minimax": "MiniMax", "mistralai": "Mistral",
    "moonshotai": "Moonshot AI", "nvidia": "NVIDIA (Nemotron / NIM)", "openai": "OpenAI",
    "perplexity": "Perplexity", "qwen": "Alibaba (Qwen)", "stepfun": "StepFun", "tencent": "Tencent (Hunyuan)",
    "x-ai": "xAI", "z-ai": "Z.AI",
}
# Decision models return a label, not text, so their tokens do not belong in the mix.
NOT_TEXT = ("perplexity/pplx-decider",)


def base_slug(slug: str) -> str:
    """Drop the price variant and release date: a/b-20261217:free becomes a/b.

    "-contributor" was Meta's discount for letting it train on your data, not another model.
    """
    return re.sub(r"(-contributor)?(-\d{8})?$", "", slug.split(":")[0], count=1)


def graded_slugs(company: dict[str, Any]) -> dict[str, str]:
    """OpenRouter slug -> our model name, for the models we have graded."""
    models = [company["main_model"], *company.get("other_models", [])]
    return {m["openrouter"]: m["name"] for m in models if m.get("openrouter")}


def model_mix(rows: list[dict[str, Any]], providers: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each maker's most used models until they cover COVER of its listed tokens."""
    tokens: dict[str, Counter[str]] = defaultdict(Counter)
    days: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        slug = base_slug(row["model_permaslug"])
        maker = MAKERS.get(slug.split("/")[0])
        if maker in providers and not slug.startswith(NOT_TEXT):
            tokens[maker][slug] += int(row["total_tokens"])
            days[maker].add(row["date"])
    out = {}
    for maker, used in tokens.items():
        total = sum(used.values())
        if len(days[maker]) < MIN_DAYS or not total:
            continue
        names, models, covered = graded_slugs(providers[maker]), [], 0
        for slug, count in sorted(used.items(), key=lambda item: (-item[1], item[0]))[:MOST_MODELS]:
            models.append({"name": names.get(slug, slug), "tokens": count})
            covered += count
            if covered >= COVER * total:
                break
        out[maker] = {"days": len(days[maker]), "covered": round(covered / total, 3), "models": models}
    return out


def apply_mix(disc: dict[str, Any], raw: dict[str, Any]) -> None:
    """Replace every maker's usage. A maker that left the rankings loses its old mix."""
    meta = raw["meta"]
    mix = model_mix(raw["data"], disc["providers"])
    disc["_meta"]["usage"] = {
        "source": SOURCE, "license": "CC BY 4.0, OpenRouter. Modified: totalled by model over the window.",
        "start": meta["start_date"], "end": meta["end_date"],
        "limit": "Only the 50 most used models on OpenRouter each day. It leaves out use through a maker's own apps and API.",
    }
    for name, company in disc["providers"].items():
        company.pop("usage", None)
        if name in mix:
            company["usage"] = mix[name]


def ungraded(disc: dict[str, Any]) -> list[tuple[str, str, float]]:
    """Models in a maker's mix that we have not graded, with their share of the mix."""
    out = []
    for maker, company in disc["providers"].items():
        used = company.get("usage", {}).get("models", [])
        known = {company["main_model"]["name"], *(m["name"] for m in company.get("other_models", []))} if used else set()
        total = sum(m["tokens"] for m in used)
        out += [(maker, m["name"], m["tokens"] / total) for m in used if m["name"] not in known]
    return sorted(out, key=lambda row: -row[2])


def new_models(catalogue: list[dict[str, Any]], disc: dict[str, Any], today: dt.date) -> list[tuple[str, str, str]]:
    """Text models listed in the window that we have not graded: (date, maker, name), newest first."""
    known = {slug for c in disc["providers"].values() if "main_model" in c for slug in graded_slugs(c)}
    since = today - dt.timedelta(days=WINDOW_DAYS)
    out = []
    for model in catalogue:
        slug = base_slug(model.get("canonical_slug") or model["id"])
        maker = MAKERS.get(slug.split("/")[0])
        listed = dt.datetime.fromtimestamp(model["created"], dt.timezone.utc).date()
        text = model.get("architecture", {}).get("output_modalities", ["text"]) == ["text"]
        if (maker in disc["providers"] and text and listed >= since and ":" not in model["id"]
                and slug not in known and not slug.startswith(NOT_TEXT)):
            out.append((listed.isoformat(), maker, model["name"].split(": ")[-1]))
    return sorted(out, reverse=True)


def render(disc: dict[str, Any], fresh: list[tuple[str, str, str]], problems: list[str]) -> str:
    lines = ["# Models to grade", ""]
    lines += [f"**{p}**\n" for p in problems]
    usage = disc["_meta"].get("usage")
    if usage:
        lines += [f"Usage from {usage['start']} to {usage['end']}.", ""]
    missing = ungraded(disc)
    lines += ["## Widely used, not graded", ""]
    lines += [f"- **{maker}**: {name}, {share:.0%} of the models counted" for maker, name, share in missing] or ["None."]
    lines += ["", f"## Listed in the last {WINDOW_DAYS} days, not graded", ""]
    lines += [f"- {day} **{maker}**: {name}" for day, maker, name in fresh] or ["None."]
    return "\n".join(lines) + "\n"


def fetch_catalogue(timeout: int = 30) -> list[dict[str, Any]]:
    req = urllib.request.Request(MODELS_URL, headers={"User-Agent": "grams-per-token/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["data"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--update", action="store_true", help="Rewrite the usage in data/disclosure.json.")
    ap.add_argument("--report", type=Path, help="Write the Markdown report here (default: stdout).")
    a = ap.parse_args(argv)
    disc = json.loads(DISCLOSURE.read_text(encoding="utf-8"))
    problems, fresh = [], []
    key = tc.secret("openrouter-api-key", "OPENROUTER_API_KEY")
    if not key:
        problems.append("Usage was not refreshed: OPENROUTER_API_KEY is not set.")
    else:
        try:
            apply_mix(disc, fetch_rankings_daily(key, days=WINDOW_DAYS))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            problems.append(f"Usage was not refreshed: {type(exc).__name__} {getattr(exc, 'code', '')}".rstrip() + ".")
    try:
        fresh = new_models(fetch_catalogue(), disc, dt.datetime.now(dt.timezone.utc).date())
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        problems.append(f"New models were not checked: {type(exc).__name__}.")
    report = render(disc, fresh, problems)
    if a.report:
        a.report.write_text(report, encoding="utf-8")
    else:
        print(report)
    if a.update and "usage" in disc["_meta"]:
        DISCLOSURE.write_text(json.dumps(disc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
