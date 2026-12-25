#!/usr/bin/env python3
"""Rebuild data/model_speeds.json from OpenRouter's public benchmark export (CC BY 4.0, no key).

    python3 scripts/update_model_speeds.py 2026-12-25   # fetch that day's export (dated files never change)
    python3 scripts/update_model_speeds.py FILE.json    # rebuild from a saved export

Speed is output tokens divided by generation time, summed over OpenRouter's own tau2-bench airline runs on
the maker's own API. That benchmark is a many-step task with tool calls, the closest of the two exported to
the coding agent logs these speeds fill in. A model the export lacks gets no speed.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "model_speeds.json"
URL = "https://openrouter.ai/api/v1/datasets/exports/benchmark-leaderboard/2026-12-25.json"
BENCHMARK = "tau_bench_verified_airline"
MAKER_HOSTS = {"anthropic": "Anthropic", "openai": "OpenAI", "google": "Google AI Studio"}
MODELS = (
    "anthropic/claude-fable-5", "anthropic/claude-fable-5.1", "anthropic/claude-fable-5.2",
    "anthropic/claude-haiku-5.5", "anthropic/claude-opus-5", "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-5.5", "google/gemini-3-flash-preview", "google/gemini-3.1-pro-preview",
    "openai/gpt-5.4", "openai/gpt-5.4-mini", "openai/gpt-5.5", "openai/gpt-5.6-luna", "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra", "openai/gpt-6-astra", "openai/gpt-6-luna", "openai/gpt-6-sol",
)


def dated_url(date: str) -> str:
    return f"{URL.rsplit('/', 1)[0]}/{date}.json"


def build(export: dict) -> dict:
    if export["license"]["name"] != "CC BY 4.0":
        raise ValueError(f"licence changed: {export['license']}")
    rows = {(r["model_slug"], r["provider_name"]): r for r in export["rows"] if r["benchmark"] == BENCHMARK}
    models = {}
    for mid in MODELS:
        host = MAKER_HOSTS[mid.split("/")[0]]
        r = rows.get((mid, host))
        if r is None:
            raise ValueError(f"{mid}: no {BENCHMARK} row on {host}")
        models[mid] = {
            "tps": round(1000 * r["avg_output_tokens_per_task"] / r["avg_duration_per_task_ms"], 1),
            "source": f"OpenRouter airline benchmark on {host}, {r['total_questions']} tasks, "
                      f"last run {r['last_run_timestamp'][:10]} (CC BY 4.0)"}
    return {"_meta": {
        "version": export["snapshot_date"],
        "status": "public measurements",
        "unit": "output tokens per second of generation time",
        "attribution": export["attribution"],
        "license": export["license"]["url"],
        "source_url": dated_url(export["snapshot_date"]),
        "changes": "Gramly selected models and the maker's own API, then divided average output tokens per task by "
                   "average generation time per task. OpenRouter does not endorse this use.",
        "use": "Only for a model none of whose calls in your own logs are timed. A model with timed calls uses the "
               "median speed of those calls instead. Duration = output tokens / speed.",
        "caveat": "One benchmark, and speeds vary with load and settings. The export does not state the reasoning "
                  "effort, or whether the wait for the first token counts.",
    }, "models": models}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    if re.fullmatch(r"\d{4}-\d\d-\d\d", argv[0]):
        req = urllib.request.Request(dated_url(argv[0]), headers={"User-Agent": "grams-per-token"})
        with urllib.request.urlopen(req, timeout=60) as r:
            export = json.loads(r.read())
    else:
        export = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    table = build(export)
    OUT.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(table['models'])} models to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
