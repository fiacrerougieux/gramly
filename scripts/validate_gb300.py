#!/usr/bin/env python3
"""Test prompt and reply energy on one GB300 GPU, using IggyBench's readings. Changes no estimate.

    python3 scripts/validate_gb300.py --write | --check
    python3 scripts/validate_gb300.py --import DIR   # rebuild data/iggybench_gb300.json from the unpacked raw archive

The correction tested here (2.5 times) was worked out in validate_prompts.py from other readings, before these were opened.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts.validate_prompts import split  # noqa: E402
from scripts.validate_sweetspot import average, typical  # noqa: E402

DATA = ROOT / "data" / "iggybench_gb300.json"
REPORT = ROOT / "reports" / "GB300 validation.md"
CORRECTION = 2.5
USERS = (16, 64)
CHAT, DOCUMENT = (1024, 512), (8192, 256)              # the two shapes that give the split
UNSEEN = ((512, 4096), (8192, 1024))                   # shapes the split has to predict
KEY = ("tag", "runid", "test", "profile", "in", "out", "prefix", "conc", "rate")
RAW_KEY = ("modelo", "runid", "test", "perfil", "in", "out", "prefijo", "conc", "rate")


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def import_rows(raw: Path, tags: set[str]) -> list[list]:
    """Rows with no cached prefix and no failed request. The archive repeats some runs in two tables."""
    window = {}
    for path in sorted(raw.glob("results/*/*/runs.csv")):
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                window[tuple(r[k] for k in KEY)] = float(r["end"]) - float(r["start"])
    found = {}
    for path in sorted(raw.glob("derived/*resumen_runs.csv")):
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = tuple(r[k] for k in RAW_KEY)
                if (r["modelo"] in tags and r["test"] in ("T2", "T3", "T12") and r["prefijo"] == "0" and r["fallos"] == "0"
                        and r["gpu_w_media"] and key in window):
                    found[key] = [r["modelo"], r["runid"], r["test"], int(r["in"]), int(r["out"]), int(r["conc"]), int(r["ok"]),
                                  round(float(r["duracion_s"]), 3), round(window[key], 3), round(float(r["gpu_w_media"]), 1)]
    return [found[k] for k in sorted(found)]


def rows(data: dict) -> list[dict]:
    names = data["_meta"]["columns"]
    return [dict(zip(names, r, strict=True)) for r in data["rows"]]


def joules(r: dict, idle_w: float) -> float:
    """GPU joules per request. Average power covers the load test's start-up too, so take that idle time out."""
    return (r["gpu_w"] * r["window_s"] - idle_w * (r["window_s"] - r["load_s"])) / r["requests"]


def estimate(m: dict, prompt: int, reply: int, users: int) -> float:
    total, active, bits = m["total_b"], m["active_b"], m["bits"]
    l_star, _ = tc.model_context_profile(m["id"], total, active)
    est = tc.estimate_it_energy(m["id"], None, total, active, reply, prompt, 0, tc._pred_duration_s(active, reply, prompt, 0, bits, l_star),
                                bits, "user", False, hardware="gb300", apply_idle=False, batch=users)
    source = (est["inferencex_row"] or {}).get("gpu_family") if "gpu_measured" in est["energy_basis"] else None
    return est["it_wh_mid"] * 3600 / (tc.hw_it_to_gpu_ratio(source) if source else tc.IT_TO_GPU_RATIO)


def loaded(data: dict) -> dict:
    """Reading per request at each load, by (model tag, users) and then (prompt, reply)."""
    found: dict = {}
    for r in rows(data):
        if r["test"] != "T2" and r["users"] in USERS:
            found.setdefault((r["tag"], r["users"]), {})[r["input"], r["output"]] = joules(r, data["_meta"]["idle_gpu_w"])
    return {k: v for k, v in found.items() if CHAT in v and DOCUMENT in v}


def long_slope(data: dict, tag: str) -> float:
    """Joules per extra prompt token from 16,384 tokens to the longest prompt, one request at a time. Average over runs."""
    runs: dict = {}
    for r in rows(data):
        if r["tag"] == tag and r["test"] == "T2" and r["input"] >= 16384:
            runs.setdefault(r["run"], {})[r["input"]] = joules(r, data["_meta"]["idle_gpu_w"])
    slopes = [(v[max(v)] - v[16384]) / (max(v) - 16384) for v in runs.values()]
    return sum(slopes) / len(slopes)


def score(data: dict, readings_hidden: bool = False, times: float = 1.0) -> list[dict]:
    models, out = data["_meta"]["models"], []
    with patch.object(tc, "INFERENCEX_POWER", {} if readings_hidden else tc.INFERENCEX_POWER), \
            patch.object(tc, "PREFILL_WH_PER_B_ACTIVE_BF16", tc.PREFILL_WH_PER_B_ACTIVE_BF16 * times):
        for (tag, users), seen in loaded(data).items():
            m = models[tag]
            read = split((*CHAT, seen[CHAT]), (*DOCUMENT, seen[DOCUMENT]))
            est = split(*((*s, estimate(m, *s, users)) for s in (CHAT, DOCUMENT)))
            out.append({"tag": tag, "users": users, "moe": m["active_b"] < 0.99 * m["total_b"], "read": read,
                        "prompt": est[0] / read[0], "reply": est[1] / read[1],
                        "total": {s: estimate(m, *s, users) / j for s, j in seen.items()},
                        "unseen": {s: (read[0] * s[0] + read[1] * s[1]) / seen[s] for s in UNSEEN if s in seen}})
    return out


def report(data: dict) -> str:
    meta = data["_meta"]
    names = {t: m["name"] for t, m in meta["models"].items()}
    versions = {(hidden, times): score(data, hidden, times) for hidden in (False, True) for times in (1.0, CORRECTION)}
    default, formula = versions[False, 1.0], versions[True, 1.0]
    moe_default, moe_formula = [r for r in default if r["moe"]], [r for r in formula if r["moe"]]
    dense = [r for r in default if not r["moe"]]
    unseen = [v for r in default for v in r["unseen"].values()]

    def totals(hidden: bool, times: float, long: bool | None, moe: bool = True) -> list[float]:
        return [v for r in versions[hidden, times] if r["moe"] == moe for s, v in r["total"].items() if long is None or (s[0] == 8192) == long]

    def line(label: str, hidden: bool, long: bool | None, moe: bool = True) -> str:
        a, b = totals(hidden, 1.0, long, moe), totals(hidden, CORRECTION, long, moe)
        return f"| {label} | {len(a)} | {typical(a):.2f}× | {typical(b):.2f}× | {average(a):.2f}× | {average(b):.2f}× |"
    low = average([r["prompt"] for r in moe_formula])
    return "\n".join([
        "# Prompt and reply energy on a GB300", "", "*Generated by `scripts/validate_gb300.py --write`.*", "",
        "The [long prompt report](Long%20prompts.md) found our formula too low for mixture-of-experts models, and said a fix needed new readings to test it. "
        "These are new readings, on a newer GPU. **No estimate changes.**", "",
        f"- **The formula alone is too low again.** It gives {low:.2f} times the measured prompt energy for four mixture-of-experts models, about {1 / low:.1f} times too little.",
        f"- **The earlier correction helps the formula.** Multiplying prompt energy by {CORRECTION} cuts the typical error on 8,192-token prompts from "
        f"{typical(totals(True, 1.0, True)):.2f}× to {typical(totals(True, CORRECTION, True)):.2f}×.",
        f"- **It does not help the default estimate.** The default borrows readings from similar models, and already averages {average(totals(False, 1.0, None)):.2f} times the reading. "
        f"The correction takes its typical error on those prompts from {typical(totals(False, 1.0, True)):.2f}× to {typical(totals(False, CORRECTION, True)):.2f}×.",
        "- **So the correction stays out.** The default's larger error here is reply energy, which is too high.", "",
        "## What was measured", "",
        f"[IggyBench]({meta['url']}) ran open models on one NVIDIA DGX Station GB300 in October 2026 and logged GPU power every second. We use its GPU figure, "
        "not the module figure that adds the processor, and not wall power.", "",
        f"Each test's average power includes about 10 seconds of start-up at {meta['idle_gpu_w']} W, which we take out. "
        "Two request shapes at the same load then give two equations, which split prompt energy from reply energy: "
        f"{CHAT[0]:,} tokens in with {CHAT[1]} out, and {DOCUMENT[0]:,} in with {DOCUMENT[1]} out.", "",
        f"The split assumes a token costs the same in both. We checked it on {len(unseen)} tests of other shapes that it had not used. "
        f"It predicts them at {min(unseen):.2f} to {max(unseen):.2f} times the reading.", "",
        "## Energy per token", "",
        "| Model | Type | Users | Prompt, mJ/token | Prompt, formula over reading | Prompt, default over reading | Reply, J/token | Reply, default over reading |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {names[d['tag']]} | {'Mixture of experts' if d['moe'] else 'Dense'} | {d['users']} | {d['read'][0] * 1000:.0f} | {f['prompt']:.2f}× | {d['prompt']:.2f}× | "
          f"{d['read'][1]:.2f} | {d['reply']:.2f}× |" for d, f in zip(default, formula, strict=True)), "",
        f"The formula column hides every InferenceX reading. Averages for the mixture-of-experts models: prompt {low:.2f}× with the formula and "
        f"{average([r['prompt'] for r in moe_default]):.2f}× by default, reply {average([r['reply'] for r in moe_formula]):.2f}× with the formula and {average([r['reply'] for r in moe_default]):.2f}× by default.", "",
        "## Whole requests, with and without the correction", "",
        "| Estimate | Tests | Typical error now | With the correction | Average ratio now | With the correction |", "|---|---:|---:|---:|---:|---:|",
        line("Formula, 8,192-token prompts", True, True), line("Formula, shorter prompts", True, False),
        line("Default, 8,192-token prompts", False, True), line("Default, shorter prompts", False, False),
        line("Default, dense model, all prompts", False, None, False), "",
        f"The dense model shows why one multiplier cannot apply to every model: its prompt energy is already {min(r['prompt'] for r in dense):.2f} to {max(r['prompt'] for r in dense):.2f} times the reading.", "",
        "## A check with very long prompts", "",
        "The same benchmark sent single prompts of up to 131,072 tokens with 16-token replies. This is the extra energy per prompt token above 16,384, one request at a time.", "",
        "| Model | Very long prompts, mJ/token | 64 users, mJ/token |", "|---|---:|---:|",
        *(f"| {names[d['tag']]} | {long_slope(data, d['tag']) * 1000:.0f} | {d['read'][0] * 1000:.0f} |" for d in default if d["users"] == 64), "",
        "The two are close for the other three mixture-of-experts models. gpt-oss-120b uses about twice as much per token on very long prompts sent alone. "
        "The lone prompts last only a few seconds, so one-second power readings are coarse for them.", "",
        "## What would settle it", "",
        "On these readings the formula needs a higher prompt term and the default a lower reply term. They should change together, then be tested on readings neither has seen. "
        "A metered server is still missing: these readings cover the GPU only.", "",
        "## Limits", "",
        "- One GPU, one engine and one run for most points. The author repeated two points, and throughput varied by up to 1.4%.",
        "- Prompts were random tokens. Real ones can behave differently, above all with speculative decoding, which Qwen3.8-Flash-Next used.",
        "- We used sizes from the benchmark's model table. Precision differs between models.",
        "- The machine is a workstation with one GPU, not a data-centre rack.",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--import", dest="raw", type=Path, metavar="DIR")
    a = ap.parse_args(argv)
    data = load()
    if a.raw:
        data["rows"] = import_rows(a.raw, set(data["_meta"]["models"]))
        body = ",\n".join("  " + json.dumps(r) for r in data["rows"])
        DATA.write_text('{\n "_meta": ' + json.dumps(data["_meta"], indent=1, ensure_ascii=False).replace("\n", "\n ") + ',\n "rows": [\n' + body + "\n ]\n}\n", encoding="utf-8")
        return 0
    text = report(data)
    if a.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("GB300 report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
