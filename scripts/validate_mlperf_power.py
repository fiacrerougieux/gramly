"""Score the default estimator against every public MLPerf LLM power run. Offline by default.

data/mlperf_power_runs.json lists 35 metered runs (rounds 3.1 to 5.1). This suite sits beside the
frozen 18-run suite in scripts/validate_candidate.py, which other studies and profiles depend on.

    python3 scripts/validate_mlperf_power.py --check                      # report matches the data
    python3 scripts/validate_mlperf_power.py --write                      # rebuild the report
    python3 scripts/validate_mlperf_power.py --logs DIR --download --check  # recompute from raw logs
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import calibration_leaderboard as board  # noqa: E402
from scripts import validate_candidate as candidate  # noqa: E402
from scripts import validate_wall as wall  # noqa: E402
from scripts.serving_candidate import DEVICES, WORK, Case, estimate  # noqa: E402

DATA = ROOT / "data/mlperf_power_runs.json"
REPORT = ROOT / "reports/MLPerf power validation.md"
MEASURED = ("sha256", "power_begin", "power_end", "meter_samples", "mean_w", "samples_s", "output_tokens_s")
# LoadGen credits GPT-J with a fixed 69 generated tokens per sample.
GPTJ_TOKENS, GPTJ_BEAMS = 69, 4
GPTJ_NAME, GPTJ_PARAMS_B, GPTJ_PROMPT = "eleutherai/gpt-j-6b", 6.05, 750
# Two-sided 95% Student t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def load() -> list[dict]:
    return json.loads(DATA.read_text(encoding="utf-8"))["rows"]


def measure(detail: str, summary: str, spl: str, row: dict) -> dict:
    """Recompute mean AC watts and output rate for one run from its raw logs."""
    marks, n, watts = wall.checked_window(detail, summary, spl, total_only=row["meter_check"] == "total_only")
    if row["scenario"] == "SingleStream":
        # LoadGen rounds QPS to two decimals, so use the measured mean latency.
        samples = 1e9 / wall.positive_metric(summary, "Mean latency (ns)")
    else:
        samples = wall.rate(summary, row["scenario"], "samples")
    tokens = samples * GPTJ_TOKENS if row["workload"] == "gptj" else wall.rate(summary, row["scenario"], "tokens")
    result = {"mean_w": watts, "samples_s": round(samples, 5), "output_tokens_s": round(tokens, 4)}
    if not all(math.isfinite(v) and v > 0 for v in result.values()):
        raise ValueError("Invalid rounded power or throughput")
    return {**marks, "meter_samples": n, **result}


def recompute(folder: Path, download: bool, rows: list[dict]) -> list[dict]:
    jobs = [(row["source"] + "/" + name, folder / f"{i:02d}-{name}") for i, row in enumerate(rows) for name in wall.FILES]
    if download:
        import urllib.request

        def fetch(job):
            url, path = job
            if not path.exists():
                with urllib.request.urlopen(url, timeout=45) as response:
                    path.write_bytes(response.read())

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, jobs))
    result = []
    for i, row in enumerate(rows):
        blobs = {name: (folder / f"{i:02d}-{name}").read_bytes() for name in wall.FILES}
        digests = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
        result.append({**row, "sha256": digests, **measure(*(blobs[n].decode() for n in wall.FILES), row)})
    return result


def measured_j(row: dict) -> float:
    return row["mean_w"] / row["output_tokens_s"]


def band(row: dict, beams: int = 1) -> tuple[float, float, float] | None:
    """Default low, mid and high joules per credited output token, or None without a GPU profile."""
    if row["gpu"] == "rtx_4090":
        return None
    if row["workload"] != "gptj":
        return board.gramly_wall_band(Case(row["gpu"], row["workload"], row["scenario"], row["cap_w"]))
    hw = "h100" if row["gpu"] in ("h100_pcie", "h100_nvl") else row["gpu"]
    p, out = GPTJ_PARAMS_B, GPTJ_TOKENS * beams
    ls, _ = tc.model_context_profile(GPTJ_NAME, p, p)
    est = tc.estimate_it_energy(GPTJ_NAME, None, p, p, out, GPTJ_PROMPT, 0, tc._pred_duration_s(p, out, GPTJ_PROMPT, 0, 8, ls),
                                8, "user", False, hardware=hw, apply_idle=False)
    low, mid, high = (est["it_wh_" + q] * 3600 / GPTJ_TOKENS for q in ("low", "mid", "high"))
    return low, mid, high


def summarise(pairs: list[tuple[dict, tuple[float, float, float]]]) -> dict:
    """Pooled run ratios plus a t interval on system means. Runs on one server are not independent."""
    ratios = [b[1] / measured_j(r) for r, b in pairs]
    systems = defaultdict(list)
    for (r, _), ratio in zip(pairs, ratios, strict=True):
        systems[r["system"]].append(math.log(ratio))
    means = [stats.mean(v) for v in systems.values()]
    centre = stats.mean(means)
    half = T95[len(means) - 1] * stats.stdev(means) / math.sqrt(len(means))
    return {
        "runs": len(pairs), "systems": len(systems),
        "mean": math.exp(stats.mean(math.log(x) for x in ratios)),
        "min": min(ratios), "max": max(ratios),
        "in_band": sum(b[0] <= measured_j(r) <= b[2] for r, b in pairs),
        "system_mean": math.exp(centre), "low": math.exp(centre - half), "high": math.exp(centre + half),
        "by_system": {k: (len(v), math.exp(stats.mean(v))) for k, v in sorted(systems.items())},
    }


def evaluate(rows: list[dict]) -> dict:
    chat = [(r, band(r)) for r in rows if r["workload"] in WORK]
    gptj = [(r, band(r), band(r, GPTJ_BEAMS)) for r in rows if r["workload"] == "gptj" and band(r)]
    snap = json.loads(candidate.SNAP.read_text(encoding="utf-8"))
    vendors = {r["submitter"] for r in rows}
    refs = [x for x in candidate.references(snap) if x.vendor not in vendors]
    peers = defaultdict(list)
    for r, b in chat:
        case, shape = Case(r["gpu"], r["workload"], r["scenario"], r["cap_w"]), WORK[r["workload"]]
        bits = DEVICES[case.gpu].bits
        peers["Gramly default"].append(b[1])
        peers["Gramly loaded-server forecast"].append(estimate(case, refs))
        peers["EcoLogits (JOSS 2025)"].append(board.ecologits_server_j_per_tok(shape.total, shape.active, bits))
        peers["green-ai"].append(board.green_ai_server_j_per_tok(shape.total, shape.active, bits, shape.prompt, shape.output))
    meas = [measured_j(r) for r, _ in chat]
    return {
        "chat": chat, "gptj": gptj, "references": len(refs),
        "headline": summarise(chat),
        "with_idle": summarise([(r, board.gramly_wall_band(
            Case(r["gpu"], r["workload"], r["scenario"], r["cap_w"]), apply_idle=True)) for r, _ in chat]),
        "frozen_18": summarise([(r, b) for r, b in chat if r["in_frozen_18"]]),
        "gptj_credited": summarise([(r, b) for r, b, _ in gptj]),
        "gptj_beams": summarise([(r, b) for r, _, b in gptj]),
        "peers": {k: board.score_predictions(v, meas) for k, v in peers.items()},
    }


def report(rows: list[dict]) -> str:
    ev = evaluate(rows)
    h = ev["headline"]
    deletion = [stats.geometric_mean(v[1] for name, v in h["by_system"].items() if name != omitted)
                for omitted in h["by_system"]]

    def line(label, s):
        return (f"| {label} | {s['runs']} | {s['systems']} | {s['mean']:.2f}× | {s['min']:.2f} to {s['max']:.2f} | "
                f"{s['in_band']}/{s['runs']} | {s['system_mean']:.2f}× ({s['low']:.1f} to {s['high']:.1f}) |")

    out = [
        "# Gramly against every public MLPerf LLM power run", "",
        f"On {h['runs']} saturated whole-server runs across {h['systems']} systems, the estimate before fleet idle averaged "
        f"**{h['system_mean']:.2f} times** the measured energy per output token, weighting each system equally "
        f"(95% interval {h['low']:.1f} to {h['high']:.1f}). Weighting each run equally gives {h['mean']:.2f} times. "
        f"Single runs ranged from {h['min']:.2f} to {h['max']:.1f} times. "
        f"The reported energy range contained **{h['in_band']}/{h['runs']}** measurements.", "",
        "Every scored run is a busy eight-GPU NVIDIA server running TensorRT-LLM. "
        "On a [lightly loaded server](Light%20load%20validation.md) the error runs the other way.", "",
        "| Set | Runs | Systems | Mean ratio | Range | In band | System mean (95% interval) |",
        "|---|---:|---:|---:|---|---:|---|",
        line("**Chat models**", h), line("Same runs with fleet idle (sensitivity only)", ev["with_idle"]), line("Of which the frozen 18-run suite", ev["frozen_18"]),
        line("GPT-J, tokens as credited", ev["gptj_credited"]), line("GPT-J, counting four beams", ev["gptj_beams"]), "",
        "Except for the sensitivity row, ratios divide the midpoint before fleet idle (batch 64) by measured AC joules per output token. Means are geometric. "
        "The nominal t interval assumes independent system log means. Shared workloads and software limit transfer to other servers. "
        f"Leaving one system out at a time gives {min(deletion):.2f}× to {max(deletion):.2f}×. "
        f"The {len(ev['chat'])} runs use {len(set(b for _, b in ev['chat']))} distinct prediction triples. "
        "The benchmark supplies hardware and precision. Adding idle tests the allowance but cannot validate it on a busy run.", "",
        "## By system", "", "| System | Runs | Mean ratio |", "|---|---:|---:|",
        *(f"| {k} | {n} | {m:.2f}× |" for k, (n, m) in h["by_system"].items()), "",
        "Dell and NVIDIA ran the same GPU, model and power cap in v4.0, so their meters can be compared:", "",
        "| Mode | NVIDIA J/token | Dell J/token | Difference |", "|---|---:|---:|---:|",
    ]
    twin = {(r["submitter"], r["scenario"]): measured_j(r) for r, _ in ev["chat"]
            if r["version"] == "v4.0" and r["workload"] == "llama2-70b"}
    for mode in ("Offline", "Server"):
        a, b = twin["NVIDIA", mode], twin["Dell", mode]
        out.append(f"| {mode} | {a:.4f} | {b:.4f} | {b / a - 1:+.1%} |")
    out += [
        "", "## Other estimators on the same runs", "",
        "| Method | Typical error | Geometric bias | Within 2× | Worst |", "|---|---:|---:|---:|---:|",
        *(f"| {k} | {s['typical_error_x']:.2f}× | {s['geometric_bias']:.2f}× | {s['within_2x']}/{s['n']} | {s['worst_error_x']:.1f}× |"
          for k, s in sorted(ev["peers"].items(), key=lambda kv: kv[1]["typical_error_x"])), "",
        f"The loaded-server forecast uses {ev['references']} reference speeds and excludes every vendor that supplied a metered run. "
        "Dell now supplies two, so its reference speeds are removed here. The frozen 18-run suite and the shipped server profiles keep them.", "",
        "## Chat model runs", "",
        "| Round | System | Workload | Mode | AC W | Output tokens/s | J/token | Default low / mid / high | Ratio | In 18 |",
        "|---|---|---|---|---:|---:|---:|---|---:|---|",
    ]
    for r, b in ev["chat"]:
        out.append(f"| {r['version']} | {r['system']} | {r['workload']} | [{r['scenario']}]({r['source']}) | {r['mean_w']:,.0f} | "
                   f"{r['output_tokens_s']:,.0f} | {measured_j(r):.4f} | {b[0]:.3f} / {b[1]:.3f} / {b[2]:.3f} | "
                   f"{b[1] / measured_j(r):.2f}× | {'yes' if r['in_frozen_18'] else 'new'} |")
    out += [
        "", "The Lenovo Server run at the 99.9% accuracy target is a separate run from the 99% one, with its own meter log. "
        "`scripts/refresh_mlperf.py` treats the two as duplicates, so `data/mlperf_power.json` omits it.", "",
        "## GPT-J runs, kept apart", "",
        "MLPerf GPT-J generates [four beams](https://raw.githubusercontent.com/mlcommons/inference/v4.1/language/gpt-j/backend_PyTorch.py) "
        "and credits one. The default ignores beams, so its high bias and the missing beams cancel. "
        "**Do not cite these runs as evidence that the default is accurate.** "
        f"Tokens are LoadGen's fixed {GPTJ_TOKENS} per sample, not observed counts. We assume {GPTJ_PROMPT} input tokens.", "",
        "| Round | System | Mode | AC W | J/credited token | Ratio | Ratio with beams |", "|---|---|---|---:|---:|---:|---:|",
    ]
    for r, b, bb in ev["gptj"]:
        m = measured_j(r)
        out.append(f"| {r['version']} | {r['system']} | [{r['scenario']}]({r['source']}) | {r['mean_w']:,.0f} | {m:.4f} | {b[1] / m:.2f}× | {bb[1] / m:.2f}× |")
    out += ["", "Two desktop runs have no GPU profile and are not scored:", "",
            "| System | Mode | Batch | AC W | J/credited token |", "|---|---|---:|---:|---:|"]
    for r in rows:
        if r["gpu"] == "rtx_4090":
            out.append(f"| {r['system']} | [{r['scenario']}]({r['source']}) | {r['configured_batch']} | {r['mean_w']:,.0f} | {measured_j(r):.3f} |")
    out += [
        "", "## Limits", "",
        "- Power is the mean of the total AC channel inside the LoadGen power window. Rounds 3.1 and the desktop runs log no per-supply channels, so the channel-sum check does not apply to them.",
        "- H100 PCIe and H100 NVL use the H100 profile as a proxy.",
        "- Prompt lengths and active batch are not in the logs. Token shapes follow `scripts/serving_candidate.py`. "
        "Real requests are often shaped differently: see [request patterns](Request%20patterns.md).",
        "- With this few systems the interval is a rough guide. More runs on the same servers would not narrow it.",
        "- MLPerf rounds 6.0 and 6.1 contain no LLM power results.", "",
        "The [run data](../data/mlperf_power_runs.json) pins each source commit and log hash (Apache-2.0, MLCommons). "
        "Run `python3 scripts/validate_mlperf_power.py --logs DIR --download --check` to recompute it from the raw logs.",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--download", action="store_true")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.download and args.logs is None:
        ap.error("--download requires --logs")
    rows = load()
    if args.logs:
        args.logs.mkdir(exist_ok=True, parents=True)
        fresh = recompute(args.logs, args.download, rows)
        if fresh != rows:
            changed = [r["id"] for r, f in zip(rows, fresh, strict=True) if r != f]
            print("Raw logs differ from the pinned data: " + ", ".join(changed), file=sys.stderr)
            return 1
    text = report(rows)
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("MLPerf power validation report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
