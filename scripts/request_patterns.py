"""How do real requests differ from the calculator's starting request, and how uneven is demand?

    python3 scripts/request_patterns.py --check        # report matches the data and the current estimator
    python3 scripts/request_patterns.py --write        # rebuild the report
    python3 scripts/request_patterns.py --import DIR   # rebuild the data from the downloads listed in TRACES

The traces hold token counts and times only. They contain no energy readings, so they cannot test the estimate.
Two sets of GPU readings already in data/ can: SweetSpot (a busy H100, a grid of lengths) and StepSplit (eight
requests at a time, taken from these traces). Both have been seen before, so nothing here is fitted to them.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import validate_mlperf_power as mlperf  # noqa: E402
from scripts import validate_stepsplit as stepsplit  # noqa: E402
from scripts import validate_sweetspot as sweetspot  # noqa: E402
from scripts.serving_candidate import WORK  # noqa: E402

DATA = ROOT / "data/request_patterns.json"
REPORT = ROOT / "reports/Request patterns.md"
AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
TRACES = {
    "azure_code": ("Azure coding service, May 2024", AZURE + "AzureLLMInferenceTrace_code_1week.csv"),
    "azure_chat": ("Azure chat service, May 2024", AZURE + "AzureLLMInferenceTrace_conv_1week.csv"),
    "burstgpt": ("BurstGPT, a university service, 2 months", "https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv"),
}
START = (1500, 500)   # input and output tokens the calculator opens with
MODEL = "meta-llama/llama-3.3-70b-instruct"


def parse(line: str) -> tuple[int, int, int]:
    """Hour since the start of the month (Azure, UTC) or of the trace (BurstGPT), input tokens, output tokens."""
    c = line.rstrip().split(",")
    if "-" in c[0]:
        return int(c[0][8:10]) * 24 + int(c[0][11:13]), int(c[1]), int(c[2])
    return int(float(c[0])) // 3600, int(c[2]), int(c[3])


def summarise(path: Path) -> dict:
    hours: Counter = Counter()
    tokens_in, tokens_out, failed = array("l"), array("l"), 0
    with path.open(encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            hour, i, o = parse(line)
            if o <= 0:
                failed += 1
                continue
            hours[hour] += 1
            tokens_in.append(i)
            tokens_out.append(o)
    full = sorted(hours[h] for h in range(min(hours) + 1, max(hours)))   # drop the part hours at each end

    def cuts(values) -> list[int]:
        v = sorted(values)
        return [v[int(p * (len(v) - 1))] for p in (0.1, 0.5, 0.9)]

    n = len(tokens_in)
    return {"requests": n, "without_output": failed, "hours": len(full),
            "input_p10_p50_p90": cuts(tokens_in), "output_p10_p50_p90": cuts(tokens_out),
            "input_mean": round(sum(tokens_in) / n), "output_mean": round(sum(tokens_out) / n),
            "hourly_requests": {"mean": round(sum(full) / len(full)), "peak": full[-1]}}


def import_data(folder: Path) -> dict:
    paths = [folder / url.rsplit("/", 1)[1] for _, url in TRACES.values()]
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(summarise, paths))
    return {"_meta": {"description": "Token counts and hourly demand in public request traces. No energy readings.", "fetched": "2026-12-25",
                      "licence": "CC BY 4.0", "sources": {k: url for k, (_, url) in TRACES.items()}},
            "traces": dict(zip(TRACES, found, strict=True))}


def energy(tokens_in: int, tokens_out: int) -> tuple[float, float]:
    """Default energy (Wh) and the share of it spent reading the input."""
    fp = tc.footprint({"model": MODEL, "provider_name": "DeepInfra", "native_tokens_prompt": tokens_in,
                       "native_tokens_completion": tokens_out}, offline=True)
    return fp.energy_wh, (fp.prefill_wh or 0.0) / fp.energy_wh


def reading(rows: list[list[float]], tokens_in: int, tokens_out: int) -> float:
    """Measured GPU joules per request, interpolated on log scales between the lengths that were run."""
    grid = {(i, o): math.log(j * o) for i, o, j, _ in rows}

    def place(tokens: int) -> tuple[int, int, float]:
        if not sweetspot.LENGTHS[0] <= tokens <= sweetspot.LENGTHS[-1]:
            raise ValueError(f"{tokens} tokens is outside the lengths that were run")
        low, high = next(p for p in zip(sweetspot.LENGTHS, sweetspot.LENGTHS[1:]) if tokens <= p[1])
        return low, high, math.log(tokens / low) / math.log(high / low)

    (a, b, t), (c, d, u) = place(tokens_in), place(tokens_out)
    return math.exp((1 - t) * ((1 - u) * grid[a, c] + u * grid[a, d]) + t * ((1 - u) * grid[b, c] + u * grid[b, d]))


def busy_ratios(tokens_in: int, tokens_out: int, batch: int | None = None) -> dict[str, float]:
    """Estimate over reading for each SweetSpot model at one request size."""
    models = json.loads(sweetspot.READINGS.read_text(encoding="utf-8"))["models"]
    return {m: sweetspot.predict(*sweetspot.MODELS[m], tokens_in, tokens_out, batch=batch)[1] * tokens_out / reading(rows, tokens_in, tokens_out)
            for m, rows in models.items()}


def small_group_ratio(trace: str, regime: str) -> float:
    """Median estimate over reading for StepSplit's groups of eight requests, at a batch of eight."""
    return stats.median(sum(stepsplit.local_dense_j(g["requests"], stepsplit.N)) / g["subset_busy_energy_j"][-1]
                        for g in stepsplit.load()["groups"] if (g["trace"], g["regime"]) == (trace, regime))


def error_section(traces: dict) -> list[str]:
    """Does the error found on MLPerf servers carry over to request sizes like these?"""
    shape = WORK["llama2-70b"]
    floor = sweetspot.LENGTHS[0]
    sizes = {"MLPerf Llama 2 70B, as we assume it": (shape.prompt, shape.output),
             **{TRACES[k][0]: (v["input_mean"], max(floor, v["output_mean"])) for k, v in traces.items()}}
    big = [m for m, (_, size) in sweetspot.MODELS.items() if size >= 7]
    found = {k: (busy_ratios(*s), busy_ratios(*s, batch=sweetspot.REQUESTS)) for k, s in sizes.items()}
    base = next(iter(found.values()))[0]
    real = [k for k in found if k in {t[0] for t in TRACES.values()}]
    average = {k: sweetspot.average([d[m] for m in big]) for k, (d, _) in found.items()}
    dense = {k: sweetspot.average([d[m] for m in big]) for k, (_, d) in found.items()}
    dense_shift = max(dense[k] for k in real) / dense[next(iter(found))]
    shift = {k: [found[k][0][m] / base[m] for m in big] for k in real}
    every = [x for v in shift.values() for x in v]
    code = TRACES["azure_code"][0]
    runs = [x for x in mlperf.load() if x["workload"] in WORK]
    main = sum(WORK[x["workload"]].prompt == shape.prompt and WORK[x["workload"]].output == shape.output for x in runs)
    near, near_shape = [mlperf.band(x)[1] / mlperf.measured_j(x) for x in runs if x["workload"] == "llama3.1-8b"], WORK["llama3.1-8b"]
    eight = {k: [small_group_ratio(t, r) for r in stepsplit.REGIMES]
             for k, t in (("Azure coding", "azure_code"), ("Azure chat", "azure_conv"), ("BurstGPT", "burstgpt_conv"))}
    return [
        "## Does our error change at these sizes?", "",
        f"Our [busy-server test](MLPerf%20power%20validation.md) has {len(runs)} runs. In {main} of them we take requests to be {shape.prompt} tokens in and {shape.output} out. "
        f"Only {len(near)} are close to a trace average: Llama 3.1 8B on one server, at about {near_shape.prompt} in and {near_shape.output} out, near BurstGPT. "
        f"There the default is {min(near):.1f} to {max(near):.1f} times the meter. The model and GPU differ from the other runs too, so that does not isolate request size. "
        "GPU readings do, for small models.", "",
        f"**On a busy GPU the error changes little.** For five models of 7B to 9B on one H100, the default averages {average[next(iter(found))]:.2f} times the reading at the MLPerf size "
        f"and {min(average[k] for k in real):.2f} to {max(average[k] for k in real):.2f} times at the average size in each trace. "
        f"For a single model, the ratio changed by a factor of {min(every):.2f} to {max(every):.2f}. "
        f"If the estimate assumes 1,000 requests at once, closer to how that test ran, the average rises by up to {dense_shift:.2f} times. "
        "Both are small next to the 3.8 times in the busy-server test.", "",
        "| Average request | Tokens in / out | Estimate over reading, 7B and over (range) | All 13 models | 7B and over, assuming 1,000 at once |", "|---|---:|---:|---:|---:|",
        *(f"| {k} | {sizes[k][0]:,} / {sizes[k][1]}{'*' if k == code else ''} | {average[k]:.2f}× ({min(d[m] for m in big):.2f} to {max(d[m] for m in big):.2f}) | "
          f"{sweetspot.average(list(d.values())):.2f}× | {dense[k]:.2f}× |" for k, (d, _) in found.items()), "",
        f"\\* The real average is {traces['azure_code']['output_mean']} tokens out. {floor} is the shortest reply that was measured.", "",
        "**With few requests at once it moves a lot.** StepSplit ran eight real requests at a time from the same three sources on an H100 with a 7.6B model. "
        "Compare the rows with each other, not with the table above: these readings leave out idle power, and the estimate assumes eight at once.", "",
        "| Requests from | Estimate over reading, started together | Arriving over time |", "|---|---:|---:|",
        *(f"| {k} | {a:.2f}× | {b:.2f}× |" for k, (a, b) in eight.items()), "",
        "So request size alone does not explain why the default reads high on busy servers, and we have no reason here to change it. "
        "We still can't say what the whole-server error is at Azure's sizes, or for large models at any of them.", ""]


def report(data: dict) -> str:
    t = data["traces"]
    base, _ = energy(*START)
    rows = {k: (v["input_p10_p50_p90"][1], v["output_p10_p50_p90"][1]) for k, v in t.items()}
    est = {k: energy(*r) for k, r in rows.items()}
    mean = {k: v["hourly_requests"]["mean"] / v["hourly_requests"]["peak"] for k, v in t.items()}
    return "\n".join([
        "# What do real requests look like?", "",
        "*Generated by `scripts/request_patterns.py --write` from [`data/request_patterns.json`](../data/request_patterns.json).*", "",
        f"The calculator opens with {START[0]:,} input tokens and {START[1]} output tokens. We compared that with {sum(v['requests'] for v in t.values()) / 1e6:.0f} million "
        "requests in three public traces. **The traces contain no energy readings.** Further down we use GPU readings from two other datasets.", "",
        f"- **Real replies are much shorter.** The median reply is {min(r[1] for r in rows.values())} to {max(r[1] for r in rows.values())} tokens, not {START[1]}. "
        f"At those sizes our estimate for one model (Llama 3.3 70B) is {min(e[0] for e in est.values()) / base:.0%} to {max(e[0] for e in est.values()) / base:.0%} of the calculator's starting figure.",
        f"- **Reading the input matters more than in our starting request.** It is {min(e[1] for e in est.values()):.0%} to {max(e[1] for e in est.values()):.0%} of the estimated energy at those sizes, "
        f"against {energy(*START)[1]:.0%} for the starting request.",
        f"- **Demand is uneven.** An average hour has {mean['azure_code']:.0%} (Azure coding) and {mean['azure_chat']:.0%} (Azure chat) of the peak hour's requests. "
        f"In BurstGPT it is {mean['burstgpt']:.0%}, because of a few large surges. Servers sized for the peak and left on would often be quiet.", "",
        "| Trace | Requests | Hours | Input tokens, median (10th to 90th percentile) | Output tokens, median (10th to 90th percentile) | Average hour over peak | Estimate against starting request |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {TRACES[k][0]} | {v['requests']:,} | {v['hours']:,} | {v['input_p10_p50_p90'][1]:,} ({v['input_p10_p50_p90'][0]:,} to {v['input_p10_p50_p90'][2]:,}) | "
          f"{v['output_p10_p50_p90'][1]} ({v['output_p10_p50_p90'][0]} to {v['output_p10_p50_p90'][2]}) | {mean[k]:.0%} | {est[k][0] / base:.0%} |" for k, v in t.items()), "",
        *error_section(t),
        "## What this can't tell you", "",
        "- We don't know how many servers ran, or whether they were switched off when quiet. So uneven demand does not tell us how busy each server was.",
        "- The traces are from 2023 and 2024. Agents and reasoning models may write much longer replies.",
        "- Azure does not name its models. BurstGPT records ChatGPT and GPT-4 at one university. The Azure times are UTC.",
        "- Requests with no output are left out. In BurstGPT these are failures.",
        "- The estimates assume a busy server and no cached input.",
        "- Averages stand in for each trace. That is fair if energy grows in a straight line with tokens, which is only roughly true.",
        "- The GPU readings were used in earlier checks, so this is not a fresh test. Sources: "
        "[SweetSpot](SweetSpot%20GPU%20validation.md) and [StepSplit](https://github.com/rocky-lq/LLM-Energy-Attribution).", ""])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--import", dest="folder", type=Path)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.folder:
        DATA.write_text(json.dumps(import_data(args.folder), indent=1) + "\n", encoding="utf-8")
    text = report(json.loads(DATA.read_text(encoding="utf-8")))
    if args.check:
        if REPORT.read_text(encoding="utf-8") != text:
            print("Request pattern report is stale", file=sys.stderr)
            return 1
        return 0
    REPORT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
