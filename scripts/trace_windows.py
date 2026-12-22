"""Derive Phase H alignment bounds from public LLM Power Trace Explorer JSON bundles."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "research_notes/Closed model sizing/trace_windows.json"
SOURCE = "https://systems-power-review.github.io/AI-power-trace-explorer/"


def bounds(samples, duration):
    """Exact sliding-window extrema under a left-held power reconstruction."""
    points = [(x["time_relative_s"], x["power_w"]) for x in samples]
    end = points[-1][0]
    if not 0 < duration <= end or points[0][0] != 0:
        raise ValueError("Invalid window")
    starts = {0, end - duration}
    for t, _ in points:
        for s in (t, t - duration):
            if 0 <= s <= end - duration:
                starts.add(s)

    def energy(s):
        return sum(
            max(0, min(s + duration, u) - max(s, t)) * p
            for (t, p), (u, _) in zip(points, points[1:])
        )

    values = list(map(energy, starts))
    return min(values), max(values)


def derive(record, model="Qwen/Qwen3-30B-A3B", *, require_match=True):
    r = record["run"]
    if not (
        r["model"] == model
        and r["gpu_type"] == "A100"
        and r["gpu_count"] == 1
        and r["precision"] == "BF16"
        and r["model_weight_quantization"] == "None"
        and r["kv_cache_quantization"] == "auto"
        and r["arrival_pattern"] == "closed"
        and r["concurrency"] == 32
        and r["quality_status"] == "PASS_MAIN"
    ):
        return None
    bins = record["inference_timeline"]
    duration = bins[-1]["time_relative_s"] + bins[-1]["window_s"]
    count = sum(x["requests_arrived"] for x in bins)
    if (require_match and count != r["requests_arrived_derived"]) or any(
        x["mean_output_tokens"] != 512 for x in bins if x["requests_arrived"]
    ):
        raise ValueError("Unexpected request timeline")
    prompt = sum(x["mean_prompt_tokens"] * x["requests_arrived"] for x in bins) / count
    low, high = bounds(record["samples"], duration)
    return dict(
        run=r["run_id"],
        prompt=round(prompt),
        duration_s=duration,
        arrivals=count,
        low_j_per_output=round(low / (count * 512), 7),
        high_j_per_output=round(high / (count * 512), 7),
    )


def extract(paths):
    rows = {}
    for path in paths:
        for key, record in json.loads(path.read_bytes()).items():
            row = derive(record)
            if row:
                row["record_sha256"] = hashlib.sha256(
                    json.dumps(record, sort_keys=True).encode()
                ).hexdigest()
                rows[key] = row
    if len(rows) != 3:
        raise ValueError(
            "Expected the three matched BF16 records from both inference bundles"
        )
    return dict(
        source=SOURCE,
        accessed="2026-12-22",
        credit="LLM Power Trace Explorer, systems-power-review",
        license="CC BY 4.0",
        changes="Derived prompt means and energy bounds from display samples and arrival bins",
        rows=[rows[k] for k in sorted(rows)],
    )


if __name__ == "__main__":
    DEST.write_text(
        json.dumps(extract(map(Path, sys.argv[1:])), indent=2) + "\n", encoding="utf-8"
    )
