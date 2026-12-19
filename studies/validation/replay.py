"""Replay reported token counts under fixed MiniMax M2.5 / H200 FP8 scenarios."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import token_carbon as tc

TABLE = Path(__file__).resolve().parents[1] / "copilot/results/by_calls.csv"
MODEL = "minimax/minimax-m2.5"


def grouped(path=TABLE):
    """Balance each bin's counters across observed calls, preserving integer totals."""
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            n = int(row["observed_calls"])
            totals = [int(row[k]) for k in ("uncached", "cached", "output")]
            if n <= 0 or min(totals) < 0 or sum(totals[:2]) != int(row["prompt"]):
                raise ValueError("Invalid aggregate")
            parts = [divmod(value, n) for value in totals]
            edges = sorted({0, n, *(r for _, r in parts)})
            for start, end in zip(edges, edges[1:]):
                yield (
                    row["group"],
                    end - start,
                    tuple(q + (start < r) for q, r in parts),
                )
            yield row["group"], int(row["calls"]) - n, None


def calls(path):
    """Stream decompressed Copilot session records. Never emit IDs or text."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            for turn in json.loads(line)["turns"]:
                for call in turn["llm_calls"]:
                    tok = call.get("tokens") or {}
                    p, c, o = (tok.get(k) for k in ("prompt", "cached", "completion"))
                    if None in (p, c, o):
                        yield "individual", 1, None
                    elif not all(type(v) is int for v in (p, c, o)) or not (
                        0 <= c <= p and o >= 0
                    ):
                        raise ValueError("Invalid token counts")
                    else:
                        yield "individual", 1, (p - c, c, o)


def energy(uncached, cached, output, regime):
    context, _ = tc.model_context_profile(MODEL, 230, 10)
    seconds = tc._pred_duration_s(10, output, uncached, cached, 8, context)
    return tc.estimate_it_energy(
        MODEL,
        None,
        230,
        10,
        output,
        uncached,
        cached,
        seconds,
        8,
        "user",
        False,
        hardware="h200",
        serving_regime=regime,
    )["it_wh_mid"]


def replay(rows):
    bins = {}
    for group, weight, counts in rows:
        if weight < 0:
            raise ValueError("Invalid call weight")
        result = bins.setdefault(
            group,
            dict(
                observed=0,
                missing=0,
                prompt=0,
                cached=0,
                output=0,
                batched_Wh=0.0,
                interactive_Wh=0.0,
                cold_batched_Wh=0.0,
            ),
        )
        if counts is None:
            result["missing"] += weight
            continue
        u, c, o = counts
        result["observed"] += weight
        result["prompt"] += (u + c) * weight
        result["cached"] += c * weight
        result["output"] += o * weight
        result["batched_Wh"] += weight * energy(u, c, o, "single_node")
        result["interactive_Wh"] += weight * energy(u, c, o, "interactive")
        result["cold_batched_Wh"] += weight * energy(u + c, 0, o, "single_node")
    if not bins:
        raise ValueError("No calls")
    total = {k: sum(row[k] for row in bins.values()) for k in next(iter(bins.values()))}
    return dict(
        model=MODEL,
        hardware="H200 FP8",
        boundary="modelled IT, reported calls only",
        total=total,
        groups=bins,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sessions", nargs="*", type=Path, help="Copilot session JSONL or JSONL.gz"
    )
    paths = parser.parse_args().sessions
    data = replay((r for path in paths for r in calls(path)) if paths else grouped())
    data["source"] = "individual calls" if paths else "balanced aggregate approximation"
    print(json.dumps(data, indent=2, allow_nan=False))
