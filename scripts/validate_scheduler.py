#!/usr/bin/env python3
"""Offline StepSplit H100 experiment. Supply the original stepsplit/data directory.

Fit on static calibration runs only. Estimate busy GPU joules after a run from
scheduler counts, without using target power, timestamps or measured throughput.
This is a group estimate for Qwen2.5-7B on one H100, outside the production model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import linear_regression, mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_stepsplit import COMMIT, GROUPS_PER_TRACE, N, TRACES, load  # noqa: E402

CALIBRATION_SHA = "a6ce49e58d3f03fd6e9d1e31ffc8c7a5119bae2abb89e1fcb6a8d3e28b52b98a"
DEVICE = "h100_qwen2.5-7b"


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}. Expected StepSplit {COMMIT}")
    return data


def calibration_energy(rows):
    """Match StepSplit core/busy.py for the static, single-prefill calibration grid."""
    # All rows have one prefill step followed by zero or at least three decodes.
    medians = []
    for r in rows:
        steps = r["steps"]
        expected = [sum(r["p"])] + [r["m"]] * (r["d"][0] - 1)
        if len(steps) in (2, 3) or [s[-1] for s in steps] != expected:
            raise ValueError("Unexpected calibration schedule")
        medians.append(median(s[1] for s in steps[1:]) if len(steps) > 1 else None)
    # The study estimates this timing correction once for the whole log.
    tau = median(
        (r["steps"][0][1] - med) / sum(r["p"])
        for r, med in zip(rows, medians)
        if med is not None and sum(r["p"]) >= 512
    )
    for r, med in zip(rows, medians):
        steps = r["steps"]
        ms = steps[0][1]
        if med is not None:
            expected = med + tau * sum(r["p"])
            if ms > 3 * expected and ms - expected > 100:
                ms = expected
            ms += sum(med if s[1] > 3 * med else s[1] for s in steps[1:])
        gap = r["duration_s"] - ms / 1000
        energy = r["energy_j"] - gap * r["idle_w"]
        if gap < 0 or not math.isfinite(energy) or energy <= 0:
            raise ValueError("Invalid busy energy")
        yield energy


@dataclass(frozen=True)
class Model:
    prompt_j: float
    step_j: float
    decode_token_j: float

    def predict(self, prompt_tokens, decode_tokens, decode_steps):
        """First generated tokens are included in prefill. Controls may use fractional steps."""
        if not (
            math.isfinite(prompt_tokens)
            and prompt_tokens > 0
            and math.isfinite(decode_tokens)
            and math.isfinite(decode_steps)
            and 0 <= decode_steps <= decode_tokens <= N * decode_steps
        ):
            raise ValueError("Counts outside the one to eight decoder range")
        return (
            self.prompt_j * prompt_tokens
            + self.step_j * decode_steps
            + self.decode_token_j * decode_tokens
        )


def fit(rows):
    """Subtract the matched first-token run before estimating decode cost."""
    first, longer = {}, []
    for r, joules in zip(rows, calibration_energy(rows), strict=True):
        m = r["m"]
        if m > N:
            continue
        key = (m, sum(r["p"]), r["rep"])
        if r["d"][0] == 1:
            first[key] = joules
        else:
            longer.append((key, r["d"][0] - 1, joules))
    prompt = median(j / key[1] for key, j in first.items())
    slope, intercept = linear_regression(
        [key[0] for key, _, _ in longer],
        [(j - first[key]) / steps for key, steps, j in longer],
    )
    if not all(math.isfinite(x) and x >= 0 for x in (prompt, slope, intercept)):
        raise ValueError("Calibration failed to identify nonnegative costs")
    return Model(prompt, intercept, slope)


def counts(run, requests):
    """Reconcile each request against the bit masks, including mixed steps."""
    n = len(requests)
    prompts, decodes = [0] * n, [0] * n
    decode_steps = 0
    if run["members"] != list(range(n)) or not 1 <= n <= N:
        raise ValueError("Expected the full group in request order")
    for i, (_, _, mask, scheduled) in enumerate(run["steps"]):
        if not 0 < mask < 1 << n:
            raise ValueError("Invalid scheduler mask")
        chunks = run["prefill"].get(str(i), {})
        if any(not mask & (1 << int(k)) or v <= 0 for k, v in chunks.items()):
            raise ValueError("Invalid prefill membership")
        active = 0
        for k in range(n):
            if not mask & (1 << k):
                continue
            if str(k) in chunks:
                prompts[k] += chunks[str(k)]
            else:
                decodes[k] += 1
                active += 1
        if active + sum(chunks.values()) != scheduled:
            raise ValueError("Scheduled token mismatch")
        decode_steps += int(active > 0)
    if prompts != [x[0] for x in requests] or decodes != [x[1] - 1 for x in requests]:
        raise ValueError("Request totals disagree with the scheduler")
    return sum(prompts), sum(decodes), decode_steps


def score(groups, method):
    logs = [math.log(g["predicted_j"][method] / g["measured_j"]) for g in groups]
    return dict(
        factor=math.exp(mean(map(abs, logs))),
        geometric_ratio=math.exp(mean(logs)),
        under=sum(x < 0 for x in logs),
        groups=len(logs),
    )


def evaluate(root):
    snapshot = load()
    if snapshot["_meta"]["commit"] != COMMIT:
        raise ValueError("Incompatible StepSplit snapshot")
    raw = verified(root / "calibration" / f"{DEVICE}.jsonl", CALIBRATION_SHA)
    rows = [json.loads(line) for line in raw.splitlines()]
    model = fit(rows)
    groups = []
    for g in snapshot["groups"]:
        if g["regime"] != "continuous":
            continue
        name = f"{g['trace']}_g{g['group']:02d}"
        path = f"continuous/{name}.json"
        data = verified(
            root / "groups" / DEVICE / path, snapshot["_meta"]["upstream_sha256"][path]
        )
        record = json.loads(data)
        prompt, tokens, steps = counts(record["full_run"], g["requests"])
        measured = g["subset_busy_energy_j"][-1]
        if record["subset_busy_energy_j"][str(2**N - 1)] != measured:
            raise ValueError("Full-group energy differs from snapshot")
        groups.append(
            dict(
                name=name,
                trace=g["trace"],
                prompt_tokens=prompt,
                decode_tokens=tokens,
                decode_steps=steps,
                measured_j=measured,
            )
        )
    expected = {f"{t}_g{i:02d}" for t in TRACES for i in range(GROUPS_PER_TRACE)}
    if len(groups) != len(expected) or {g["name"] for g in groups} != expected:
        raise ValueError("Incomplete StepSplit groups")
    for g in groups:
        # A stronger control uses aggregate decoder occupancy from the other traces only.
        others = [r for r in groups if r["trace"] != g["trace"]]
        occupancy = sum(r["decode_tokens"] for r in others) / sum(
            r["decode_steps"] for r in others
        )
        tokens = g["decode_tokens"]
        controls = {f"fixed_{k}": tokens / k for k in (1, 2, N)}
        controls["other_traces"] = tokens / occupancy
        controls["scheduler"] = g["decode_steps"]
        g["predicted_j"] = {
            k: model.predict(g["prompt_tokens"], tokens, s) for k, s in controls.items()
        }
    scores = {}
    for trace in ("all", *TRACES):
        subset = [g for g in groups if trace == "all" or g["trace"] == trace]
        scores[trace] = {k: score(subset, k) for k in groups[0]["predicted_j"]}
    return dict(
        commit=COMMIT,
        calibration_sha256=CALIBRATION_SHA,
        fitted_runs=sum(r["m"] <= N for r in rows),
        coefficients=asdict(model),
        scores=scores,
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate(args.data_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(
            "StepSplit H100 busy GPU energy, equal weight per group. Error factor (1 is exact)"
        )
        print("Trace".ljust(18), *(k.rjust(13) for k in result["scores"]["all"]))
        for trace, scores in result["scores"].items():
            print(trace.ljust(18), *(f"{v['factor']:13.3f}" for v in scores.values()))


if __name__ == "__main__":
    main()
