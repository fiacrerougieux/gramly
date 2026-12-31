"""Post hoc identifiability check for the GPT-J Server pair."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from scripts import validate_mlperf_power as ml
from scripts.validate_wall import timestamp
from studies.server_meter.reconcile import require

PERCENT = (500, 900, 950, 970, 990, 999)


def integrate(raw, start, end):
    """Two quadrature conventions, never an uncertainty interval."""
    points = [(timestamp(r[1]), float(r[3])) for r in csv.reader(raw.splitlines()) if r]
    require(
        start < end and points and points[0][0] <= start and points[-1][0] >= end,
        "unbracketed window",
    )
    left = right = gap = 0.0
    for (t, w), (u, v) in zip(points, points[1:]):
        require(t < u, "sample order")
        dt = (min(end, u) - max(start, t)).total_seconds()
        if dt <= 0:
            continue
        gap = max(gap, (u - t).total_seconds())
        require(
            gap <= 1.1 and all(math.isfinite(x) and x > 0 for x in (w, v)),
            "meter gap or value",
        )
        left += w * dt
        right += v * dt
    return left, right, gap


def witness(n, mean, anchors):
    """Spread remaining integer ns proportionally to slack between fixed ranks."""
    fixed = sorted(anchors.items())
    require(n > 1 and fixed[0][0] == 0 and fixed[-1][0] == n - 1, "bad endpoints")
    low = sum(anchors.values())
    slack = 0
    for (i, x), (j, y) in zip(fixed, fixed[1:]):
        require(0 < x <= y, "invalid ranks")
        low += (j - i - 1) * x
        slack += (j - i - 1) * (y - x)
    need = n * mean - low
    require(0 <= need <= slack, "inconsistent mean")
    values = [fixed[0][1]]
    used = 0
    for (i, x), (j, y) in zip(fixed, fixed[1:]):
        size = j - i - 1
        if size:
            extra = ((used + size * (y - x)) * need // max(slack, 1)) - (
                used * need // max(slack, 1)
            )
            used += size * (y - x)
            step, remainder = divmod(extra, size)
            values.extend([x + step] * (size - remainder) + [x + step + 1] * remainder)
        values.append(y)
    require(
        len(values) == n
        and sum(values) == mean * n
        and values == sorted(values)
        and all(values[i] == x for i, x in fixed),
        "witness mismatch",
    )
    return values


def smooth(n, mean, anchors):
    """Monotone, piecewise power interpolation with a common fitted exponent."""
    fixed = sorted(anchors.items())

    def curve(exponent):
        vals = [fixed[0][1]]
        for (i, x), (j, y) in zip(fixed, fixed[1:]):
            vals.extend(
                x + int((y - x) * (k / (j - i)) ** exponent) for k in range(1, j - i)
            )
            vals.append(y)
        return vals

    lo, hi = 0.0, 128.0
    for _ in range(60):
        mid = (lo + hi) / 2
        values = curve(mid)
        total = sum(values)
        if total // n == mean:
            require(
                len(values) == n
                and values == sorted(values)
                and all(values[k] == v for k, v in fixed),
                "bad curve",
            )
            return values
        if total > mean * n:
            lo = mid
        else:
            hi = mid
    raise ValueError("cannot fit reported integer mean")


def run(row, folder):
    texts = {}
    for f, h in row["sha256"].items():
        path = folder / row["id"] / f
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == h, "source digest")
        texts[f] = raw.decode()
    detail, summary, spl = (
        texts[f] for f in ("mlperf_log_detail.txt", "mlperf_log_summary.txt", "spl.txt")
    )
    check = ml.measure(detail, summary, spl, row)
    require(all(row[k] == v for k, v in check.items()), "manifest mismatch")
    d = {
        item["key"]: item["value"]
        for item in (json.loads(l[9:]) for l in detail.splitlines() if l.strip())
    }
    require(
        d["effective_samples_per_query"] == 1
        and d["result_validity"] == "VALID"
        and d["effective_target_qps"] == 150,
        "wrong run",
    )
    start, end = map(timestamp, (d["power_begin"], d["power_end"]))
    seconds = (end - start).total_seconds()
    e, other, gap = integrate(spl, start, end)
    n = d["result_query_count"]
    mean = d["result_mean_latency_ns"]
    ranks = {0: d["result_min_latency_ns"], n - 1: d["result_max_latency_ns"]}
    for p in PERCENT:
        ranks[n * p // 1000] = d[f"result_{p / 10:.2f}_percentile_latency_ns"]
    return dict(
        id=row["id"],
        source=row["source"],
        sha256=row["sha256"],
        queries=n,
        seconds=seconds,
        previous_J=e,
        next_J=other,
        max_gap_s=gap,
        previous_J_per_query=e / n,
        next_J_per_query=other / n,
        throughput_based_J_per_query=row["mean_w"] / row["samples_s"],
        latency_mean_ns=mean,
        latency_ranks_ns=ranks,
        implied_outstanding=n * mean / 1e9 / seconds,
        latency_budget_ns=d["effective_target_latency_ns"],
        over_budget=d["result_overlatency_query_count"],
    )


def allocate(record):
    n = record["queries"]
    mean = record["latency_mean_ns"]
    ranks = {int(k): v for k, v in record["latency_ranks_ns"].items()}
    e = record["previous_J"]
    accounts = {}
    for method in (witness, smooth):
        synthetic = method(n, mean, ranks)
        total = sum(synthetic)
        shares = [e * x / total for x in synthetic]
        require(math.isclose(math.fsum(shares), e, rel_tol=1e-12), "conservation")
        accounts[method.__name__] = shares
    return accounts


def scenarios(a, b, x, y, eps):
    require(len(x) == len(y) > 0 and 0 < a < b and 0 <= eps < 1, "invalid contrast")
    equal_strict = a * (1 + eps) < b * (1 - eps)
    results = {}
    for name, other in [("same_rank", y), ("opposite_rank", reversed(y))]:
        higher = lower = 0
        for u, v in zip(x, other):
            higher += u * (1 - eps) > v * (1 + eps)
            lower += u * (1 + eps) < v * (1 - eps)
        results[name] = dict(
            reversals=higher if equal_strict else 0,
            agreements=lower if equal_strict else 0,
            ties=len(x) - higher - lower if equal_strict else len(x),
            strict=higher + lower if equal_strict else 0,
        )
    return dict(relative_error=eps, equal_order_strict=equal_strict, examples=results)


INPUT = (
    Path(__file__).resolve().parents[2] / "research_notes/Query pairing/windows.json"
)


def audit(folder=None):
    rows = {
        r["submitter"]: r
        for r in ml.load()
        if r["version"] == "v4.0"
        and r["mlperf_model"] == "gptj-99.9"
        and r["scenario"] == "Server"
    }
    records = json.loads(INPUT.read_text())
    for record, maker in zip(records, ("Dell", "NVIDIA"), strict=True):
        row = rows[maker]
        require(
            all(record[k] == row[k] for k in ("id", "source", "sha256")),
            "source changed",
        )
        if folder is not None:
            raw = run(row, folder)
            require(json.loads(json.dumps(raw)) == record, "window extraction changed")
    a, b = records
    x, y = map(allocate, records)
    u, v = a["previous_J_per_query"], b["previous_J_per_query"]
    return dict(
        empirical_reversal_rate=None,
        eligible_measured_pairs=0,
        decision="abstain",
        runs=[a, b],
        equal_share_overlap_threshold=(v - u) / (v + u),
        synthetic_only={
            method: [
                scenarios(u, v, x[method], y[method], t) for t in (0, 0.01, 0.025, 0.05)
            ]
            for method in x
        },
    )


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]) if len(sys.argv) > 1 else None),
            indent=2,
            allow_nan=False,
        )
    )
