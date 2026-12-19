"""Offline, streaming analysis of the Microsoft GitHub Copilot agent release."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import file_digest, sha256
from io import BytesIO
import gzip
import json
from math import ceil
from .validate import evaluate
from pathlib import Path
import tarfile

try:
    from orjson import loads
except ImportError:
    from json import loads

ROOT = Path(__file__).parent
CARD = dict(sessions=301026, turns=1189581, calls=9310255, models=37)
BINS = ["1", "2-5", "6-10", "11-20", "21-39", "40", "41-100", "101+"]
PCTS = [10, 25, 50, 75, 90, 95, 99]


@dataclass(slots=True)
class Row:
    day: str
    turns: int
    calls: int = 0
    observed: int = 0
    prompt: int = 0
    cached: int = 0
    output: int = 0
    unsuccessful: int = 0

    @property
    def complete(self):
        return self.observed == self.calls and self.calls > 0

    @property
    def group(self):
        return (
            next(
                (
                    label
                    for lim, label in zip((1, 5, 10, 20, 39, 40, 100), BINS)
                    if self.calls <= lim
                ),
                "101+",
            )
            if self.calls
            else "0"
        )


def scan(session, stats, hist, gaps, models):
    row = Row(session["date"], len(session["turns"]))
    prior = None
    for turn in session["turns"]:
        for call in turn["llm_calls"]:
            row.calls += 1
            result = call["result"]
            if result != "Success":
                row.unsuccessful += 1
            model = call.get("model")
            if model:
                models.add(model)
            stamp = call.get("timestamp")
            start = datetime.fromisoformat(stamp).timestamp() if stamp else None
            dur = call.get("duration_ms")
            prev = prior
            prior = (
                (start + dur / 1000, model)
                if start is not None and dur is not None and dur >= 0
                else None
            )
            tok = call.get("tokens") or {}
            p, c, o = (tok.get(k) for k in ("prompt", "cached", "completion"))
            for field, value in (("prompt", p), ("cached", c), ("completion", o)):
                if value is not None:
                    stats[field] += value
            if p is not None and c is not None and 0 <= c <= p:
                stats["paired_prompt"] += p
                stats["paired_cache"] += c
                stats["paired_calls"] += 1
            if None in (p, c, o):
                stats["missing_" + str(result)] += 1
                stats["missing_any"] += 1
                if any(v is not None for v in (p, c, o)):
                    stats["partial"] += 1
                continue
            if min(p, c, o) < 0 or c > p:
                stats["invalid"] += 1
                continue
            stats["observed_" + str(result)] += 1
            if p + o != tok.get("total"):
                stats["total_discrepancy"] += 1
            row.prompt += p
            row.cached += c
            row.output += o
            row.observed += 1
            hist["prompt"][p] += 1
            hist["output"][o] += 1
            hist["uncached"][p - c] += 1
            if p == 0:
                stats["zero_prompt"] += 1
                continue
            stats["positive_prompt"] += 1
            stats["any_cached"] += int(c > 0)
            stats["cache_ge_90"] += int(c * 10 >= 9 * p)
            hist["cached_per_10000"][10000 * c // p] += 1
            if row.calls == 1:
                group = "first"
            elif prev is None or start is None or not model or not prev[1]:
                group = "unknown"
            elif prev[1] != model:
                group = "changed model"
            else:
                dt = start - prev[0]
                group = (
                    "overlap"
                    if dt < 0
                    else "0-2 min"
                    if dt < 120
                    else "2-10 min"
                    if dt < 600
                    else "10-30 min"
                    if dt < 1800
                    else "30+ min"
                )
            g = gaps[group]
            g["calls"] += 1
            g["prompt"] += p
            g["cached"] += c
            g["zero_cache"] += int(c == 0)
    return row


def analyse_file(arg):
    path, expected = arg
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError("Digest mismatch " + path.name)
    print("Verified", path.name, flush=True)
    stats, hist, gaps, models = (
        Counter(),
        defaultdict(Counter),
        defaultdict(Counter),
        set(),
    )
    rows, ids = [], set()
    day = path.name[5:15]
    with tarfile.open(path, mode="r|gz", bufsize=1024 * 1024) as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".jsonl.gz"):
                continue
            stats["shards"] += 1
            with gzip.GzipFile(fileobj=BytesIO(tar.extractfile(member).read())) as f:
                for line in f:
                    session = loads(line)
                    ids.add(sha256(session["session_id"].encode()).digest())
                    row = scan(session, stats, hist, gaps, models)
                    if str(row.day) != day:
                        stats["different_day"] += 1
                    row.day = day
                    rows.append(row)
    print("Read", day, len(rows), "records", flush=True)
    return rows, ids, stats, hist, gaps, models


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    n = len(rows)
    calls = sum(r.calls for r in rows)
    observed = sum(r.observed for r in rows)
    prompt = sum(r.prompt for r in rows)
    cached = sum(r.cached for r in rows)
    output = sum(r.output for r in rows)
    return dict(
        sessions=n,
        turns=sum(r.turns for r in rows),
        calls=calls,
        observed_calls=observed,
        complete_sessions=sum(r.complete for r in rows),
        with_tokens=sum(r.observed > 0 for r in rows),
        positive_prompt_sessions=sum(r.prompt > 0 for r in rows),
        unsuccessful_calls=sum(r.unsuccessful for r in rows),
        prompt=prompt,
        cached=cached,
        uncached=prompt - cached,
        output=output,
        cache_share=ratio(cached, prompt),
    )


def distribution(counter):
    n = sum(counter.values())
    if not n:
        return {"n": 0}
    result = dict(n=n, mean=sum(x * y for x, y in counter.items()) / n)
    cum = 0
    q = iter(PCTS)
    target = next(q)
    for x, num in sorted(counter.items()):
        cum += num
        while cum * 100 >= target * n:
            result["p" + str(target)] = x
            target = next(q, None)
            if target is None:
                return result
    raise ValueError("Invalid histogram")


def per_session(rows, scope):
    for k in (
        "calls",
        "turns",
        "prompt",
        "cached",
        "uncached",
        "output",
        "cache_share",
    ):
        if k in ("calls", "turns"):
            vals = (getattr(r, k) for r in rows)
        elif k == "cache_share":
            vals = (r.cached / r.prompt for r in rows if r.prompt)
        elif k == "uncached":
            vals = (r.prompt - r.cached for r in rows if r.observed)
        else:
            vals = (getattr(r, k) for r in rows if r.observed)
        yield dict(scope=scope, metric=k, **distribution(Counter(vals)))


def table(path, data):
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for row in data for k in row))
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def combine(parts, out, full=True):
    all_rows, seen, models = [], set(), set()
    counts, hist, gaps = Counter(), defaultdict(Counter), defaultdict(Counter)
    days = []
    for rows, ids, stats, h, g, m in parts:
        seen.update(ids)
        models.update(m)
        all_rows.extend(rows)
        counts.update(stats)
        for key, val in h.items():
            hist[key].update(val)
        for key, val in g.items():
            gaps[key].update(val)
        days.append(dict(day=rows[0].day, **summarize(rows)))
    totals = summarize(all_rows)
    totals["models"] = len(models)
    totals["distinct_session_ids"] = len(seen)
    checks = {k: totals[k] == v for k, v in CARD.items()}
    for k, expected, digits in [
        ("prompt", 631.4, 1),
        ("cached", 540.95, 2),
        ("completion", 4.91, 2),
    ]:
        checks[k] = round(counts[k] / 1e9, digits) == expected
    if full and counts["different_day"]:
        raise ValueError("Unexpected date partition")
    if full and any(not checks[k] for k in ("sessions", "calls", "turns")):
        raise ValueError((checks, totals))
    assert (
        totals["calls"]
        == totals["observed_calls"] + counts["missing_any"] + counts["invalid"]
    )
    assert totals["observed_calls"] == sum(hist["prompt"].values())
    assert sum(g["prompt"] for g in gaps.values()) == totals["prompt"]
    complete = [r for r in all_rows if r.complete]
    forty = [r for r in complete if r.calls == 40]
    matched = [
        r
        for r in complete
        if r.calls == 40 and 600000 <= r.prompt <= 1000000 and 9000 <= r.output <= 15000
    ]
    cohorts = {
        "all": all_rows,
        "complete": complete,
        "complete_40_calls": forty,
        "matched": matched,
    }
    summary = dict(
        card_checks=checks,
        totals=totals,
        raw=dict(counts),
        cohorts={k: summarize(v) for k, v in cohorts.items() if k != "all"},
    )
    metrics = []
    for name, sub in cohorts.items():
        metrics.extend(per_session(sub, name))
    for k, vals in hist.items():
        metrics.append(dict(scope="call", metric=k, **distribution(vals)))
    qgroups = defaultdict(list)
    for r in all_rows:
        qgroups[r.group].append(r)
    by_calls = []
    for group in ["0"] + BINS:
        sub = qgroups[group]
        if sub:
            by_calls.append(
                dict(
                    group=group,
                    **summarize(sub),
                    session_median_cache=distribution(
                        Counter(r.cached / r.prompt for r in sub if r.prompt)
                    ).get("p50"),
                )
            )
    by_gap = [
        dict(group=k, **dict(v), cache_share=ratio(v["cached"], v["prompt"]))
        for k, v in sorted(gaps.items())
    ]
    for label, sub in [("all", all_rows), ("complete", complete)]:
        prompt = sorted((r.prompt for r in sub if r.observed), reverse=True)
        d = {"n": len(prompt)}
        for pc in [1, 10]:
            d["top_" + str(pc) + "pct_share"] = ratio(
                sum(prompt[: ceil(len(prompt) * pc / 100)]), sum(prompt)
            )
        for key, threshold in [
            ("prompt", 800000),
            ("output", 12000),
            ("calls", 40),
            ("turns", 40),
        ]:
            vals = [
                getattr(r, key) for r in sub if key in ("calls", "turns") or r.observed
            ]
            d[key + "_at_or_below"] = ratio(
                sum(v <= threshold for v in vals), len(vals)
            )
        for pct in [50, 90]:
            d["at_least_" + str(pct) + "pct_cached"] = ratio(
                sum(r.prompt > 0 and r.cached * 100 >= pct * r.prompt for r in sub),
                sum(r.prompt > 0 for r in sub),
            )
        summary["comparison_" + label] = d
    out.mkdir(exist_ok=True)
    scores = evaluate(all_rows)
    if scores:
        table(out / "holdout.csv", scores)
    table(out / "distributions.csv", metrics)
    table(out / "by_calls.csv", by_calls)
    table(out / "by_day.csv", days)
    table(out / "by_gap.csv", by_gap)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    inputs = [
        (args.archives / f, h)
        for h, f in (
            line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    ]
    if len(inputs) != 7:
        raise ValueError("Expected seven days")
    with ProcessPoolExecutor(args.workers) as pool:
        combine(pool.map(analyse_file, inputs), args.out)
