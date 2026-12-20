"""Offline Kestrel transfer benchmark. Run from the external data directory."""

import csv
import hashlib
import json
from collections import defaultdict
from math import exp, log, isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path.cwd()
RESEARCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RESEARCH))
from scripts.load_candidate import rate_at_limit

PINS = {
    "finite.csv": "9451030d7eb7917052a768b23f0718a1fef189b62dcc8fbb1a8931bd85900e04",
    "reports/Load validation.json": "c3883b4b1656edab46f90265edda1f64ba25d02dd8058cd2bdfb8f23fde09bba",
    "scripts/load_candidate.py": "9eb1d3c768678d22362dcb5c2b6f5b73784772a3907a81966fb361269935eb29",
}


def load():
    for name, expected in PINS.items():
        path = (ROOT if name == "finite.csv" else RESEARCH) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed input: {name}")
    frozen = json.loads((RESEARCH / "reports/Load validation.json").read_text())
    assert (
        frozen["sha256"]["scripts/load_candidate.py"]
        == PINS["scripts/load_candidate.py"]
    )
    panels = defaultdict(dict)
    ids = set()
    with (ROOT / "finite.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["workload"], int(r["limit"]), int(r["seed"]), int(r["rep"]))
            rate = int(r["request_rate"])
            assert r["quality"] == "True" and int(r["completed"]) == 1000
            assert r["id"] not in ids and rate not in panels[key]
            ids.add(r["id"])
            fields = (
                "total_input_tokens",
                "total_output_tokens",
                "output_throughput",
                "peak_running",
                "component_W",
                "extra_s",
                "component_J_per_output",
                "window_s",
                "max_concurrent_requests",
            )
            x = {k: float(r[k]) for k in fields}
            assert all(isfinite(v) and v > 0 for v in x.values())
            assert isclose(
                x["component_W"] * x["window_s"] / x["total_output_tokens"],
                x["component_J_per_output"],
            )
            panels[key][rate] = dict(id=r["id"], **x)
    assert len(ids) == 1024 and len(panels) == 54
    return panels, frozen["knee"]


def forecast(anchor, base, rate, donors, knee, proxy):
    """Only the opposite workload and the calibration row are visible here."""
    t = anchor["output_throughput"]
    matched = [p for p in donors if rate in p and base in p]

    def ratios(field):
        return median(p[rate][field] / p[base][field] for p in matched)

    b0, b1 = [median(p[q][proxy] for p in matched) for q in (base, rate)]
    return (
        {
            "Fixed": t,
            "Linear arrivals": t * rate / base,
            "Linear concurrency": t * b1 / b0,
            "Frozen saturation": rate_at_limit(t, b1, knee, anchor_limit=b0),
            "Empirical gain": t * ratios("output_throughput"),
        },
        len(matched),
        t * (1 + knee / b0),
    )


def predict(panels, knee, base=10, proxy="peak_running"):
    output = []
    for (work, limit, seed, rep), panel in panels.items():
        anchor = panel[base]
        donors = [p for (w, l, _, _), p in panels.items() if w != work and l == limit]
        for rate, row in sorted(panel.items()):
            if rate <= base:
                continue
            assert anchor["total_input_tokens"] == row["total_input_tokens"]
            preds, n, ceiling = forecast(anchor, base, rate, donors, knee, proxy)
            # Diagnostic only, requires telemetry observed on the scored window.
            preds["Observed saturation"] = rate_at_limit(
                anchor["output_throughput"],
                row[proxy],
                knee,
                anchor_limit=anchor[proxy],
            )
            for method, t in preds.items():
                # Same wrapper and constant component watts for every method.
                energy = anchor["component_W"] * (
                    1 / t + anchor["extra_s"] / anchor["total_output_tokens"]
                )
                if method == "Fixed":
                    assert isclose(energy, anchor["component_J_per_output"])
                output.append(
                    dict(
                        workload=work,
                        limit=limit,
                        seed=seed,
                        rep=rep,
                        anchor=anchor["id"],
                        id=row["id"],
                        rps=rate,
                        donors=n,
                        saturation_ceiling_tps=ceiling,
                        method=method,
                        actual_tps=row["output_throughput"],
                        predicted_tps=t,
                        actual_J=row["component_J_per_output"],
                        predicted_J=energy,
                    )
                )
    return output


def scores(rows):
    groups = defaultdict(list)
    for r in rows:
        for scope in ["all", r["workload"], f"limit {r['limit']}", f"rate {r['rps']}"]:
            groups[scope, r["method"]].append(r)
    results = []
    for (scope, name), group in groups.items():
        result = dict(scope=scope, method=name, n=len(group))
        for field in ["tps", "J"]:
            errors = [
                log(r["predicted_" + field] / r["actual_" + field]) for r in group
            ]
            result[field + "_factor"] = exp(mean(map(abs, errors)))
            result[field + "_bias"] = exp(mean(errors))
        results.append(result)
    return results


def paired(rows):
    panels = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for field in ["tps", "J"]:
            panels[r["anchor"], field][r["method"]].append(
                abs(log(r["predicted_" + field] / r["actual_" + field]))
            )
    comparisons = []
    for (key, field), methods in panels.items():
        for other in [
            "Fixed",
            "Linear arrivals",
            "Linear concurrency",
            "Empirical gain",
        ]:
            comparisons.append(
                dict(
                    anchor=key,
                    metric=field,
                    comparator=other,
                    targets=len(methods[other]),
                    reduction_MALE=mean(methods[other])
                    - mean(methods["Frozen saturation"]),
                )
            )
    return comparisons


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    panels, knee = load()
    print("Frozen knee", knee)
    all_scores = []
    for base, proxy in [
        (10, "peak_running"),
        (10, "max_concurrent_requests"),
        (20, "peak_running"),
        (100, "peak_running"),
    ]:
        rows = predict(panels, knee, base, proxy)
        if base == 10 and proxy == "peak_running":
            assert len(rows) == 970 * 6
            write("predictions.csv", rows)
            write("paired-errors.csv", paired(rows))
            curve = [r for r in rows if r["method"] == "Frozen saturation"]
            print(
                "Above frozen ceiling",
                sum(r["actual_tps"] > r["saturation_ceiling_tps"] for r in curve),
            )
        for result in scores(rows):
            all_scores.append(dict(base=base, proxy=proxy, **result))
            if result["scope"] == "all":
                print(
                    base,
                    proxy,
                    result["method"],
                    result["n"],
                    *[round(x, 4) for x in list(result.values())[3:]],
                )
    write("benchmark-scores.csv", all_scores)


if __name__ == "__main__":
    main()
