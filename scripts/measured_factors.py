"""Research factors at the original whole-server boundary, never an API default."""
from __future__ import annotations

from datetime import datetime
from math import fsum, isfinite
from statistics import median

from scripts import validate_light_load as light, validate_mlperf_power as mlperf

EDITION = "2026.1-preview"
ISSUED = "2026-12-26"
UNIT = "Wh per 1000 output tokens"
ORFEO_INDEX = "https://doi.org/10.5281/zenodo.19468082"


def wh_per_thousand(watts, output_per_second):
    """W / (tokens/s) gives J/token. Multiply by 1,000 / 3,600 for Wh/1k."""
    if not (isfinite(watts) and watts >= 0 and isfinite(output_per_second) and output_per_second > 0):
        raise ValueError("A factor needs nonnegative power and positive measured throughput")
    return watts / output_per_second / 3.6


def benchmark(run):
    """The benchmark includes the prompt work. Its denominator credits output tokens."""
    log = run["source"] + "/spl.txt"
    return dict(
        id=run["id"], edition=EDITION, issued=ISSUED, source="MLPerf Inference " + run["version"],
        licence="Apache-2.0", citation=log, locator=run["mlperf_model"] + " / " + run["scenario"],
        observed=datetime.strptime(run["power_begin"], "%m-%d-%Y %H:%M:%S.%f").date().isoformat(),
        system=run["system"], hardware=f'{run["n_gpu"]} × {run["gpu"].upper()}',
        model=run["workload"], precision=run["precision"], cap_w_per_gpu=run["cap_w"],
        workload=run["scenario"], allocation="full run", meter="Whole-server AC",
        basis="Metered run", observations=1, observation_unit="run", mean_w=run["mean_w"],
        output_tokens_s=run["output_tokens_s"], prompt_tokens=None, output_tokens=None,
        idle_w_removed=None, assigned_kwh=None, residual_kwh=None,
        wh_per_1000_output=wh_per_thousand(run["mean_w"], run["output_tokens_s"]),
        unit=UNIT, uncertainty="Single run, no prediction interval", source_id=run["id"],
    )


def aggregate(hours, prefix, workload, allocation, meta, idle_w=None, omitted_kwh=0.0):
    """Pool energy and throughput before division. Every reading spans one hour."""
    if not hours:
        raise ValueError("No metered hours")
    output = sum(light.output(h) for h in hours)
    power = fsum(h["server_w"] for h in hours)
    idle_wh = (idle_w or 0) * len(hours)
    assigned_wh = power - idle_wh
    above_idle = idle_w is not None
    factor = wh_per_thousand(assigned_wh / len(hours), output / (3600 * len(hours)))
    return dict(
        id="orfeo-" + prefix, edition=EDITION, issued=ISSUED, source="ORFEO, Area Science Park",
        licence="CC-BY-4.0", citation=ORFEO_INDEX,
        locator=meta["dois"]["pdu"] + " / " + meta["dois"]["llm"],
        observed=hours[0]["hour_utc"][:10] + " to " + hours[-1]["hour_utc"][:10],
        system="ORFEO dgx005", hardware="8 × H100", model="Mixed traffic", precision=None,
        cap_w_per_gpu=None, workload=workload, allocation=allocation, meter="Whole-server PDU",
        basis="Meter less estimated idle" if above_idle else "Metered window",
        observations=len(hours), observation_unit="hour", mean_w=power / len(hours),
        output_tokens_s=output / (3600 * len(hours)),
        prompt_tokens=sum(p for h in hours for p, _ in h["tokens"].values()), output_tokens=output,
        idle_w_removed=idle_w, assigned_kwh=assigned_wh / 1000,
        residual_kwh=idle_wh / 1000 + omitted_kwh, wh_per_1000_output=factor, unit=UNIT,
        uncertainty="One server, overlapping windows, no prediction interval", source_id="dgx005",
    )


def orfeo(data):
    hours = sorted(light.usable(data), key=lambda h: h["hour_utc"])
    if len({h["hour_utc"] for h in hours}) != len(hours):
        raise ValueError("Repeated meter hour")
    active = [h for h in hours if h["tokens"]]
    idle_w = median(light.idle_watts(hours))
    omitted = fsum(h["server_w"] for h in hours if not h["tokens"]) / 1000
    meta = data["_meta"]
    if ORFEO_INDEX.split("doi.org/")[1] != meta["dois"]["index"]:
        raise ValueError("Review the new ORFEO citation and terms before changing the factor edition")
    full = aggregate(hours, "all", "All hours", "full window", meta)
    busy = aggregate(active, "active", "Hours with requests", "idle hours separate", meta, omitted_kwh=omitted)
    factors = [full, busy]
    for start, stop in zip(light.EDGES, light.EDGES[1:]):
        group = [h for h in active if start <= light.output(h) / 3600 < stop]
        if not group:
            continue
        name = f"{start} to <{stop} tokens/s" if isfinite(stop) else f"{start}+ tokens/s"
        factors.append(aggregate(group, f"rate-{start}", name, "full window", meta))
        if start >= light.MIN_EXTRA_RATE:
            factors.append(aggregate(group, f"rate-{start}-extra", name, "above idle", meta, idle_w))
    summary = dict(retained_hours=len(hours), excluded_hours=len(data["hours"]) - len(hours),
                   active_hours=len(active), idle_hours=len(hours) - len(active), idle_w=idle_w,
                   min_coverage=light.MIN_COVERAGE, min_extra_rate=light.MIN_EXTRA_RATE,
                   idle_only_kwh=omitted, profiles=meta["models"], prompt_tokens=full["prompt_tokens"],
                   output_tokens=full["output_tokens"], full_kwh=full["assigned_kwh"],
                   active_kwh=busy["assigned_kwh"], all_wh=full["wh_per_1000_output"],
                   active_wh=busy["wh_per_1000_output"],
                   default_high_wh=light.score(hours, idle_w)["high"] / 3.6)
    return factors, summary


def catalogue():
    rows, summary = orfeo(light.load())
    busy = [benchmark(r) for r in mlperf.load() if r["workload"] in mlperf.WORK]
    rows.extend(busy)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Each factor needs a unique identifier")
    summary.update(edition=EDITION, issued=ISSUED, factors=len(rows), unit=UNIT, busy_runs=len(busy),
                   systems=len({r["system"] for r in busy}))
    return rows, summary
