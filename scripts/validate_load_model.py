"""Test an experimental server load model against constant power. No default uses it.

    python3 scripts/validate_load_model.py --check
    python3 scripts/validate_load_model.py --write
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import random
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import validate_light_load as light, validate_mlperf_power as mlperf  # noqa: E402

REPORT = ROOT / "reports/Load model.md"
BANDS = (("Under 30", 0, 30), ("30 to 100", 30, 100), ("100 to 300", 100, 300), ("Over 300", 300, math.inf))
SENSOR_TDP_W = 600  # RTX PRO 6000 Blackwell Server Edition, from NVIDIA's data sheet
RESAMPLES = 2000
# The rejected candidate assumes a quarter of the GPUs work whenever a request is running (two of eight).
DUTY_SHARE = 0.25


def busy_watts(tdp_w: float, n_gpu: int) -> float:
    """What the estimator assumes a fully loaded air-cooled server draws."""
    return light.server_from_gpu(tc.GPU_LOAD_FRACTION_BAND[1] * tdp_w * n_gpu, n_gpu)


def load_model(idle_w: float, busy_w: float, default_w: float) -> float:
    """Idle power, plus the share of the default that isn't idle power, up to a fully loaded server.

    The default spreads a busy server's whole power over its tokens, so idle / busy of it is idle power already.
    """
    if not 0 < idle_w < busy_w or default_w < 0:
        raise ValueError("Need 0 < idle < busy and a default of zero or more")
    return min(busy_w, idle_w + (1 - idle_w / busy_w) * default_w)


def duty_model(idle_w: float, busy_w: float, tokens: dict[str, list[int]]) -> float:
    """Rejected: full power on a fixed share of GPUs for the time any request is running (Poisson arrivals)."""
    running = 0.0
    for key, (prompt, out) in tokens.items():
        name, params, active, bits = light.SHAPES[key]
        ls, _ = tc.model_context_profile(name, params, active)
        reply, ask = 500, 500 * prompt / out
        running += out / 3600 / reply * tc._pred_duration_s(active, reply, ask, 0, bits, ls)
    return idle_w + (busy_w - idle_w) * DUTY_SHARE * (1 - math.exp(-running))


def orfeo(days: int = light.TRAIN_DAYS) -> dict:
    """Idle and constant watts from the opening days, then every later hour with requests."""
    hours = light.usable(light.load())
    cut = sorted({h["hour_utc"][:10] for h in hours})[days]
    train = [h for h in hours if h["hour_utc"] < cut]
    idle = stats.median(light.idle_watts(train))
    constant = stats.mean(h["server_w"] for h in train if h["tokens"])
    busy = busy_watts(700, 8)
    rows = []
    for h in hours:
        if h["hour_utc"] >= cut and h["tokens"]:
            w = h["server_w"]
            rows.append({"day": h["hour_utc"][:10], "rate": light.output(h) / 3600, "constant": constant / w,
                         "load": load_model(idle, busy, light.predict(h["tokens"])[1] / 3600) / w,
                         "duty": duty_model(idle, busy, h["tokens"]) / w})
    steady = []
    for r in light.load_test():
        w = r["server_w"]
        steady.append({**r, "constant": constant / w, "load": load_model(idle, busy, r["mid"] * r["tokens_s"]) / w})
    return {"idle": idle, "constant": constant, "busy": busy, "rows": rows, "steady": steady}


def day_interval(rows: list[dict]) -> tuple[float, float]:
    """95% interval for the model's typical error over constant power's, resampling whole days."""
    days = defaultdict(list)
    for r in rows:
        days[r["day"]].append(abs(math.log(r["load"])) - abs(math.log(r["constant"])))
    groups, rng = list(days.values()), random.Random(0)
    draws = sorted(math.exp(stats.fmean(x for g in rng.choices(groups, k=len(groups)) for x in g)) for _ in range(RESAMPLES))
    return draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]


def sensor_server(idle_share: float) -> list[dict]:
    """The two-GPU server, with the idle share carried over from ORFEO."""
    busy = busy_watts(SENSOR_TDP_W, 2)
    return [{"model": r["model"], "requests_s": r["requests_s"], "default": (d := g["h100"][1] * r["tokens_s"]) / r["server_w"],
             "load": load_model(idle_share * busy, busy, d) / r["server_w"], "busy": busy / r["server_w"]}
            for r, g in light.sensor_sweep()]


def busy_servers(idle_share: float) -> dict[str, list[dict]]:
    """The 21 comparable MLPerf runs by system, with the idle share carried over from ORFEO."""
    systems = defaultdict(list)
    for r, band in mlperf.evaluate(mlperf.load())["chat"]:
        # The PCIe-form H100 NVL draws up to 400 W and has no profile of its own.
        tdp = 400 if r["gpu"] == "h100_nvl" else tc.PROVIDER_HARDWARE["hardware"][r["gpu"]]["tdp_w"]
        busy, w = busy_watts(tdp, r["n_gpu"]), r["mean_w"]
        d = band[1] * r["output_tokens_s"]
        systems[r["system"]].append({"default": d / w, "load": load_model(idle_share * busy, busy, d) / w, "busy": busy / w})
    return dict(sorted(systems.items()))


def transfer() -> list[dict]:
    """Fit one busy-server correction, and the range of readings, without a system. Then test on it."""
    systems = defaultdict(list)
    for r, band in mlperf.evaluate(mlperf.load())["chat"]:
        systems[r["system"]].append(mlperf.measured_j(r) / band[1])
    rows = []
    for name, seen in sorted(systems.items()):
        others = [v for k, v in systems.items() if k != name]
        # Systems count equally, because runs on one server are not independent.
        factor = math.exp(stats.mean(stats.mean(map(math.log, v)) for v in others))
        low, high = min(map(min, others)), max(map(max, others))
        rows += [{"system": name, "default": 1 / x, "corrected": factor / x, "covered": low <= x <= high} for x in seen]
    return rows


def report() -> str:
    o = orfeo()
    rows, steady = o["rows"], o["steady"]
    share = o["idle"] / o["busy"]
    second, systems = sensor_server(share), busy_servers(share)
    runs = [r for v in systems.values() for r in v]

    def typical(items, key):
        return light.errors([r[key] for r in items])[0]

    def cell(items, key):
        return "{:.2f}×, {:.2f}".format(*light.errors([r[key] for r in items]))

    bands = [(label, [r for r in rows if lo <= r["rate"] < hi]) for label, lo, hi in BANDS] + [("All later hours", rows)]
    lo, hi = day_interval(rows)
    cuts = [orfeo(d)["rows"] for d in (3, 10, 14)]
    wins = sum(abs(math.log(r["load"])) < abs(math.log(r["constant"])) for r in steady)
    moved, left_out = transfer(), defaultdict(list)
    for r in moved:
        left_out[r["system"]].append(r)
    capped = sum(r["load"] == r["busy"] for r in runs)
    won = all(typical(v, "load") < typical(v, "constant") for _, v in [*bands, ("", steady)])
    out = [
        "# An experimental load model", "",
        "Our default gets quiet servers far too low and busy benchmark servers far too high. This is a test of one simple formula that might fix both. "
        "**It is not in the calculator or any default yet**, and it needs to know the throughput.", "",
        "## The formula", "",
        "Server power = idle power + (1 − idle ÷ busy) × default estimate, and never more than busy power.", "",
        "The default takes the whole power of a busy server and spreads it over the tokens, so part of it is idle power already. "
        "We take that part out, then add the idle power back once. The upper limit is there because a server can't draw more than it does at full load.", "",
        f"Nothing is fitted to energy per token. Idle power is the median of quiet hours in the first {light.TRAIN_DAYS} days ({o['idle']:,.0f} W). "
        f"Busy power is what the estimator already assumes for eight H100s ({o['busy']:,.0f} W).", "",
        "## Against constant power on the metered server", "",
        f"The rule was set before running it: beat constant power ({o['constant']:,.0f} W) at every load and with 20 steady users. "
        f"**It {'passes' if won else 'does not pass'}.** Each cell is the typical error, then the average ratio of estimate to meter.", "",
        "| Output tokens/s | Hours or runs | Constant power | Load model | Rejected: time with requests |", "|---|---:|---:|---:|---:|",
        *(f"| {label} | {len(v)} | {cell(v, 'constant')} | {cell(v, 'load')} | {cell(v, 'duty')} |" for label, v in bands),
        f"| 20 steady users | {len(steady)} | {cell(steady, 'constant')} | {cell(steady, 'load')} | not run |", "",
        f"Across later hours the load model's typical error is {math.exp(stats.fmean(abs(math.log(r['load'])) - abs(math.log(r['constant'])) for r in rows)):.3f} times "
        f"constant power's (95% interval {lo:.3f} to {hi:.3f}, resampling whole days). "
        f"Using the first 3, 10 or 14 days instead gives at most {max(typical(c, 'load') for c in cuts):.2f}× for the load model "
        f"and at least {min(typical(c, 'constant') for c in cuts):.2f}× for constant power.", "",
        "The gain is small because this server's power barely moves. The other systems are the harder test.", "",
        "### With 20 steady users", "",
        "| Model | GPUs used | Server W | Constant ÷ server | Load model ÷ server |", "|---|---:|---:|---:|---:|",
        *(f"| {r['model']} | {r['gpus']} of 8 | {r['server_w']:,.0f} | {r['constant']:.2f} | {r['load']:.2f} |" for r in steady), "",
        f"The load model is closer in {wins} of {len(steady)} runs. It reads high when only two GPUs are working, because it doesn't know how many are in use.", "",
        "## On other systems", "",
        f"Here we keep the idle share from the first server ({share:.0%} of busy power) and change nothing else. "
        "Always busy means the server draws its full power whatever it is doing.", "",
        "| System | Runs | Default | Always busy | Load model |", "|---|---:|---:|---:|---:|",
        f"| Two RTX PRO 6000 GPUs, server sensor | {len(second)} | {cell(second, 'default')} | {cell(second, 'busy')} | {cell(second, 'load')} |",
        *(f"| {name}, AC meter | {len(v)} | {cell(v, 'default')} | {cell(v, 'busy')} | {cell(v, 'load')} |" for name, v in systems.items()),
        f"| All {len(runs)} MLPerf runs | {len(runs)} | {cell(runs, 'default')} | {cell(runs, 'busy')} | {cell(runs, 'load')} |", "",
        f"On the benchmark servers the gain comes from the upper limit. The load model reaches it in {capped} of {len(runs)} runs, where it is the same as always busy. "
        "So these runs check our figure for a full server, and say little about the formula itself. What it adds is one rule that covers quiet and full servers.", "",
        f"On the two-GPU server it still reads low at 1 request per second ({min(r['load'] for r in second):.2f} of the sensor at worst). "
        "Those GPUs draw close to full power as soon as a few requests overlap, and the formula assumes power rises in line with tokens.", "",
        "## Does a busy-server correction transfer?", "",
        "The calculator's busy case is the range of these MLPerf readings divided by our default. To see if that carries over to a new system, "
        "we leave one out, take the range and a single correction factor from the other five, and test on the one we left out.", "",
        "| System left out | Runs | Default | Corrected | Runs inside the others' range |", "|---|---:|---:|---:|---:|",
        *(f"| {name} | {len(v)} | {cell(v, 'default')} | {cell(v, 'corrected')} | {sum(r['covered'] for r in v)} |" for name, v in left_out.items()),
        f"| All | {len(moved)} | {cell(moved, 'default')} | {cell(moved, 'corrected')} | {sum(r['covered'] for r in moved)} |", "",
        "Only partly. The correction helps on most systems, but "
        + " and ".join(f"on the {k} it makes things worse, and covers {sum(r['covered'] for r in v)} of its {len(v)} runs" for k, v in left_out.items() if typical(v, "corrected") > typical(v, "default"))
        + ". So the busy case is an example of what meters have read, and not a correction to apply to any busy server. "
        "The other two cases come from one machine, so we can't run this test on them. "
        "The correction doesn't know the throughput and the load model does, so their errors can't be compared directly.", "",
        "## What we tried and dropped", "",
        f"The rejected version assumes {DUTY_SHARE:.0%} of the GPUs run at full power whenever there is a request. It lost to constant power above 30 tokens/s, so we didn't take it further.", "",
        "## Limits", "",
        "- **Throughput is measured, not forecast.** An API customer doesn't know it, so this can't replace the default for them. Forecasting it is a separate problem.",
        "- We had already seen all these readings when we wrote the formula, and could guess from published tables that it would do well. Only new runs can test it properly, and the [measurement pilot](../studies/server_meter/README.md) is where that happens.",
        "- The metered server is one system, however many hours it has. So is the two-GPU server.",
        "- Idle power on the other systems is borrowed, not measured.",
        "- Many MLPerf runs used a power cap. We ignore it here, which makes busy power too high for them.",
        "- The two-GPU server is scored with the H100 profile, because we have none for its GPU.", "",
        "Rebuild with `python3 scripts/no_network.py -- python3 scripts/validate_load_model.py --write`. "
        "The data and its licences are in the [light load](Light%20load%20validation.md) and [MLPerf](MLPerf%20power%20validation.md) reports.",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report()
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Load model report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
