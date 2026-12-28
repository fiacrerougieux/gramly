"""Score the default estimator against a lightly loaded LLM server with an external meter.

    python3 scripts/validate_light_load.py --check
    python3 scripts/validate_light_load.py --write
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics as stats
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts.validate_tsinghua import nvidia_only  # noqa: E402

DATA = ROOT / "data/orfeo_llm_server.json"
SENSOR_DATA = ROOT / "data/server_sensor_power.json"
ENGINE_DATA = ROOT / "data/engine_sensor_power.json"
CHECKS_DATA = ROOT / "data/server_power_checks.json"
COOLING_DATA = ROOT / "data/cooling_power.json"
REPORT = ROOT / "reports/Light load validation.md"
MIN_COVERAGE = 0.9
EDGES = (0, 1, 3, 10, 30, 100, 300, math.inf)
# Below this rate, energy above idle is within the noise of the idle reading.
MIN_EXTRA_RATE = 30
# Watts for the simple baselines come from this many opening days. Later hours are scored.
TRAIN_DAYS = 7
BASELINES = {"default": "Default", "idle": "Idle power only", "constant": "Constant power", "idle_plus": "Idle plus default"}
# Estimator name, total and active billions of parameters, weight bits. Qwen3-VL uses the text model as a proxy.
# Scout ran on two 80 GB cards, so its weights were at most 8-bit. gpt-oss ships as 4-bit.
SHAPES = {
    "gpt_oss_120b": ("openai/gpt-oss-120b", 117.0, 5.1, 4),
    "qwen3_vl_235b": ("qwen/qwen3-235b-a22b", 235.0, 22.0, 8),
    "llama4_scout": ("meta-llama/llama-4-scout", 109.0, 17.0, 8),
}

SENSOR_SHAPES = {"qwen3.8-27b": ("qwen/qwen3.8-27b", 27.0, 27.0, 16),
                 "gpt-oss-20b": ("openai/gpt-oss-20b", *tc.MODELS["openai/gpt-oss-20b"], 4)}


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def output(hour: dict) -> int:
    return sum(out for _, out in hour["tokens"].values())


def usable(data: dict) -> list[dict]:
    return [h for h in data["hours"] if h["pdu_coverage"] >= MIN_COVERAGE]


def idle_watts(hours: list[dict]) -> list[float]:
    """Server watts in hours without requests whose recorded neighbours are quiet too."""
    quiet = [not h["tokens"] for h in hours]
    return [h["server_w"] for i, h in enumerate(hours)
            if quiet[i] and all(quiet[max(0, i - 1):i + 2])]


def predict(tokens: dict[str, list[int]], idle: bool = False, *, reply: int = 500) -> tuple[float, float, float]:
    """Default low, mid and high server joules for one hour of traffic."""
    total = [0.0, 0.0, 0.0]
    for key, (prompt, out) in tokens.items():
        name, params, active, bits = SHAPES[key]
        ls, _ = tc.model_context_profile(name, params, active)
        # Requests are pooled per hour, so impute a reply length at the hour's prompt ratio.
        ask = reply * prompt / out
        est = tc.estimate_it_energy(name, None, params, active, reply, ask, 0, tc._pred_duration_s(active, reply, ask, 0, bits, ls),
                                    bits, "user", False, hardware="h100", apply_idle=idle)
        for i, q in enumerate(("low", "mid", "high")):
            total[i] += est["it_wh_" + q] * 3600 * out / reply
    return total[0], total[1], total[2]


def score(hours: list[dict], idle_w: float) -> dict:
    out = sum(output(h) for h in hours)
    joules = sum(h["server_w"] * 3600 for h in hours)
    pred = [sum(x) for x in zip(*(predict(h["tokens"]) for h in hours if h["tokens"]), strict=True)]
    return {"hours": len(hours), "watts": stats.mean(h["server_w"] for h in hours), "tokens": out,
            "measured": joules / out, "extra": (joules - idle_w * 3600 * len(hours)) / out,
            "low": pred[0] / out, "mid": pred[1] / out, "high": pred[2] / out, "ratio": pred[1] / joules}


def bins(hours: list[dict], idle_w: float, model: str | None = None) -> list[tuple[str, dict]]:
    """Group active hours by server output rate. With a model, keep hours it produced at least 99% of."""
    result = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        pick = [h for h in hours if h["tokens"] and lo <= output(h) / 3600 < hi
                and (model is None or h["tokens"].get(model, (0, 0))[1] >= 0.99 * output(h))]
        if pick:
            label = f"{lo:g} to {hi:g}" if math.isfinite(hi) else f"over {lo:g}"
            result.append((label, {"rate": lo, **score(pick, idle_w)}))
    return result


def sensor_sweep() -> list[tuple[dict, dict[str, tuple[float, float, float]]]]:
    """Luo et al. arrival-rate sweeps against the default, with the two nearest GPU profiles."""
    result = []
    reply, ask = 400, 500
    for row in json.loads(SENSOR_DATA.read_text(encoding="utf-8"))["rows"]:
        name, params, active, bits = SENSOR_SHAPES[row["model"]]
        ls, _ = tc.model_context_profile(name, params, active)
        guesses = {}
        for gpu in ("h100", "b200"):
            est = tc.estimate_it_energy(name, None, params, active, reply, ask, 0, tc._pred_duration_s(active, reply, ask, 0, bits, ls),
                                        bits, "user", False, hardware=gpu, apply_idle=False)
            guesses[gpu] = tuple(est["it_wh_" + q] * 3600 / reply for q in ("low", "mid", "high"))
        result.append((row, guesses))
    return result


def server_from_gpu(gpu_w: float, n_gpus: int = 8, profile: str = "air_node", band: int = 1) -> float:
    """The estimator's conversion from the power of all GPUs to whole-server power. Band 0, 1, 2 is low, mid, high."""
    rack = tc.RACK_PROFILES[profile]
    return rack["base_w_band"][band] * n_gpus + rack["slope_band"][band] * gpu_w


def load_test() -> list[dict]:
    """Eight 20-user runs: server watts from GPU watts, and the default against measured energy per token."""
    data = json.loads(CHECKS_DATA.read_text(encoding="utf-8"))["load_test"]
    reply, ask = stats.mean(data["reply_tokens"]), 500
    result = []
    for r in data["rows"]:
        name, params, active, bits = SHAPES[r["model"]]
        ls, _ = tc.model_context_profile(name, params, active)
        est = tc.estimate_it_energy(name, None, params, active, reply, ask, 0, tc._pred_duration_s(active, reply, ask, 0, bits, ls),
                                    bits, "user", False, hardware="h100", apply_idle=False)
        low, mid, high = (est["it_wh_" + q] * 3600 / reply for q in ("low", "mid", "high"))
        # Wh per 1,000 tokens is 3.6 J per token, and joules per token times tokens per second is watts.
        joules, gpu_w = r["server"] * 3.6, (r["busy_gpu"] + r["idle_gpu"]) * 3.6 * r["tokens_s"]
        result.append({**r, "joules": joules, "server_w": joules * r["tokens_s"], "gpu_w": gpu_w, "predicted_w": server_from_gpu(gpu_w),
                       "low": low, "mid": mid, "high": high, "ratio": mid / joules})
    return result


def rack_check() -> dict:
    """One liquid-cooled B200 rack: server watts from GPU watts under each cooling profile."""
    r = json.loads(CHECKS_DATA.read_text(encoding="utf-8"))["rack"]
    return {**r, "predicted": {name: server_from_gpu(r["gpu_w"], r["n_gpus"], name) for name in ("air_node", "liquid_orv3")}}


def engine_check() -> list[dict]:
    """Four serving engines on one two-GPU server: predicted against sensed server watts."""
    data = json.loads(ENGINE_DATA.read_text(encoding="utf-8"))
    return [{**r, "predicted_w": server_from_gpu(r["gpu_w"], data["_meta"]["n_gpus"]),
             "implied_tokens": r["published_j_per_response"] / r["published_j_per_token"]} for r in data["rows"]]


def cooling_check() -> list[dict]:
    """Eight training jobs on matched air- and liquid-cooled servers: predicted against sensed server watts."""
    data = json.loads(COOLING_DATA.read_text(encoding="utf-8"))
    n = data["_meta"]["n_gpus"]
    result = []
    for r in data["rows"]:
        row = {**r, "saving": r["air_server_w"] - r["liquid_server_w"]}
        for side, profile in (("air", "air_node"), ("liquid", "liquid_orv3")):
            low, mid, high = (server_from_gpu(r[f"{side}_gpu_w"], n, profile, i) for i in range(3))
            sensed = r[f"{side}_server_w"]
            row |= {f"{side}_ratio": mid / sensed, f"{side}_inside": low <= sensed <= high, f"{side}_mid": mid}
        result.append({**row, "predicted_saving": row["air_mid"] - row["liquid_mid"]})
    return result


def multiplier_check(hours: list[dict]) -> list[tuple[str, list[float], tuple[float, float], tuple[float, float]]]:
    """One fixed server-to-GPU ratio against a fixed base plus a slope, on every pair of readings we hold.

    The fixed ratio is the estimator's own value for a well-loaded 700 W GPU with the same cooling.
    """
    n_sensor = json.loads(SENSOR_DATA.read_text(encoding="utf-8"))["_meta"]["n_gpus"]
    n_engine = json.loads(ENGINE_DATA.read_text(encoding="utf-8"))["_meta"]["n_gpus"]
    cooling = json.loads(COOLING_DATA.read_text(encoding="utf-8"))["rows"]
    groups = [
        ("8x H100, air, training", "air_node", 8, [(r["air_gpu_w"], r["air_server_w"]) for r in cooling]),
        ("8x H100, liquid, training", "liquid_orv3", 8, [(r["liquid_gpu_w"], r["liquid_server_w"]) for r in cooling]),
        ("2x H100, four engines", "air_node", n_engine, [(r["gpu_w"], r["server_w"]) for r in engine_check()]),
        ("8x H100, 20 users", "air_node", 8, [(r["gpu_w"], r["server_w"]) for r in load_test()]),
        ("2x RTX PRO 6000, 1 to 16 requests/s", "air_node", n_sensor, [(r["gpu_w"], r["server_w"]) for r, _ in sensor_sweep()]),
        ("8x H100, quiet hours", "air_node", 8, [(h["gpu_w"], h["server_w"]) for h in hours if h["gpu_w"]]),
    ]
    result = []
    for label, profile, n, pairs in groups:
        fixed = tc.it_to_gpu_band(700.0, profile)[1]
        result.append((label, [s / g for g, s in pairs], errors([fixed * g / s for g, s in pairs]),
                       errors([server_from_gpu(g, n, profile) / s for g, s in pairs])))
    return result


def errors(ratios: list[float]) -> tuple[float, float]:
    """Typical factor and signed average factor, predicted over measured."""
    if not ratios:
        return math.nan, math.nan
    logs = [math.log(r) for r in ratios]
    return math.exp(stats.mean(map(abs, logs))), math.exp(stats.mean(logs))


def baselines(hours: list[dict], days: int = TRAIN_DAYS) -> dict:
    """Score baselines that know only this server's earlier watts, given measured throughput.

    With the same measured throughput on both sides, a joules-per-token ratio is a watts ratio.
    """
    cut = sorted({h["hour_utc"][:10] for h in hours})[days]
    train = [h for h in hours if h["hour_utc"] < cut]
    train_active = [h["server_w"] for h in train if h["tokens"]]
    idle, constant = stats.median(idle_watts(train)), stats.mean(train_active)

    def ratios(default_w, server_w):
        return {"default": default_w / server_w, "idle": idle / server_w,
                "constant": constant / server_w, "idle_plus": (idle + default_w) / server_w}

    later = [(output(h) / 3600, ratios(predict(h["tokens"])[1] / 3600, h["server_w"]))
             for h in hours if h["hour_utc"] >= cut and h["tokens"]]
    steady = [ratios(r["mid"] * r["tokens_s"], r["server_w"]) for r in load_test()]
    groups = [("Under 30", [r for rate, r in later if rate < 30]), ("30 to 100", [r for rate, r in later if 30 <= rate < 100]),
              ("100 to 300", [r for rate, r in later if 100 <= rate < 300]), ("Over 300", [r for rate, r in later if rate >= 300]),
              ("All later hours", [r for _, r in later]), ("20 steady users", steady)]
    return {"idle_w": idle, "constant_w": constant, "train_hours": len(train_active),
            "groups": [(label, len(rows), {k: errors([r[k] for r in rows]) for k in BASELINES}) for label, rows in groups]}


def sensor_table(data: dict) -> list[tuple[str, int, float, float, float]]:
    table = []
    for host in sorted({r["server"] for r in data["sensor_check"]}):
        ratios = [r["bmc_w"] / r["pdu_w"] for r in data["sensor_check"] if r["server"] == host]
        table.append((host, len(ratios), stats.median(ratios), min(ratios), max(ratios)))
    return table


def report(data: dict) -> str:
    hours = usable(data)
    idle = idle_watts(hours)
    base = stats.median(idle)
    active = [h for h in hours if h["tokens"]]
    month, busy = score(hours, base), score(active, base)
    with_idle = sum(predict(h["tokens"], idle=True)[1] for h in active) / month["tokens"]
    host = [server_from_gpu(h["gpu_w"]) / h["server_w"] for h in hours if h["gpu_w"]]
    sensor = [r["bmc_w"] / r["pdu_w"] for r in data["sensor_check"]]
    top = bins(hours, base)
    engines = engine_check()
    fit = [r["predicted_w"] / r["server_w"] for r in engines]
    sweep = sensor_sweep()
    n_gpus = json.loads(SENSOR_DATA.read_text(encoding="utf-8"))["_meta"]["n_gpus"]
    conv = {m: [server_from_gpu(r["gpu_w"], n_gpus) / r["server_w"] for r, _ in sweep if r["model"] == m] for m in SENSOR_SHAPES}
    test, rack = load_test(), rack_check()
    with patch.object(tc, "INFERENCEX_POWER", nvidia_only()):
        alt_month = score(hours, base)
        alt_test = load_test()
    fit20 = [r["predicted_w"] / r["server_w"] for r in test]
    miss = [r["ratio"] for r in test]
    alt_miss = [r["ratio"] for r in alt_test]
    oss20 = [r["ratio"] for r in test if r["model"] == "gpt_oss_120b"]
    alt_oss20 = [r["ratio"] for r in alt_test if r["model"] == "gpt_oss_120b"]
    simple = baselines(hours)
    scored = {label: (n, e) for label, n, e in simple["groups"]}
    later_n, later = scored["All later hours"]
    steady = scored["20 steady users"][1]
    cutoffs = [dict((label, e) for label, _, e in baselines(hours, d)["groups"])["All later hours"]["constant"][0] for d in (3, 7, 10, 14)]
    quiet = [1 / s["ratio"] for _, s in top if s["rate"] >= MIN_EXTRA_RATE]
    sensitivity = [sum(predict(h["tokens"], reply=n)[1] for h in active) / month["tokens"] for n in (100, 500, 1500)]
    hourly = [h["server_w"] * 3600 / predict(h["tokens"])[1] for h in active if output(h) >= MIN_EXTRA_RATE * 3600]
    outside = sum(not float(f"{min(quiet):.2g}") <= v <= float(f"{max(quiet):.2g}") for v in hourly)
    odd = [r for r in engines if r["implied_tokens"] > 2000]
    cool = cooling_check()
    language = [r for r in cool if r["kind"] == "language"]
    over = [r["liquid_ratio"] - 1 for r in cool if r["liquid_ratio"] > 1]
    pairs = multiplier_check(hours)
    fixed = {k: tc.it_to_gpu_band(700.0, k)[1] for k in ("air_node", "liquid_orv3")}

    def num(v):
        return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"

    def table(rows):
        yield "| Output tokens/s | Hours | Server W | J/token, whole server | J/token above idle | Default low / mid / high | Default ÷ whole server |"
        yield "|---|---:|---:|---:|---:|---|---:|"
        for label, s in rows:
            extra = f"{s['extra']:.1f}" if s["rate"] >= MIN_EXTRA_RATE else "n/a"
            yield (f"| {label} | {s['hours']} | {s['watts']:,.0f} | {num(s['measured'])} | {extra} | "
                   f"{s['low']:.1f} / {s['mid']:.1f} / {s['high']:.1f} | {s['ratio']:.2g} |")

    out = [
        "# Gramly against a lightly loaded LLM server", "",
        f"One research server with eight H100s used **{month['measured']:.0f} joules per output token** over {len(hours)} metered hours. "
        f"The default estimate before fleet idle for the same traffic is {month['mid']:.1f}, or {month['ratio']:.0%} of the reading. "
        f"The server had no requests in {len(hours) - len(active)} of those hours and still drew about {base:,.0f} W.", "",
        "This is the reverse of the [benchmark result](MLPerf%20power%20validation.md), where busy servers used about a quarter of the default. "
        "Workload, hardware, software and allocation period also differ. The comparison cannot isolate load.", "",
        "**This is one server at one research centre.** It kept three large models loaded for a few users. Do not read it as typical of commercial APIs.", "",
        "## Energy per token against load", "",
        *table(top), "",
        f"The quiet scenario pools {len(hourly)} hours into {len(quiet)} rate bins. Individual hourly meter/estimate ratios "
        f"span {min(hourly):.2f} to {max(hourly):.2f} (median {stats.median(hourly):.2f}). "
        f"{outside} fall outside the rounded range of pooled ratios.", "",
        f"From the lightest to the busiest group, server power rises by {top[-1][1]['watts'] / top[0][1]['watts'] - 1:.0%}. "
        "Energy per token falls because the same power is shared among more tokens.", "",
        "Whole-server energy includes GPUs holding the other models. Energy above idle removes the "
        f"{base:,.0f} W estimated baseline. Other changes in server activity can enter the residual. "
        f"It is omitted below {MIN_EXTRA_RATE} tokens/s, where it is smaller than the variation in idle power "
        f"({min(idle):,.0f} to {max(idle):,.0f} W).", "",
        "Imputing 100, 500 or 1,500 reply tokens while preserving each hourly prompt ratio gives "
        + ", ".join(f"{v:.2f}" for v in sensitivity) + " predicted J/token respectively. "
        f"A 20 W baseline shift changes the monthly residual by {20 * len(hours) * 3600 / month['tokens']:.2f} J/token. "
        "The log cannot identify request-level errors.", "",
        "## gpt-oss-120B alone", "",
        "These hours have at least 99% of output from one model. The other two models are loaded but nearly idle.", "",
        *table(bins(hours, base, "gpt_oss_120b")), "",
        "Qwen3-VL and Llama 4 Scout have too few single-model hours for a curve.", "",
        "## The same server with 20 users", "",
        "[The dataset's authors](https://arxiv.org/abs/2611.22160) also ran three models at a steady 20 users for 15 minutes each (Table VI). "
        f"The default gives {min(miss):.2f} to {max(miss):.2f} times the reading, and is typically off by {math.exp(stats.mean(abs(math.log(x)) for x in miss)):.2f} times. "
        "That sits between the quiet hours above and the busy benchmark servers.", "",
        "| Model | GPUs used | Output tokens/s | Server W | J/token | Default low / mid / high | Default ÷ server |", "|---|---:|---:|---:|---:|---|---:|",
        *(f"| {r['model']} | {r['gpus']} of 8 | {r['tokens_s']:,.0f} | {r['server_w']:,.0f} | {r['joules']:.2f} | {r['low']:.1f} / {r['mid']:.1f} / {r['high']:.1f} | {r['ratio']:.2f} |" for r in test), "",
        "Adding GPUs barely raises output at this load, so energy per token goes up. The default does not know how many GPUs are in use. "
        f"From GPU power, the server conversion gives {min(fit20):.2f} to {max(fit20):.2f} times the server's own sensor. "
        "Reply limits were 1,000 to 2,000 tokens. We assume 1,500 out and 500 in, assume the paper's token rates count output tokens, "
        "and note that Table VI's energy figures are rounded to 0.01 Wh per 1,000 tokens. This is the same server, so it adds load levels and not another system.", "",
        f"**AMD row inflation on gpt-oss-120b:** Gramly's H100 estimate for `gpt-oss-120b` scales an AMD MI325X row (see [Tsinghua GPU validation](Tsinghua%20GPU%20validation.md)), "
        f"which lifts the default and hides how low it is at light load. With NVIDIA rows only, `gpt-oss-120b` falls from "
        f"{min(oss20):.2f}–{max(oss20):.2f}× to {min(alt_oss20):.2f}–{max(alt_oss20):.2f}× of the reading, and typical error across all eight runs rises from "
        f"{math.exp(stats.mean(abs(math.log(x)) for x in miss)):.2f}× to {math.exp(stats.mean(abs(math.log(x)) for x in alt_miss)):.2f}×.", "",
        "## Totals", "",
        "| Period | Hours | Measured J/token | Default | Default with idle allowance |", "|---|---:|---:|---:|---:|",
        f"| All metered hours | {month['hours']} | {month['measured']:.1f} | {month['mid']:.1f} | {with_idle:.1f} |",
        f"| Hours with requests | {busy['hours']} | {busy['measured']:.1f} | {busy['mid']:.1f} | {with_idle:.1f} |", "",
        f"The idle allowance is the estimator's fleet average. It was never meant for a server this quiet. "
        f"With NVIDIA rows only (excluding the AMD MI325X row for `gpt-oss-120b`), the whole-month default drops from {month['mid']:.1f} to {alt_month['mid']:.1f} J/token, "
        f"so the shortfall widens from about {month['measured'] / month['mid']:.0f}× to about {alt_month['measured'] / alt_month['mid']:.0f}×.", "",
        "## Why we quote different factors for this server", "",
        "They all come from the same readings, but they measure different things.", "",
        "| Figure | What it is |", "|---|---|",
        f"| about {month['measured'] / month['mid']:.0f}× too low | All energy over all {month['hours']} hours, idle hours included, against the default for all the tokens |",
        f"| about {busy['measured'] / busy['mid']:.0f}× too low | The same, for the {busy['hours']} hours with requests |",
        f"| {later['default'][0]:.0f}× typical error | Every later hour with requests counts the same ({later_n} hours), so the many hours with very few tokens dominate |",
        f"| {min(quiet):.2g}× to {max(quiet):.2g}× too low | Only hours at {MIN_EXTRA_RATE} or more output tokens/s, grouped by rate. The calculator's quiet server case uses this one |", "",
        "None of these include the idle allowance.", "",
        "## What a constant already gets right", "",
        "Any load-aware model has to beat simple rules that know nothing about the model or the chips. We take this server's power from the first "
        f"{TRAIN_DAYS} days and score the {later_n} later hours with requests. **Every row is given the measured throughput**, so this compares watts and does not forecast demand.", "",
        f"- **Idle power only:** always {simple['idle_w']:,.0f} W, the idle median.",
        f"- **Constant power:** always {simple['constant_w']:,.0f} W, the average of {simple['train_hours']} hours with requests.",
        f"- **Idle plus default:** {simple['idle_w']:,.0f} W plus the default estimate. This counts some idle power twice, because the default already comes from the total power of busy hardware.", "",
        "Each cell is the typical error, then the average ratio of estimate to meter.", "",
        "| Output tokens/s | Hours or runs | " + " | ".join(BASELINES.values()) + " |", "|---|---:|" + "---:|" * len(BASELINES),
        *(f"| {label} | {n} | " + " | ".join(f"{num(e[k][0]) if e[k][0] >= 10 else format(e[k][0], '.2f')}×, {format(e[k][1], '.2f' if e[k][1] >= 0.1 else '.2g')}" for k in BASELINES) + " |"
          for label, n, e in simple["groups"]), "",
        f"Constant power is typically off by {later['constant'][0]:.2f}× on later hours, and stays between {min(cutoffs):.2f}× and {max(cutoffs):.2f}× if the first 3, 10 or 14 days are used instead. "
        f"Idle plus default scores {later['idle_plus'][0]:.2f}×, but its lead comes from hours below 100 tokens/s. "
        f"With 20 steady users, constant power is off by {steady['constant'][0]:.2f}× and idle plus default by {steady['idle_plus'][0]:.2f}×. "
        "Neither rule carries over to a busier load on the same machine.", "",
        "So a low error on quiet hours is weak evidence for a detailed model. The [measurement pilot](../studies/server_meter/README.md) scores every model against constant power, "
        "with measured and forecast throughput kept apart.", "",
        "## Server power from GPU power", "",
        f"The estimator converts GPU power to server power as {tc.SERVER_NON_GPU_W:,.0f} W plus {tc.SERVER_GPU_SLOPE} times GPU power. "
        f"Applied to the logged GPU readings, it gives **{stats.median(host):.3f} times** the meter at the median hour "
        f"(range {min(host):.2f} to {max(host):.2f}). These readings were not used to fit it. "
        "This checks conversion given observed GPU watts. It cannot validate predicted GPU watts, throughput or idle allocation.", "",
        "### The same conversion on a two-GPU server", "",
        "[Niu et al., HotCarbon 2025](https://hotcarbon.org/assets/2025/paper-11.pdf) ran Llama 3.1 8B on two H100s with four serving engines. "
        f"From GPU power alone, the conversion gives {min(fit):.2f} to {max(fit):.2f} times the server's own sensor.", "",
        "| Engine | GPU W | Server W, sensor | Server W, estimator | Estimator ÷ sensor |", "|---|---:|---:|---:|---:|",
        *(f"| {r['engine']} | {r['gpu_w']:,.0f} | {r['server_w']:,.0f} | {r['predicted_w']:,.0f} | {r['predicted_w'] / r['server_w']:.2f} |" for r in engines), "",
        "This is one server, so it counts once. The paper does not say whether its sensor reads AC input or how accurate it is.", "",
        "**We use only the watts from this paper.** Its energy per response divided by its energy per token gives "
        + " and ".join(f"{r['implied_tokens']:,.0f} tokens for {r['engine']}" for r in odd)
        + ", though the test was set to 2,000. We cannot score its joules per token until that is explained.", "",
        "### The same conversion on a liquid-cooled rack", "",
        f"[Signal65]({rack['url']}) measured four liquid-cooled servers with {rack['n_gpus']} B200s for {rack['minutes']} minutes. "
        f"The GPUs drew {rack['gpu_w'] / 1000:.1f} kW, the servers {rack['server_w'] / 1000:.1f} kW by their own sensors, and the rack {rack['rack_w'] / 1000:.1f} kW at its power inputs.", "",
        "| Cooling assumed | Estimator, kW | ÷ server sensors | ÷ rack inputs |", "|---|---:|---:|---:|",
        *(f"| {label} | {rack['predicted'][k] / 1000:.1f} | {rack['predicted'][k] / rack['server_w']:.2f} | {rack['predicted'][k] / rack['rack_w']:.2f} |"
          for k, label in (("liquid_orv3", "Liquid"), ("air_node", "Air (the B200 default)"))), "",
        f"The liquid profile fits. The estimator treats B200 servers as air cooled, which reads high here. This is one rack at one load. "
        f"Its energy counters give {rack['rack_kwh'] * 3.6e6 / rack['output_tokens']:.2f} J per output token, "
        f"but average power implies {rack['rack_w'] * rack['minutes'] / 60000 / rack['rack_kwh'] - 1:.1%} more. "
        "We do not score energy per token because the report does not state the model's precision.", "",
        "### The same conversion on matched air- and liquid-cooled servers", "",
        "[Latif et al.](https://arxiv.org/abs/2507.16781) ran eight training jobs on two servers with eight H100s each, one air cooled and one with cold plates. "
        "None of these readings were used to set the conversion.", "",
        "| Job | Air: server W, sensor | Air: estimator ÷ sensor | Liquid: server W, sensor | Liquid: estimator ÷ sensor | Saving, sensor | Saving, estimator |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {r['model']} | {r['air_server_w']:,} | {r['air_ratio']:.2f} | {r['liquid_server_w']:,} | {r['liquid_ratio']:.2f} | {r['saving']:,} W | {r['predicted_saving']:,.0f} W |" for r in cool), "",
        f"**Air:** the conversion gives {min(r['air_ratio'] for r in cool):.2f} to {max(r['air_ratio'] for r in cool):.2f} times the sensor, "
        f"and all {len(cool)} readings fall inside its range.", "",
        f"**Liquid:** it reads {min(over):.0%} to {max(over):.0%} high on {len(over)} of {len(cool)} jobs, and "
        f"{sum(r['liquid_inside'] for r in cool)} of {len(cool)} readings fall inside its range. On the five language models the liquid-cooled server drew "
        f"{min(r['saving'] for r in language):,} to {max(r['saving'] for r in language):,} W less. The estimator expects {min(r['predicted_saving'] for r in language):,.0f} to "
        f"{max(r['predicted_saving'] for r in language):,.0f} W. The gap varies a lot by job, from {min(r['saving'] for r in cool)} W to {max(r['saving'] for r in cool):,} W.", "",
        "We have not changed the liquid profile. It describes racks with shared 48 V power shelves, such as GB200, and this is an ordinary server with cold plates. "
        "The two servers also have different CPUs, so not all of the gap is cooling. These are training jobs, read by the server's own sensor. "
        "Pumps and chillers outside the server are not counted, so this is not the saving for the whole site.", "",
        "### When one fixed multiplier fails", "",
        "A common shortcut multiplies GPU power by one number. Here is that shortcut against a fixed base plus a slope, on every pair of GPU and server readings in this report except the single rack. "
        f"The number is our own value for a well-loaded H100: {fixed['air_node']:.2f} with air cooling and {fixed['liquid_orv3']:.2f} with liquid.", "",
        "Each error cell is the typical error, then the average ratio of estimate to reading.", "",
        "| Readings | Pairs | Server ÷ GPU power | One multiplier | Base plus slope |", "|---|---:|---:|---:|---:|",
        *(f"| {label} | {len(r)} | {min(r):.2f} to {max(r):.2f} | {a[0]:.2f}×, {a[1]:.2f} | {b[0]:.2f}×, {b[1]:.2f} |" for label, r, a, b in pairs), "",
        "The shortcut is close on busy servers and fails on quiet ones, because the rest of the server keeps drawing power when the GPUs do little. "
        "On the liquid-cooled server the base plus slope is no better than one multiplier. "
        "Rows are not equally independent: the 20-user test and the quiet hours are the same server, and an earlier version of the RTX PRO 6000 readings helped set the slope.", "",
        "## Can a server's own sensor stand in for a meter?", "",
        f"On these servers, yes. Across {len(sensor)} server-hours, the built-in sensor (BMC) read "
        f"{min(sensor):.3f} to {max(sensor):.3f} times the PDU.", "",
        "| Server | Hours | Median BMC ÷ PDU | Lowest | Highest |", "|---|---:|---:|---:|---:|",
        *(f"| {h} | {n} | {m:.4f} | {lo:.4f} | {hi:.4f} |" for h, n, m, lo, hi in sensor_table(data)), "",
        "All three are the same kind of eight-GPU H100 server. Other models need their own check. "
        "The PDU's calibration is not documented, so this shows agreement between two instruments, not accuracy.", "",
        "## A second server, read by its own sensor", "",
        "[Luo et al., version 2, Table III](https://arxiv.org/pdf/2609.29707v2) raised the request rate on a server with two RTX PRO 6000 GPUs. "
        "Qwen3.8-27B ran in BF16 on both and gpt-oss-20b on one. Gramly has no profile for that GPU, so we score with its two nearest.", "",
        "| Model | Requests/s | Server W | J/token | Default ÷ sensor, H100 profile | Default ÷ sensor, B200 profile |", "|---|---:|---:|---:|---:|---:|",
        *(f"| {r['model']} | {r['requests_s']} | {r['server_w']:,} | {r['published_j_per_token']:.3f} | "
          f"{g['h100'][1] / r['published_j_per_token']:.2f} | {g['b200'][1] / r['published_j_per_token']:.2f} |" for r, g in sweep), "",
        f"The default is too low in {sum(g['h100'][1] < r['published_j_per_token'] for r, g in sweep)} of {len(sweep)} cases on the H100 profile and "
        f"{sum(g['b200'][1] < r['published_j_per_token'] for r, g in sweep)} of {len(sweep)} on the B200 one, most of all at the lightest load. "
        "All ten are one system. The paper gives no token lengths, so we assume 500 in and 400 out.", "",
        f"From GPU power, the estimator's conversion gives {min(conv['qwen3.8-27b']):.2f} to {max(conv['qwen3.8-27b']):.2f} times the sensor for Qwen3.8-27B "
        f"and {min(conv['gpt-oss-20b']):.2f} to {max(conv['gpt-oss-20b']):.2f} for gpt-oss-20b. It reads low when the GPUs draw little, because this host draws more than we assume. "
        "Version 1 of the paper informed the conversion, so this is not a fully independent test.", "",
        "Version 2 remeasured the server and replaces the version 1 figures shown here before.", "",
        "## Method and limits", "",
        f"- Power is the sum of six PDU outlets, one per power supply, read every 30 seconds. Hours need {MIN_COVERAGE:.0%} coverage from all six.",
        "- Joules per token divides summed energy by summed output tokens in each group.",
        "- Token counts come from the API usage log. Half-minutes with GPU activity but no logged tokens within five minutes are rare (0.2% of active ones), so little traffic is missing. If another server answered some logged requests, the true energy per token is higher.",
        "- The default is scored per hour at that hour's prompt to output ratio and a 500-token reply. The log does not mark cached prompt tokens, so all are treated as uncached.",
        "- gpt-oss-120B is scored at 4-bit and Qwen3-VL at 8-bit, as published. Scout is scored at 8-bit because it ran on two 80 GB cards. Qwen3-VL uses Qwen3-235B's profile.",
        "- Hours from one server are not independent. This counts as one system.",
        "- No estimator coefficient was changed.", "",
        "Source: [ORFEO dataset](https://doi.org/10.5281/zenodo.19468082), Area Science Park, CC BY 4.0, described in "
        "[arXiv 2611.22160](https://arxiv.org/abs/2611.22160). The [hourly table](../data/orfeo_llm_server.json) is rebuilt from the raw archive with "
        "`python3 scripts/refresh_orfeo.py --source DIR --download --check`.",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = report(load())
    if args.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Light load validation report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
