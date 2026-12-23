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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402

DATA = ROOT / "data/orfeo_llm_server.json"
SENSOR_DATA = ROOT / "data/server_sensor_power.json"
ENGINE_DATA = ROOT / "data/engine_sensor_power.json"
REPORT = ROOT / "reports/Light load validation.md"
MIN_COVERAGE = 0.9
EDGES = (0, 1, 3, 10, 30, 100, 300, math.inf)
# Below this rate, energy above idle is within the noise of the idle reading.
MIN_EXTRA_RATE = 30
# Estimator name, total and active billions of parameters, weight bits. Qwen3-VL uses the text model as a proxy.
# Scout ran on two 80 GB cards, so its weights were at most 8-bit. gpt-oss ships as 4-bit.
SHAPES = {
    "gpt_oss_120b": ("openai/gpt-oss-120b", 117.0, 5.1, 4),
    "qwen3_vl_235b": ("qwen/qwen3-235b-a22b", 235.0, 22.0, 8),
    "llama4_scout": ("meta-llama/llama-4-scout", 109.0, 17.0, 8),
}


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


def predict(tokens: dict[str, list[int]], idle: bool = False) -> tuple[float, float, float]:
    """Default low, mid and high server joules for one hour of traffic."""
    total = [0.0, 0.0, 0.0]
    for key, (prompt, out) in tokens.items():
        name, params, active, bits = SHAPES[key]
        ls, _ = tc.model_context_profile(name, params, active)
        # Requests are pooled per hour, so score a 500-token reply at the hour's prompt ratio.
        reply, ask = 500, 500 * prompt / out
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
    """Luo et al. arrival-rate sweep against the default, with the two nearest GPU profiles."""
    result = []
    name, params, reply, ask = "qwen/qwen3.8-27b", 27.0, 400, 500
    ls, _ = tc.model_context_profile(name, params, params)
    for row in json.loads(SENSOR_DATA.read_text(encoding="utf-8"))["rows"]:
        guesses = {}
        for gpu in ("h100", "b200"):
            est = tc.estimate_it_energy(name, None, params, params, reply, ask, 0, tc._pred_duration_s(params, reply, ask, 0, 16, ls),
                                        16, "user", False, hardware=gpu, apply_idle=False)
            guesses[gpu] = tuple(est["it_wh_" + q] * 3600 / reply for q in ("low", "mid", "high"))
        result.append((row, guesses))
    return result


def server_from_gpu(gpu_w: float, n_gpus: int = 8) -> float:
    """The estimator's conversion from the power of all GPUs to whole-server power."""
    return tc.SERVER_NON_GPU_W * n_gpus / 8 + tc.SERVER_GPU_SLOPE * gpu_w


def engine_check() -> list[dict]:
    """Four serving engines on one two-GPU server: predicted against sensed server watts."""
    data = json.loads(ENGINE_DATA.read_text(encoding="utf-8"))
    return [{**r, "predicted_w": server_from_gpu(r["gpu_w"], data["_meta"]["n_gpus"]),
             "implied_tokens": r["published_j_per_response"] / r["published_j_per_token"]} for r in data["rows"]]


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
    odd = [r for r in engines if r["implied_tokens"] > 2000]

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
        f"The default estimate for the same traffic is {month['mid']:.1f}, or {month['ratio']:.0%} of the reading. "
        f"The server had no requests in {len(hours) - len(active)} of those hours and still drew about {base:,.0f} W.", "",
        "This is the reverse of the [benchmark result](MLPerf%20power%20validation.md), where busy servers used about a quarter of the default. "
        "Load decides the direction of the error.", "",
        "**This is one server at one research centre.** It kept three large models loaded for a few users. Do not read it as typical of commercial APIs.", "",
        "## Energy per token against load", "",
        *table(top), "",
        f"From the lightest to the busiest group, server power rises by {top[-1][1]['watts'] / top[0][1]['watts'] - 1:.0%}. "
        "Energy per token falls because the same power is shared among more tokens.", "",
        "Whole-server energy includes GPUs holding the other models. Energy above idle removes the "
        f"{base:,.0f} W idle draw, so it shows only what the requests added. "
        f"It is omitted below {MIN_EXTRA_RATE} tokens/s, where it is smaller than the variation in idle power "
        f"({min(idle):,.0f} to {max(idle):,.0f} W).", "",
        "## gpt-oss-120B alone", "",
        "These hours have at least 99% of output from one model. The other two models are loaded but nearly idle.", "",
        *table(bins(hours, base, "gpt_oss_120b")), "",
        "Qwen3-VL and Llama 4 Scout have too few single-model hours for a curve.", "",
        "## Totals", "",
        "| Period | Hours | Measured J/token | Default | Default with idle allowance |", "|---|---:|---:|---:|---:|",
        f"| All metered hours | {month['hours']} | {month['measured']:.1f} | {month['mid']:.1f} | {with_idle:.1f} |",
        f"| Hours with requests | {busy['hours']} | {busy['measured']:.1f} | {busy['mid']:.1f} | {with_idle:.1f} |", "",
        "The idle allowance is the estimator's fleet average. It was never meant for a server this quiet.", "",
        "## Server power from GPU power", "",
        f"The estimator converts GPU power to server power as {tc.SERVER_NON_GPU_W:,.0f} W plus {tc.SERVER_GPU_SLOPE} times GPU power. "
        f"Applied to the logged GPU readings, it gives **{stats.median(host):.3f} times** the meter at the median hour "
        f"(range {min(host):.2f} to {max(host):.2f}). These readings were not used to fit it. "
        "So the shortfall above comes from how idle time and load are shared among tokens, not from this conversion.", "",
        "### The same conversion on a two-GPU server", "",
        "[Niu et al., HotCarbon 2025](https://hotcarbon.org/assets/2025/paper-11.pdf) ran Llama 3.1 8B on two H100s with four serving engines. "
        f"From GPU power alone, the conversion gives {min(fit):.2f} to {max(fit):.2f} times the server's own sensor.", "",
        "| Engine | GPU W | Server W, sensor | Server W, estimator | Estimator ÷ sensor |", "|---|---:|---:|---:|---:|",
        *(f"| {r['engine']} | {r['gpu_w']:,.0f} | {r['server_w']:,.0f} | {r['predicted_w']:,.0f} | {r['predicted_w'] / r['server_w']:.2f} |" for r in engines), "",
        "This is one server, so it counts once. The paper does not say whether its sensor reads AC input or how accurate it is.", "",
        "**We use only the watts from this paper.** Its energy per response divided by its energy per token gives "
        + " and ".join(f"{r['implied_tokens']:,.0f} tokens for {r['engine']}" for r in odd)
        + ", though the test was set to 2,000. We cannot score its joules per token until that is explained.", "",
        "## Can a server's own sensor stand in for a meter?", "",
        f"On these servers, yes. Across {len(sensor)} server-hours, the built-in sensor (BMC) read "
        f"{min(sensor):.3f} to {max(sensor):.3f} times the PDU.", "",
        "| Server | Hours | Median BMC ÷ PDU | Lowest | Highest |", "|---|---:|---:|---:|---:|",
        *(f"| {h} | {n} | {m:.4f} | {lo:.4f} | {hi:.4f} |" for h, n, m, lo, hi in sensor_table(data)), "",
        "All three are the same kind of eight-GPU H100 server. Other models need their own check. "
        "The PDU's calibration is not documented, so this shows agreement between two instruments, not accuracy.", "",
        "## A second server, read by its own sensor", "",
        "[Luo et al., Table 2](https://arxiv.org/html/2609.29707v1) raised the request rate on two RTX PRO 6000 GPUs running Qwen3.8-27B in BF16. "
        "Gramly has no profile for that GPU, so we score with its two nearest.", "",
        "| Requests/s | Server W | J/token | Default ÷ sensor, H100 profile | Default ÷ sensor, B200 profile |", "|---:|---:|---:|---:|---:|",
        *(f"| {r['requests_s']} | {r['server_w']:,} | {r['server_w'] / r['tokens_s']:.3f} | "
          f"{g['h100'][1] / (r['server_w'] / r['tokens_s']):.2f} | {g['b200'][1] / (r['server_w'] / r['tokens_s']):.2f} |" for r, g in sensor_sweep()), "",
        "The default is too low at every rate, most of all at the lightest. The five rates are one system. "
        "The paper gives no token lengths, so we assume 500 in and 400 out. "
        "The estimator's server-power slope was informed by this sweep, so it is not a fully independent test.", "",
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
