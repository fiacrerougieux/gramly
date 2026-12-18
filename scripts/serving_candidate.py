"""Experimental estimates for loaded eight-GPU MLPerf nodes. No production imports of this module."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import math
from statistics import median

import token_carbon as tc


@dataclass(frozen=True)
class Device:
    generation: str
    bw_gbs: float
    peak_tflops: float  # dense, at bits below
    bits: int
    tdp: float


DEVICES = {
    "h100": Device("Hopper", 3350, 1979, 8, 700),
    "h100_nvl": Device("Hopper", 3900, 1670.5, 8, 400),
    "h200": Device("Hopper", 4800, 1979, 8, 700),
    "b200": Device("Blackwell", 8000, 9000, 4, 1000),
    "b300": Device("Blackwell", 8000, 13500, 4, 1200),
}


@dataclass(frozen=True)
class Shape:
    name: str
    total: float
    active: float
    prompt: int
    output: int
    batch: int = 256


# Representative token shapes, independent of the measured rates.
LLAMA = "meta-llama/llama-2-70b"
WORK = {
    "llama2-70b": Shape(LLAMA, 70, 70, 500, 290),
    "llama2-70b-interactive": Shape(LLAMA, 70, 70, 500, 290, 64),
    "mixtral-8x7b": Shape("mistralai/mixtral-8x7b-instruct", 46.7, 12.9, 500, 145),
    "llama3.1-8b": Shape("meta-llama/llama-3.1-8b-instruct", 8, 8, 750, 120),
    "llama3.1-405b": Shape("meta-llama/llama-3.1-405b-instruct", 405, 405, 8192, 650),
}


@dataclass(frozen=True)
class Case:
    gpu: str
    workload: str
    mode: str
    cap_w: float | None = None

    def __post_init__(self):
        if (
            self.gpu not in DEVICES
            or self.workload not in WORK
            or self.mode not in ("Offline", "Server")
        ):
            raise ValueError("Unrecognised benchmark configuration")
        if self.cap_w is not None and not 0 < self.cap_w <= DEVICES[self.gpu].tdp:
            raise ValueError("Invalid board limit")


@dataclass(frozen=True)
class Reference:
    case: Case
    vendor: str
    tokens_s: float

    def __post_init__(self):
        if not math.isfinite(self.tokens_s) or self.tokens_s <= 0:
            raise ValueError("Invalid reference throughput")


def node_watts(case):
    draw = DEVICES[case.gpu].tdp * tc.GPU_LOAD_FRACTION_BAND[1]
    if case.cap_w is not None:
        draw = min(draw, case.cap_w)
    return tc.SERVER_NON_GPU_W + 8 * tc.SERVER_GPU_SLOPE * draw


def ideal_rate(case, batch_scale=1.0, prompt_scale=1.0):
    """Approximate throughput before runtime losses. No target timings or power."""
    x = WORK[case.workload]
    d = DEVICES[case.gpu]
    if not all(math.isfinite(v) and v > 0 for v in (batch_scale, prompt_scale)):
        raise ValueError("Invalid shape scale")
    batch = x.batch * batch_scale
    prompt = x.prompt * prompt_scale
    bpp = tc.QUANT_TO_BYTES[d.bits]
    if x.total == x.active:
        gb = x.total * bpp
    else:
        experts, chosen, _, _ = tc.MOE_ROUTING[x.name]
        gb = tc.moe_weight_gb(x.total, x.active, experts, chosen, bpp, bpp, batch)
    # Assume one-byte K and V elements, half of the BF16 footprint.
    kv_bytes = tc.model_kv_bytes_per_tok(x.name, x.total, x.active) * 0.5
    reads = gb / batch + kv_bytes * (prompt + x.output / 2) / 1e9
    memory_seconds = reads / d.bw_gbs
    compute_seconds = 2 * x.active * 1e9 / (d.peak_tflops * 1e12)
    seconds = max(memory_seconds, compute_seconds) + compute_seconds * prompt / x.output
    return 8 / seconds


def forecast(
    case,
    references,
    *,
    unseen_workload=False,
    unseen_generation=False,
    batch_scale=1.0,
    prompt_scale=1.0,
    scaling="roofline",
):
    """Transfer throughput from other devices only. Equal weight per chip then task then vendor."""
    target = WORK[case.workload]

    def speed(c):
        if scaling == "raw":
            return 1.0
        if scaling == "bandwidth":
            return DEVICES[c.gpu].bw_gbs
        if scaling == "compute":
            return DEVICES[c.gpu].peak_tflops
        if scaling != "roofline":
            raise ValueError("Unknown scaling rule")
        return ideal_rate(c, batch_scale, prompt_scale)

    cells = defaultdict(list)
    for ref in references:
        other = ref.case
        if other.gpu == case.gpu or other.mode != case.mode:
            continue
        if (
            unseen_generation
            and DEVICES[other.gpu].generation == DEVICES[case.gpu].generation
        ):
            continue
        if unseen_workload:
            if WORK[other.workload].name == target.name:
                continue
        elif other.workload != case.workload:
            continue
        cells[other.gpu, other.workload, ref.vendor].append(
            math.log(ref.tokens_s / speed(other))
        )
    if not cells:
        raise ValueError("No compatible independent throughput data")
    tasks = defaultdict(list)
    for (chip, work, _), values in cells.items():
        tasks[chip, work].append(median(values))
    chips = defaultdict(list)
    for (chip, _), values in tasks.items():
        chips[chip].append(median(values))
    efficiency = math.exp(median(median(group) for group in chips.values()))
    return speed(case) * efficiency


def estimate(case, references, **options):
    """Forecast joules per output token. Requires no target rate or meter data."""
    return node_watts(case) / forecast(case, references, **options)


def with_rate(case, tokens_s):
    """Conditional accounting estimate when aggregate output rate is already known."""
    if not math.isfinite(tokens_s) or tokens_s <= 0:
        raise ValueError("Expected positive aggregate output tokens/s")
    return node_watts(case) / tokens_s


def baseline(case, batch=None):
    x = WORK[case.workload]
    device = DEVICES[case.gpu]
    ls, _ = tc.model_context_profile(x.name, x.total, x.active)
    sec = tc._pred_duration_s(x.active, x.output, x.prompt, 0, device.bits, ls)
    # Same H100 proxy as the existing regression test for the NVL variant.
    hw = "h100" if case.gpu == "h100_nvl" else case.gpu
    est = tc.estimate_it_energy(
        x.name,
        None,
        x.total,
        x.active,
        x.output,
        x.prompt,
        0,
        sec,
        device.bits,
        "user",
        False,
        hardware=hw,
        apply_idle=False,
        batch=batch,
    )
    return est["it_wh_mid"] * 3600 / x.output
