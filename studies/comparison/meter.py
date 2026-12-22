"""Native forecasts against MLPerf AC at the node, excluding facility overhead."""

from dataclasses import replace
from math import exp, log
from statistics import mean

from scripts.serving_candidate import DEVICES, WORK, baseline
from scripts.validate_candidate import wall_rows


def peer_forecasts(shape, bits):
    import green_ai as green
    from green_ai.registry import _data_path
    from ecologits.impacts.llm import compute_llm_impacts

    # Set PUE to one. Electricity mix factors do not enter the energy result.
    eco = compute_llm_impacts(
        shape.active,
        shape.total,
        shape.output,
        0,
        0,
        0,
        0,
        1,
        0,
        batch_size=64,
        model_quantization_bits=bits,
    )
    registry = green.Registry._from_dir(_data_path(""))
    registry.register(
        "wall-model",
        total_params=shape.total,
        active_params=shape.active if shape.active != shape.total else None,
    )
    hardware = replace(green.DEFAULT_HARDWARE, batch_size=64, quantization_bits=bits)
    estimate = green.Estimator(registry=registry, hardware=hardware).estimate(
        "wall-model", input_tokens=shape.prompt, output_tokens=shape.output, pue=1
    )
    scale = 3_600_000 / shape.output
    return {
        "EcoLogits": eco.energy.value * scale,
        "green-ai": estimate.total.energy_kwh * scale,
    }


def benchmark(saved=None):
    rows = []
    for case, watts, tps in wall_rows():
        shape = WORK[case.workload]
        bits = DEVICES[case.gpu].bits
        spec = dict(
            id=f"{case.gpu}-{case.workload}-{case.mode.lower()}",
            model=shape.name,
            total_b=shape.total,
            active_b=shape.active,
            prompt=shape.prompt,
            output=shape.output,
            bits=bits,
            cap_w=case.cap_w,
        )
        if saved is None:
            peers = peer_forecasts(shape, bits)
        else:
            prior = saved["rows"][len(rows)]
            if prior["spec"] != spec:
                raise SystemExit("Wall inputs changed. Rebuild with --native")
            peers = {k: prior["predictions"][k] for k in ("EcoLogits", "green-ai")}
        measured = watts / tps
        predictions = {"Gramly": baseline(case, batch=64), **peers}
        predictions = {name: round(value, 10) for name, value in predictions.items()}
        errors = {
            name: 100 * (value / measured - 1) for name, value in predictions.items()
        }
        rows.append(
            dict(
                spec=spec,
                ac_w=watts,
                output_tps=tps,
                measured_j_per_token=measured,
                predictions=predictions,
                error_pct=errors,
            )
        )
    scores = {}
    for name in rows[0]["predictions"]:
        ratios = [r["predictions"][name] / r["measured_j_per_token"] for r in rows]
        scores[name] = dict(
            typical_factor=exp(mean(abs(log(x)) for x in ratios)),
            high=sum(x > 1 for x in ratios),
            low=sum(x < 1 for x in ratios),
        )
    return dict(rows=rows, scores=scores)
