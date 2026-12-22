"""Optional estimator adapters. No import-time dependency on external estimators."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import report
import token_carbon as tc


@dataclass(frozen=True)
class Request:
    model: str
    prompt: int
    output: int
    cached: int = 0
    provider: str | None = None
    created: str | None = None
    reasoning: int = 0
    writes: int = 0

    def __post_init__(self):
        counts = self.prompt, self.output, self.cached, self.reasoning, self.writes
        if any(type(n) is not int or n < 0 for n in counts) or not self.output:
            raise ValueError(
                "Require nonnegative token counts and a completed generation"
            )
        if self.cached + self.writes > self.prompt or self.reasoning > self.output:
            raise ValueError("Token subsets exceed totals")

    @classmethod
    def read(cls, response, provider=None):
        gen, extra = tc.normalize_response(response, provider=provider)
        details = extra.get("prompt_tokens_details") or {}
        return cls(
            gen["model"],
            gen.get("native_tokens_prompt", gen.get("tokens_prompt")),
            gen.get("native_tokens_completion", gen.get("tokens_completion")),
            gen.get("native_tokens_cached") or 0,
            gen.get("provider_name"),
            gen.get("created_at"),
            gen.get("native_tokens_reasoning") or 0,
            details.get("cache_write_tokens") or 0,
        )

    def response(self):
        return dict(
            model=self.model,
            created=self.created,
            usage=dict(
                prompt_tokens=self.prompt,
                completion_tokens=self.output,
                prompt_tokens_details=dict(
                    cached_tokens=self.cached, cache_write_tokens=self.writes
                ),
                completion_tokens_details=dict(reasoning_tokens=self.reasoning),
            ),
        )


def gramly(r, batch=None):
    if batch is None:
        e = report.estimate_response(r.response(), provider=r.provider, offline=True)
        if "err" in e:
            raise ValueError(e["err"])
        return dict(
            wh=e["wh_mid"],
            band=[e["wh_lo"], e["wh_hi"]],
            operational_g=e["mid"],
            embodied_g=e["emb"],
            hardware=e["hardware_class"],
            method=e["energy_method"],
            size=e["size_pairs"],
            pue=e["pue"],
        )
    f = tc.footprint_from_response(
        r.response(),
        provider=r.provider,
        offline=True,
        hardware="h100",
        batch=batch,
        quantization="fp16",
        pue=1.2,
    )
    return dict(
        wh=f.energy_wh,
        band=[f.energy_wh_low, f.energy_wh_high],
        hardware=f.provenance["hardware_class"],
        method=f.provenance["energy_method"],
        prefill_wh=f.prefill_wh,
        active_decode_it_wh=(f.energy_wh - f.prefill_wh) / f.pue / f.idle_overhead,
        pue=f.pue,
        batch=f.provenance["batch"],
    )


def bounds(value):
    if hasattr(value, "lo"):
        return [value.lo, value.hi]
    if hasattr(value, "min"):
        return [value.min, value.max]
    return [value, value]


def impact(energy, usage, embodied, batch):
    band = [1000 * v for v in bounds(energy)]
    result = dict(wh=sum(band) / 2, band=band)
    if batch is None:
        result.update(
            operational_g=500 * sum(bounds(usage)),
            embodied_g=500 * sum(bounds(embodied)),
        )
    return result


def ecologits(r, batch=None):
    from ecologits.estimations.text import text_impacts
    from ecologits.impacts.llm import compute_llm_impacts

    if batch is None:
        e = text_impacts(
            r.model,
            r.prompt,
            r.output,
            cache_read_tokens=r.cached,
            cache_write_tokens=r.writes,
        )
        if e.errors:
            return {"unsupported": [x.code for x in e.errors]}
    else:
        total, active = tc.MODELS[r.model]
        # Energy only. None of the electricity factors enter request energy.
        e = compute_llm_impacts(
            active, total, r.output, 0, 0, 0, 0, 1.2, 0, batch_size=batch
        )
    return impact(e.energy.value, e.usage.gwp.value, e.embodied.gwp.value, batch)


@lru_cache
def green_engine(model, batch):
    import green_ai as g
    from green_ai.registry import _data_path

    registry = g.Registry._from_dir(_data_path(""))
    if batch:
        registry.register("controlled-dense", total_params=tc.MODELS[model][0])
    return g.Estimator(
        registry=registry, hardware=replace(g.DEFAULT_HARDWARE, batch_size=batch or 64)
    )


def green(r, batch=None):
    import green_ai as g

    if batch is None:
        try:
            e = green_engine(None, None).estimate(
                r.model,
                input_tokens=r.prompt,
                output_tokens=r.output,
                cached_tokens=r.cached,
            )
        except g.ModelNotFoundError:
            return {"unsupported": "model absent from green-ai registry"}
    else:
        engine = green_engine(r.model, batch)
        e = engine.estimate(
            "controlled-dense",
            input_tokens=r.prompt,
            output_tokens=r.output,
            cached_tokens=r.cached,
            pue=1.2,
        )
    t = e.total
    return dict(
        impact(t.energy_kwh, t.gwp_usage, t.gwp_embodied, batch),
        alpha=e.prefill_model.alpha,
        cached_factor=e.prefill_model.cached_factor,
    )


def law(r, batch):
    """Dense H100 decode sensitivity only. No inference of actual serving speed."""
    total, active = tc.MODELS[r.model]
    time_j, j = tc.token_energy_time_sensitivity(
        50,
        {"h100": 1.0},
        1,
        batch,
        total,
        active,
        16,
        tc.model_kv_bytes_per_tok(r.model, total, active),
        r.prompt + r.output / 2,
    )
    return dict(
        decode_it_wh=j * r.output / 3600,
        time_wh=time_j * r.output / 3600,
        tps=50,
        gpus=1,
    )


def decode_pair(r, batch, gram):
    actual = law(r, batch)
    blank = replace(r, prompt=0, cached=0)
    base = (
        gramly(blank, batch)["active_decode_it_wh"] - law(blank, batch)["decode_it_wh"]
    )
    delta = gram["active_decode_it_wh"] - actual["decode_it_wh"]
    return dict(
        actual,
        gramly_minus_law_percent=100 * delta / actual["decode_it_wh"],
        context_gap_wh=delta - base,
        residual_wh=base,
    )


ADAPTERS = {"Gramly": gramly, "EcoLogits": ecologits, "green-ai": green}


def compare(response, estimators=("Gramly",), provider=None, *, explain_gap=False):
    """Run selected estimators on one finalized response. Never retain message text."""
    r = Request.read(response, provider)
    if explain_gap:
        results = {name: profile(ADAPTERS[name], r, None) for name in estimators}
        return dict(results=results, pairs=explain(results))
    return {name: ADAPTERS[name](r) for name in estimators}


def litellm_callback(sink, estimators=("Gramly",)):
    from litellm.integrations.custom_logger import CustomLogger

    class Callback(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            sink(compare(response_obj, estimators))

        async def async_log_success_event(
            self, kwargs, response_obj, start_time, end_time
        ):
            self.log_success_event(kwargs, response_obj, start_time, end_time)

    return Callback()


def profile(adapter, request, batch):
    actual = adapter(request, batch)
    if "unsupported" in actual:
        return actual
    cold = replace(request, cached=0)
    blank = replace(cold, prompt=0, writes=0)
    cold_wh = adapter(cold, batch)["wh"] if request.cached else actual["wh"]
    base = adapter(blank, batch)["wh"]
    effects = dict(prompt_wh=cold_wh - base, cache_wh=actual["wh"] - cold_wh)
    if batch:
        effects["batch_wh"] = base - adapter(blank, 16)["wh"]
    return dict(actual, **effects)


def explain(results):
    pairs = []
    for (a, x), (b, y) in combinations(results.items(), 2):
        if "wh" not in x or not y.get("wh"):
            continue
        delta = x["wh"] - y["wh"]
        drivers = {
            k: x[k] - y[k]
            for k in ("prompt_wh", "cache_wh", "batch_wh")
            if k in x and k in y
        }
        drivers["residual_wh"] = delta - sum(drivers.values())
        pairs.append(
            dict(a=a, b=b, percent=100 * delta / y["wh"], delta_wh=delta, **drivers)
        )
    return pairs
