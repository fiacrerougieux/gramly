"""OpenTelemetry GenAI & OpenInference span enrichment for grams-per-token (Gramly).

Zero-dependency (standard library only), duck-typed integration for any OpenTelemetry Python
pipeline (``opentelemetry-sdk``, Arize Phoenix, Langfuse, OpenLLMetry, Grafana Tempo).

Supports both OpenTelemetry GenAI semantic conventions (v1.27-v1.37+, including both
``gen_ai.system`` / ``gen_ai.provider.name`` and ``gen_ai.usage.cache_read.input_tokens`` /
``gen_ai.usage.cache_read_input_tokens``) and OpenInference attributes (``llm.model_name``,
``llm.token_count.*``).

Usage with ``opentelemetry-sdk``::

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from grams_per_token.otel import CarbonSpanExporter, CarbonSpanProcessor

    provider = TracerProvider()
    # Option 1 (works on all OTel SDK versions): wrap any SpanExporter
    provider.add_span_processor(
        BatchSpanProcessor(CarbonSpanExporter(ConsoleSpanExporter()))
    )
    # Option 2 (OTel SDK >= 1.29 on_ending, or local summary callback):
    carbon = CarbonSpanProcessor()
    provider.add_span_processor(carbon)

All estimates are offline by default (annual grid averages, zero network calls) and represent
modelled scenarios with explicit low/mid/high sensitivity bands, not wall-plug measurements.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import report
    from . import token_carbon as tc
else:  # run from a checkout
    import report
    import token_carbon as tc

__all__ = [
    "OTEL_PROVIDER_MAP",
    "extract_gen_ai_usage",
    "carbon_attributes",
    "footprint_from_span_attributes",
    "enrich_span",
    "CarbonSpanProcessor",
    "CarbonSpanExporter",
]

# Map OpenTelemetry `gen_ai.provider.name` / `gen_ai.system` and OpenInference `llm.provider`
# identifiers onto provider names recognised by data/provider_zones.json.
OTEL_PROVIDER_MAP: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "aws.bedrock": "Amazon Bedrock",
    "aws_bedrock": "Amazon Bedrock",
    "bedrock": "Amazon Bedrock",
    "amazon_bedrock": "Amazon Bedrock",
    "gcp.vertex_ai": "Google",
    "vertex_ai": "Google",
    "vertexai": "Google",
    "google_vertex": "Google",
    "gcp.gemini": "Google AI Studio",
    "google": "Google AI Studio",
    "google_genai": "Google AI Studio",
    "gemini": "Google AI Studio",
    "azure.ai.openai": "Azure",
    "azure.ai.inference": "Azure",
    "az.ai.openai": "Azure",
    "azure": "Azure",
    "cohere": "Cohere",
    "mistral_ai": "Mistral",
    "mistralai": "Mistral",
    "mistral": "Mistral",
    "deepseek": "DeepSeek",
    "fireworks": "Fireworks",
    "together": "Together",
    "groq": "Groq",
    "cerebras": "Cerebras",
    "deepinfra": "DeepInfra",
    "openrouter": "OpenRouter",
    "xai": "xAI",
    "x_ai": "xAI",
    "perplexity": "Perplexity",
}


def _nonneg_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        n = int(val)
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def _first_str(attrs: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        v = attrs.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _first_int(attrs: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for k in keys:
        if k in attrs:
            n = _nonneg_int(attrs.get(k))
            if n is not None:
                return n
    return None


def _map_provider(raw: str | None) -> str | None:
    if not raw:
        return None
    key = raw.strip().lower()
    if key in OTEL_PROVIDER_MAP:
        return OTEL_PROVIDER_MAP[key]
    return raw.strip()


def _span_duration_ms(span: Any) -> float | None:
    start_ns = getattr(span, "start_time", None)
    end_ns = getattr(span, "end_time", None)
    if isinstance(start_ns, (int, float)) and isinstance(end_ns, (int, float)) and end_ns > start_ns:
        ms = (float(end_ns) - float(start_ns)) / 1_000_000.0
        if math.isfinite(ms) and ms > 0:
            return ms
    return None


def _read_span_attributes(span: Any) -> Mapping[str, Any]:
    attrs = getattr(span, "attributes", None)
    if isinstance(attrs, Mapping):
        return attrs
    priv = getattr(span, "_attributes", None)
    if isinstance(priv, Mapping):
        return priv
    return {}


def extract_gen_ai_usage(
    attributes: Mapping[str, Any],
    *,
    duration_ms: float | None = None,
    provider: str | None = None,
) -> dict[str, Any] | None:
    """Normalise OpenTelemetry GenAI or OpenInference span attributes into a ``footprint()`` dict.

    Returns ``None`` when the span does not carry an LLM model name or has zero tokens.
    """
    if not isinstance(attributes, Mapping):
        return None
    if attributes.get("gen_ai.operation.name") in ("invoke_agent", "create_agent", "execute_tool"):
        return None  # these add up the model calls below them, which have spans of their own

    model = _first_str(
        attributes,
        (
            "gen_ai.response.model",
            "gen_ai.request.model",
            "llm.model_name",
        ),
    )
    if not model:
        return None

    t_in = _first_int(
        attributes,
        (
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.prompt_tokens",
            "llm.token_count.prompt",
        ),
    ) or 0
    t_out = _first_int(
        attributes,
        (
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.completion_tokens",
            "llm.token_count.completion",
        ),
    ) or 0
    t_cached = _first_int(
        attributes,
        (
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_read_input_tokens",
            "llm.token_count.prompt_details.cache_read",
        ),
    )
    t_cache_write = _first_int(
        attributes,
        (
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.cache_creation_input_tokens",
            "llm.token_count.prompt_details.cache_write",
        ),
    )
    t_reasoning = _first_int(
        attributes,
        (
            "gen_ai.usage.reasoning_tokens",
            "gen_ai.usage.output_tokens.reasoning",
            "llm.token_count.completion_details.reasoning",
        ),
    ) or 0

    # Anthropic-style instrumentors sometimes report non-cached input_tokens separately from
    # cache_read + cache_creation. Ensure native_tokens_prompt covers cached tokens when needed.
    total_prompt = t_in
    cache_tokens = (t_cached or 0) + (t_cache_write or 0)
    if total_prompt < cache_tokens:
        total_prompt = t_in + cache_tokens

    if total_prompt <= 0 and t_out <= 0 and t_reasoning <= 0:
        return None

    raw_provider = provider or _first_str(
        attributes,
        (
            "gen_ai.provider.name",
            "gen_ai.system",
            "llm.provider",
        ),
    )
    mapped_provider = _map_provider(raw_provider)

    gen: dict[str, Any] = {
        "model": model,
        "native_tokens_prompt": total_prompt,
        "native_tokens_completion": t_out,
    }
    if mapped_provider:
        gen["provider_name"] = mapped_provider
    if t_cached is not None:
        gen["native_tokens_cached"] = t_cached
    if t_cache_write is not None:
        gen["native_tokens_cache_write"] = t_cache_write
    if t_reasoning > 0:
        gen["native_tokens_reasoning"] = t_reasoning
    if duration_ms is not None and math.isfinite(duration_ms) and duration_ms > 0:
        gen["generation_time"] = duration_ms

    region = _first_str(attributes, ("cloud.region", "gen_ai.server.region", "server.region"))
    if region:
        gen["data_region"] = region
    return gen


def carbon_attributes(
    fp: tc.Footprint,
    *,
    prefix: str = "gramly",
    size_assumed: bool = False,
) -> dict[str, str | float | int | bool]:
    """Convert a ``Footprint`` into flat, OTel-primitive-safe span attributes.

    Operational and embodied emissions are emitted separately alongside the combined mid-point
    so dashboards can show uncertainty bands and never mistake modelled estimates for meters.
    """
    pfx = prefix.rstrip(".")
    zone_codes = sorted({str(z.get("zone", "")) for z in fp.zones if z.get("zone")})
    out: dict[str, str | float | int | bool] = {
        f"{pfx}.co2e.operational_g_low": round(fp.usage_g_low, 6),
        f"{pfx}.co2e.operational_g_mid": round(fp.usage_g_mid, 6),
        f"{pfx}.co2e.operational_g_high": round(fp.usage_g_high, 6),
        f"{pfx}.co2e.embodied_g": round(fp.embodied_g, 6),
        f"{pfx}.co2e.total_g_mid": round(fp.usage_g_mid + fp.embodied_g, 6),
        f"{pfx}.energy.method": str(fp.provenance.get("energy_method", "unknown")),
        f"{pfx}.energy.meter_boundary": str(fp.provenance.get("meter_boundary", "unknown")),
        f"{pfx}.energy.wh": round(fp.energy_wh, 6),
        f"{pfx}.energy.wh_low": round(fp.energy_wh_low, 6),
        f"{pfx}.energy.wh_high": round(fp.energy_wh_high, 6),
        f"{pfx}.location.confidence": str(fp.location_confidence),
        f"{pfx}.grid.zones": ",".join(zone_codes),
        f"{pfx}.pue": round(fp.pue, 4),
        f"{pfx}.model.size_assumed": bool(size_assumed),
        f"{pfx}.estimator.version": tc.__version__,
        f"{pfx}.estimator.is_modelled": True,
    }
    if fp.g_per_out_token_mid is not None:
        out[f"{pfx}.co2e.g_per_output_token_mid"] = round(fp.g_per_out_token_mid, 8)
    for case in fp.load_scenarios():
        out[f"{pfx}.co2e.load.{case['key']}_g_low"] = round(case["usage_g_low"], 6)
        out[f"{pfx}.co2e.load.{case['key']}_g_high"] = round(case["usage_g_high"], 6)
    if fp.grid_factor:
        mid_ef = fp.grid_factor.get("g_per_kwh_mid")
        if isinstance(mid_ef, (int, float)) and math.isfinite(mid_ef):
            out[f"{pfx}.grid.intensity_g_per_kwh_mid"] = round(float(mid_ef), 3)
    return out


def _canonicalize_model_for_gen(gen: dict[str, Any]) -> str:
    raw_model = str(gen.get("model") or "")
    provider = gen.get("provider_name")
    try:
        norm_gen, _ = tc.normalize_response(
            {"model": raw_model, "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            provider=str(provider) if provider else None,
        )
        return str(norm_gen.get("model") or raw_model)
    except ValueError:
        return raw_model


def _estimate_with_optional_closed_size(
    gen: dict[str, Any],
    *,
    offline: bool,
    allow_closed_size_assumptions: bool,
    footprint_kwargs: dict[str, Any],
) -> tuple[tc.Footprint, bool]:
    canon_model = _canonicalize_model_for_gen(gen)
    gen_norm = {**gen, "model": canon_model}
    try:
        return tc.footprint(gen_norm, offline=offline, **footprint_kwargs), False
    except ValueError:
        if not allow_closed_size_assumptions:
            raise
        if "total_b" in footprint_kwargs or "active_b" in footprint_kwargs:
            raise
        tier = report.size_tier(canon_model)
        pairs = report.tier_pairs(tier, canon_model)
        runs = {
            k: tc.footprint(
                gen_norm,
                total_b=p[0],
                active_b=p[1],
                size_scenario=True,
                offline=offline,
                **footprint_kwargs,
            )
            for k, p in pairs.items()
        }
        widened = report.combine_size_runs(runs)
        widened.notes = [*widened.notes, f"Closed model size assumed from tier '{tier}' (data/closed_model_sizes.json)."]
        return widened, True


def footprint_from_span_attributes(
    attributes: Mapping[str, Any],
    *,
    duration_ms: float | None = None,
    provider: str | None = None,
    offline: bool = True,
    allow_closed_size_assumptions: bool = False,
    raise_on_error: bool = False,
    **footprint_kwargs: Any,
) -> tc.Footprint | None:
    """Estimate a ``Footprint`` from OpenTelemetry GenAI or OpenInference span attributes.

    Returns ``None`` for non-LLM spans, or when a model cannot be estimated (for example a
    closed model without ``total_b``/``active_b`` and ``allow_closed_size_assumptions=False``)
    unless ``raise_on_error=True``.
    """
    gen = extract_gen_ai_usage(attributes, duration_ms=duration_ms, provider=provider)
    if gen is None:
        return None
    try:
        fp, _ = _estimate_with_optional_closed_size(
            gen,
            offline=offline,
            allow_closed_size_assumptions=allow_closed_size_assumptions,
            footprint_kwargs=footprint_kwargs,
        )
        return fp
    except ValueError:
        if raise_on_error:
            raise
        return None


def enrich_span(
    span: Any,
    *,
    provider: str | None = None,
    offline: bool = True,
    prefix: str = "gramly",
    allow_closed_size_assumptions: bool = False,
    raise_on_error: bool = False,
    **footprint_kwargs: Any,
) -> tc.Footprint | None:
    """Compute carbon attributes from a duck-typed OTel ``Span`` and attach them via ``set_attribute``."""
    attrs = _read_span_attributes(span)
    gen = extract_gen_ai_usage(attrs, duration_ms=_span_duration_ms(span), provider=provider)
    if gen is None:
        return None
    try:
        fp, assumed = _estimate_with_optional_closed_size(
            gen,
            offline=offline,
            allow_closed_size_assumptions=allow_closed_size_assumptions,
            footprint_kwargs=footprint_kwargs,
        )
    except ValueError:
        if raise_on_error:
            raise
        return None

    cattrs = carbon_attributes(fp, prefix=prefix, size_assumed=assumed)
    setter = getattr(span, "set_attribute", None)
    if callable(setter):
        for k, v in cattrs.items():
            setter(k, v)
    return fp


class _EnrichedSpanProxy:
    """Read-only proxy wrapping an immutable OTel ``ReadableSpan`` with extra carbon attributes."""

    def __init__(self, wrapped: Any, extra_attributes: Mapping[str, Any]) -> None:
        self._wrapped = wrapped
        merged = dict(_read_span_attributes(wrapped))
        merged.update(extra_attributes)
        self._merged_attributes = merged

    @property
    def attributes(self) -> Mapping[str, Any]:
        return self._merged_attributes

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class CarbonSpanProcessor:
    """Duck-typed OpenTelemetry ``SpanProcessor`` that enriches LLM spans with CO2e estimates.

    Implements ``on_start``, ``on_ending`` (OTel Python SDK >= 1.29), ``on_end``, ``shutdown``,
    and ``force_flush`` without requiring ``opentelemetry-sdk`` at import time.
    """

    def __init__(
        self,
        *,
        offline: bool = True,
        prefix: str = "gramly",
        provider: str | None = None,
        allow_closed_size_assumptions: bool = False,
        on_footprint: Callable[[Any, tc.Footprint, dict[str, str | float | int | bool]], None] | None = None,
        footprint_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.offline = offline
        self.prefix = prefix
        self.provider = provider
        self.allow_closed_size_assumptions = allow_closed_size_assumptions
        self.on_footprint = on_footprint
        self.footprint_kwargs = dict(footprint_kwargs or {})
        self._enriched_ids: set[int] = set()
        self._spans_enriched = 0
        self._skipped: dict[str, int] = {}
        self._usage_g_low = 0.0
        self._usage_g_mid = 0.0
        self._usage_g_high = 0.0
        self._embodied_g = 0.0
        self._energy_wh = 0.0

    def _process(self, span: Any, *, mutate: bool) -> tc.Footprint | None:
        sid = id(span)
        if sid in self._enriched_ids:
            return None
        attrs = _read_span_attributes(span)
        # Skip if already enriched (e.g., via manual enrich_span() or on_ending()).
        if f"{self.prefix.rstrip('.')}.co2e.operational_g_mid" in attrs:
            self._enriched_ids.add(sid)
            return None
        gen = extract_gen_ai_usage(attrs, duration_ms=_span_duration_ms(span), provider=self.provider)
        if gen is None:
            return None
        try:
            fp, assumed = _estimate_with_optional_closed_size(
                gen,
                offline=self.offline,
                allow_closed_size_assumptions=self.allow_closed_size_assumptions,
                footprint_kwargs=self.footprint_kwargs,
            )
        except ValueError:
            self._enriched_ids.add(sid)  # on_end follows on_ending for the same span: count it once
            model = str(gen["model"])
            self._skipped[model] = self._skipped.get(model, 0) + 1
            return None

        cattrs = carbon_attributes(fp, prefix=self.prefix, size_assumed=assumed)
        if mutate:
            setter = getattr(span, "set_attribute", None)
            if callable(setter):
                for k, v in cattrs.items():
                    setter(k, v)
        self._enriched_ids.add(sid)
        self._spans_enriched += 1
        self._usage_g_low += fp.usage_g_low
        self._usage_g_mid += fp.usage_g_mid
        self._usage_g_high += fp.usage_g_high
        self._embodied_g += fp.embodied_g
        self._energy_wh += fp.energy_wh
        if self.on_footprint is not None:
            self.on_footprint(span, fp, cattrs)
        return fp

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        return None

    def on_ending(self, span: Any) -> None:
        """OTel SDK >= 1.29 hook called while ``span`` is still mutable right before export."""
        self._process(span, mutate=True)

    # OTel SDK 1.29-1.30 also invokes private `_on_ending` on processors that define it.
    def _on_ending(self, span: Any) -> None:
        self.on_ending(span)

    def on_end(self, span: Any) -> None:
        self._process(span, mutate=False)
        self._enriched_ids.discard(id(span))

    def summary(self) -> dict[str, Any]:
        """Return cumulative modelled CO2e and energy totals observed by this processor.

        The totals leave out ``spans_skipped``: LLM spans with no estimate, usually because the maker does not
        publish the model's size. A zero total with skipped spans means unknown, not zero emissions.
        """
        return {
            "spans_enriched": self._spans_enriched,
            "spans_skipped": sum(self._skipped.values()),
            "skipped_models": dict(self._skipped),
            "usage_g_low": round(self._usage_g_low, 6),
            "usage_g_mid": round(self._usage_g_mid, 6),
            "usage_g_high": round(self._usage_g_high, 6),
            "embodied_g": round(self._embodied_g, 6),
            "total_g_mid": round(self._usage_g_mid + self._embodied_g, 6),
            "energy_wh": round(self._energy_wh, 6),
            "is_modelled": True,
        }

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True

    def shutdown(self) -> None:
        self._enriched_ids.clear()


class CarbonSpanExporter:
    """Wrapper ``SpanExporter`` that injects ``gramly.*`` attributes before delegating to ``exporter``.

    Works across all OpenTelemetry Python SDK versions by wrapping immutable ``ReadableSpan``
    objects with a lightweight attribute proxy before calling ``exporter.export(spans)``.
    """

    def __init__(
        self,
        exporter: Any,
        *,
        offline: bool = True,
        prefix: str = "gramly",
        provider: str | None = None,
        allow_closed_size_assumptions: bool = False,
        footprint_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._exporter = exporter
        self.offline = offline
        self.prefix = prefix
        self.provider = provider
        self.allow_closed_size_assumptions = allow_closed_size_assumptions
        self.footprint_kwargs = dict(footprint_kwargs or {})

    def export(self, spans: Sequence[Any]) -> Any:
        enriched: list[Any] = []
        sentinel = f"{self.prefix.rstrip('.')}.co2e.operational_g_mid"
        for span in spans:
            attrs = _read_span_attributes(span)
            if sentinel in attrs:
                enriched.append(span)
                continue
            gen = extract_gen_ai_usage(attrs, duration_ms=_span_duration_ms(span), provider=self.provider)
            if gen is None:
                enriched.append(span)
                continue
            try:
                fp, assumed = _estimate_with_optional_closed_size(
                    gen,
                    offline=self.offline,
                    allow_closed_size_assumptions=self.allow_closed_size_assumptions,
                    footprint_kwargs=self.footprint_kwargs,
                )
            except ValueError:
                enriched.append(span)
                continue
            enriched.append(_EnrichedSpanProxy(span, carbon_attributes(fp, prefix=self.prefix, size_assumed=assumed)))
        return self._exporter.export(enriched)

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        fn = getattr(self._exporter, "force_flush", None)
        return bool(fn(timeout_millis)) if callable(fn) else True

    def shutdown(self) -> None:
        fn = getattr(self._exporter, "shutdown", None)
        if callable(fn):
            fn()
