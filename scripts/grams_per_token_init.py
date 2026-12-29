"""grams-per-token (Gramly): carbon per token for LLM calls.

Zero-dependency Python estimator for operational and embodied CO2e emissions of cloud LLM calls
and coding agents, with explicit low/mid/high uncertainty bands.

The wheel installs this file as ``grams_per_token/__init__.py`` alongside a PEP 561 ``py.typed``
marker; in a repository checkout the modules sit at the repository root and can be imported by
their own names.
"""
from __future__ import annotations

from .grid import offline_mode
from .label import (
    EndpointLabel,
    compare_endpoints,
    endpoint_label,
    render_label_markdown,
    render_label_svg,
    render_rfp_csv,
    render_rfp_markdown,
)
from .otel import (
    CarbonSpanExporter,
    CarbonSpanProcessor,
    carbon_attributes,
    enrich_span,
    extract_gen_ai_usage,
    footprint_from_span_attributes,
)
from .token_carbon import (
    CarbonOpenRouter,
    Energy,
    Footprint,
    FootprintError,
    METER_BOUNDARIES,
    NON_GPU_IDLE_FLOORS,
    RACK_PROFILES,
    __version__,
    candidate_zones,
    data_quality,
    energy,
    estimate_it_energy,
    power_breakdown,
    server_footprint,
    SERVER_PROFILES,
    footprint,
    footprint_from_response,
    grid_intensity,
    normalize_response,
    provider_key,
    provider_zones,
    unsupported_workload,
)

__all__ = [
    "__version__",
    "Energy",
    "Footprint",
    "FootprintError",
    "METER_BOUNDARIES",
    "NON_GPU_IDLE_FLOORS",
    "RACK_PROFILES",
    "CarbonOpenRouter",
    "CarbonSpanExporter",
    "CarbonSpanProcessor",
    "EndpointLabel",
    "carbon_attributes",
    "compare_endpoints",
    "endpoint_label",
    "enrich_span",
    "extract_gen_ai_usage",
    "footprint_from_span_attributes",
    "render_label_markdown",
    "render_label_svg",
    "render_rfp_csv",
    "render_rfp_markdown",
    "footprint",
    "footprint_from_response",
    "normalize_response",
    "energy",
    "estimate_it_energy",
    "power_breakdown",
    "server_footprint",
    "SERVER_PROFILES",
    "grid_intensity",
    "provider_key",
    "provider_zones",
    "unsupported_workload",
    "candidate_zones",
    "data_quality",
    "offline_mode",
]
