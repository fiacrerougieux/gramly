#!/usr/bin/env python3
"""Run mypy against the packaged ``grams_per_token`` layout (PEP 561 check).

The runtime modules live at the repository root and are assembled under ``grams_per_token/`` by
hatchling when building the wheel. Staging that exact package layout in a temporary directory lets
mypy check both the package itself (with relative imports) and a typed downstream consumer importing
from ``grams_per_token`` via its ``py.typed`` marker.

Usage:
    python3 scripts/typecheck.py
    python3 scripts/typecheck.py --mypy-cmd "uvx --offline mypy==1.15.0"
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSUMER_PROBE = """\
from __future__ import annotations

import grams_per_token as gpt
from grams_per_token import (
    CarbonOpenRouter,
    CarbonSpanExporter,
    CarbonSpanProcessor,
    EndpointLabel,
    Energy,
    Footprint,
    FootprintError,
    __version__,
    candidate_zones,
    carbon_attributes,
    compare_endpoints,
    data_quality,
    endpoint_label,
    energy,
    enrich_span,
    estimate_it_energy,
    extract_gen_ai_usage,
    footprint,
    footprint_from_response,
    footprint_from_span_attributes,
    grid_intensity,
    normalize_response,
    offline_mode,
    provider_zones,
    render_label_markdown,
    render_label_svg,
    render_rfp_csv,
    render_rfp_markdown,
)

def check_consumer(resp: dict[str, object]) -> tuple[str, float, float | None]:
    with offline_mode():
        fp: Footprint = footprint_from_response(resp, provider="OpenAI")
        lbl: EndpointLabel = endpoint_label("openai/gpt-oss-120b", "DeepInfra")
    gen, meta = normalize_response(resp, provider="OpenAI")
    proc = CarbonSpanProcessor()
    exp = CarbonSpanExporter(object())
    otel_attrs = carbon_attributes(fp)
    svg = render_label_svg(lbl)
    _ = (gpt, CarbonOpenRouter, Energy, FootprintError, candidate_zones,
         compare_endpoints, data_quality, energy, enrich_span, estimate_it_energy,
         extract_gen_ai_usage, footprint, footprint_from_span_attributes, grid_intensity,
         provider_zones, render_label_markdown, render_rfp_csv, render_rfp_markdown,
         gen, meta, proc, exp, otel_attrs, svg)
    return (__version__, fp.usage_g_mid, fp.g_per_out_token_high)
"""


def stage_package(dest: Path) -> Path:
    """Copy the wheel's Python modules and PEP 561 marker into ``dest/grams_per_token``."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
    pkg = dest / "grams_per_token"
    pkg.mkdir(parents=True, exist_ok=True)
    for rel in wheel.get("only-include", []):
        if rel.endswith(".py"):
            src = ROOT / rel
            target = pkg / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
    for src_rel, dst_rel in wheel.get("force-include", {}).items():
        target = pkg / dst_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src_rel, target)
    return pkg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mypy-cmd", default=None,
                    help="Override the mypy invocation (e.g. 'uvx --offline mypy==1.15.0')")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to mypy")
    args = ap.parse_args(argv)

    base_cmd = shlex.split(args.mypy_cmd) if args.mypy_cmd else [sys.executable, "-m", "mypy"]
    with tempfile.TemporaryDirectory(prefix="gpt-typecheck-") as tmp_str:
        tmp = Path(tmp_str)
        pkg = stage_package(tmp)
        if not (pkg / "py.typed").is_file():
            print("error: py.typed marker missing from staged package", file=sys.stderr)
            return 1
        probe = tmp / "_consumer_probe.py"
        probe.write_text(CONSUMER_PROBE, encoding="utf-8")
        cmd = [*base_cmd, "--config-file", str(ROOT / "pyproject.toml"), "grams_per_token", probe.name, *args.extra]
        res = subprocess.run(cmd, cwd=tmp)
        return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
