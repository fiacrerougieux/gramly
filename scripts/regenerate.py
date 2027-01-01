#!/usr/bin/env python3
"""Rebuild every generated file that is out of date, in the right order.

    python3 scripts/regenerate.py            # rewrite what is stale (about a minute: two studies are slow)
    python3 scripts/regenerate.py --quick    # skip the slow studies while working; run without it before a PR
    python3 scripts/regenerate.py --check    # change nothing, exit 1 and list what is stale

Run it after changing the estimator, prices, hardware, zones, disclosure grades or shared styles.
Each generator runs with the network blocked and is only asked to write when its own check fails,
so current files keep their dates. Read the resulting diff: this rebuilds files, it does not judge
whether the new numbers are right. A generator that still fails names the text to edit by hand.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Step:
    script: str
    write: tuple[str, ...] = ("--write",)
    check: tuple[str, ...] = ("--check",)
    slow: bool = False
    stale_if: str = ""  # output that means stale even when the check passes


# Order matters: a step may read what the steps above it wrote.
STEPS = (
    Step("pareto_study", ("--write-report",), slow=True),
    Step("task_study", slow=True),
    Step("routing_study", slow=True),
    Step("site_assets"),
    Step("site_nav"),
    Step("build_review"),
    Step("scorecard", ()),
    Step("sync_web_constants", ()),
    Step("audit_router_baselines", ("--offline", "--write-report"), ("--verify",),
         stale_if="source files changed since the recorded run"),
    Step("validate_model", ("--write-report",)),
    Step("validate_wall"),
    Step("validate_serving"),
    Step("validate_candidate"),
    Step("build_comparison", ()),
    Step("validate_hybrid"),
    Step("validate_ranges"),
    Step("validate_pairs"),
    Step("validate_load"),
    Step("sparse_decision"),
    Step("validate_load_model"),
    Step("validate_server_power"),
    Step("validate_load_scaling"),
    Step("validate_light_load"),
    Step("validate_gpu_count"),
    Step("validate_mlperf_power"),
    Step("validate_inferencex_power"),
    Step("validate_sweetspot"),
    Step("validate_tsinghua"),
    Step("validate_stepsplit"),
    Step("validate_prompts"),
    Step("validate_gb300"),
    Step("hourly_grid"),
    Step("request_patterns"),
    Step("validate_traffic"),
    Step("closed_sizing"),
    Step("closed_promotion"),
    Step("continuous_routing"),
    Step("hardware_transfer"),
    Step("batch_study"),
    Step("architecture_study"),
    Step("promotion_review"),
    Step("calibration_leaderboard", ()),
    Step("build_energy_gallery", ()),
    Step("build_factors", ()),
    Step("headline_results"),
    Step("build_disclosure_index", ()),
    Step("host_facts", ()),
    Step("build_notes", ()),
    Step("validate_rankings"),
    Step("build_reporting"),
    Step("scientific_checks"),
)
# Scripts with a --check that this command does not run, and why.
EXCLUDED = {"refresh_orfeo": "needs the raw download, which is not in the repository"}
KEYS = ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")


def run(step: Step, flags: tuple[str, ...]) -> tuple[bool, str]:
    env = {k: v for k, v in os.environ.items() if k not in KEYS} | {"GPT_OFFLINE": "1"}
    p = subprocess.run([sys.executable, "scripts/no_network.py", "--", sys.executable,
                        f"scripts/{step.script}.py", *flags],
                       cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    stale = bool(step.stale_if) and flags == step.check and step.stale_if in out
    return p.returncode == 0 and not stale, "\n".join(out.strip().splitlines()[-6:])


def failing(steps: list[Step]) -> list[tuple[Step, str]]:
    """The steps whose own check fails, in order, with the end of their output."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda s: run(s, s.check), steps))
    return [(s, out) for s, (ok, out) in zip(steps, results, strict=True) if not ok]


def regenerate(steps: list[Step]) -> list[tuple[Step, str]]:
    """Write stale outputs until every check passes. Returns what still fails."""
    bad = failing(steps)
    # Two rounds settle files that quote each other; a third would hide a generator that never settles.
    for _ in range(2):
        if not bad:
            break
        stale = {s for s, _ in bad}
        for s in steps:
            # An earlier write can make a quick step stale, so look again. A slow one reads only sources.
            if s in stale or not (s.slow or run(s, s.check)[0]):
                print(f"writing {s.script}", flush=True)
                run(s, s.write)
        bad = failing([s for s in steps if not s.slow or s in stale])
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Change nothing; exit 1 when a file is stale")
    ap.add_argument("--quick", action="store_true", help="Skip the slow studies")
    a = ap.parse_args(argv)
    steps = [s for s in STEPS if not (a.quick and s.slow)]
    bad = failing(steps) if a.check else regenerate(steps)
    for s, out in bad:
        print(f"\n{'stale' if a.check else 'still failing'}: {s.script}\n{out}", file=sys.stderr)
    if a.quick:
        print("Skipped: " + ", ".join(s.script for s in STEPS if s.slow))
    if not bad:
        print("Every generated file checked is up to date.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
