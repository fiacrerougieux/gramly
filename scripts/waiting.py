"""The numbers behind docs/waiting.html: what a server and its GPUs use while no request is running.

The server readings come from data/orfeo_llm_server.json, grouped as in reports/Light load validation.md.
The rest are figures from two papers, with the table or section they come from. scripts/build_notes.py puts them in the page.
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import validate_light_load as light  # noqa: E402

# GPU, watts with nothing loaded, watts with a program open, watts with CUDA_DISABLE_PERF_BOOST=1. arXiv:2605.23918, Table 5.
GPUS = (("H100", 73.3, 128.1, 73.2), ("A100", 64.0, 75.1, 64.5), ("L40S", 35.6, 102.7, 36.7), ("B200", 181.7, 233.5, 181.8))
# Percent of running time and of running energy spent waiting. arXiv:2604.04745, section 4 and Figure 5.
CLUSTER = (("Answering live requests", 61, 48), ("Training", 13, 6), ("Answering in batches", 12, 7), ("Other jobs", 5, 3))
REPLAYS = (("Azure, code", 76, 65), ("BurstGPT, chat", 72, 52), ("Azure, chat", 29, 17), ("Qwen, reasoning", 18, 8), ("Qwen, chat", 14, 7))
# What was changed, electricity, speed. arXiv:2605.23918 (abstract, Tables 5 and 7), then arXiv:2604.04745 (sections 5.1 and 5.3, Figures 10 and 12).
FIXES = (
    ("Stop the clock jumping up", "An NVIDIA driver setting, on an H100", "−43%", "of the GPU’s power while it waits",
     "Same speed", "but 0.15 s more for the first request after a pause"),
    ("Slow the compute clock in each pause", "One L40S, replaying real traffic", "−22%", "of the GPU’s average power",
     "29% longer", "for the slowest 5% of requests"),
    ("Slow the memory clock too", "Same test", "−34%", "of the GPU’s average power",
     "2.6 times as long", "for the slowest 5% of requests"),
    ("Use 4 GPUs and rest the other 4", "Eight GPUs, replaying real traffic", "−29%", "of the energy of all eight",
     "80% longer", "for the slowest 5% of requests"),
    ("Use 2 GPUs and rest the other 6", "Same test", "−44%", "of the energy of all eight",
     "93% longer", "for the slowest 5% of requests"),
)


def _pair(name: str, left: float, right: float, tops: tuple[float, float], show: tuple[str, str], said: tuple[str, str]) -> str:
    return (f'<div class="hall"><b class="name">{name}</b>'
            f'<p class="bar left"><i class="help" style="--v:{left / tops[0]:.4f}"></i><span><span class="sr">{said[0]}: </span>{show[0]}</span></p>'
            f'<p class="bar"><i class="use" style="--v:{right / tops[1]:.4f}"></i><span><span class="sr">{said[1]}: </span>{show[1]}</span></p></div>')


def _head(left: str, right: str) -> str:
    return f'<div class="hall head"><span>{left}</span><span>{right}</span></div>'


def load_figure(groups: list[tuple[str, dict[str, Any]]]) -> str:
    # A little headroom, because these values are longer than the space notes.css leaves for them.
    tops = (max(s["watts"] for _, s in groups) * 1.08, max(s["measured"] for _, s in groups) * 1.08)
    return _head("Server power, W", "Energy per token, J") + "".join(
        _pair(f"{label[0].upper()}{label[1:]} tokens/s", s["watts"], s["measured"], tops,
              (f'{s["watts"]:,.0f}', f'{s["measured"]:,.0f}' if s["measured"] >= 10 else f'{s["measured"]:.1f}'),
              ("Server power in watts", "Joules per token")) for label, s in groups)


def gpu_figure() -> str:
    top = max(loaded for _, _, loaded, _ in GPUS)
    return '<ul class="rows">' + "".join(
        f'<li class="ready"><b>{name}</b><p class="bar"><i class="help" style="--v:{empty / top:.4f}"></i>'
        f'<i class="lost" style="--v:{(loaded - empty) / top:.4f}"></i><span>{loaded:.0f} W</span></p>'
        f'<span class="sub">{empty:.0f} W with nothing loaded, {loaded - empty:.0f} W more with a program open</span></li>'
        for name, empty, loaded, _ in GPUS) + "</ul>"


def share_figure(rows: tuple[tuple[str, int, int], ...]) -> str:
    return _head("Time spent waiting", "Energy used waiting") + "".join(
        _pair(name, time, energy, (100, 100), (f"{time}%", f"{energy}%"), ("Time", "Energy")) for name, time, energy in rows)


def fix_figure() -> str:
    return '<ul class="rows">' + "".join(
        f'<li class="fix"><div><b>{name}</b><span class="sub">{where}</span></div><div><b class="big">{saved}</b><span class="sub">{of}</span></div>'
        f'<div><b>{speed}</b><span class="sub">{who}</span></div></li>' for name, where, saved, of, speed, who in FIXES) + "</ul>"


def values() -> dict[str, Any]:
    hours = light.usable(light.load())
    empty = [h for h in hours if not h["tokens"]]
    idle = median(light.idle_watts(hours))
    groups, month = light.bins(hours, idle), light.score(hours, idle)
    gpus = median(h["gpu_w"] for h in empty)
    saved = 8 * (GPUS[0][2] - GPUS[0][3])
    return {
        "WAIT_HOURS": len(hours), "WAIT_EMPTY": len(empty), "WAIT_IDLE": f"{idle:,.0f}",
        "WAIT_EMPTY_SHARE": f'{sum(h["server_w"] for h in empty) / sum(h["server_w"] for h in hours):.0%}',
        "WAIT_RISE": f'{groups[-1][1]["watts"] / groups[0][1]["watts"] - 1:.0%}',
        "WAIT_FIRST": f'{groups[0][1]["measured"]:,.0f}', "WAIT_LAST": f'{groups[-1][1]["measured"]:.1f}',
        "WAIT_MONTH": f'{month["measured"]:.0f}', "WAIT_DEFAULT": f'{month["mid"]:.1f}', "WAIT_GAP": f'{1 / month["ratio"]:.0f}',
        "WAIT_GPUS": f"{gpus:,.0f}", "WAIT_GPU_SHARE": f"{gpus / idle:.0%}",
        "WAIT_SAVED": f"{round(saved, -1):.0f}", "WAIT_SAVED_SHARE": f"{saved / idle:.0%}",
        "FIG_WAIT_LOAD": load_figure(groups), "FIG_WAIT_GPU": gpu_figure(),
        "FIG_WAIT_CLUSTER": share_figure(CLUSTER), "FIG_WAIT_REPLAY": share_figure(REPLAYS), "FIG_WAIT_FIX": fix_figure(),
    }
