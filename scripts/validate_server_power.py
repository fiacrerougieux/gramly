#!/usr/bin/env python3
"""Score token_carbon.server_power, which predicts whole-server watts from the number of requests running at once.

    python3 scripts/validate_server_power.py --write | --check
    python3 scripts/validate_server_power.py --import-desktop night1.jsonl night2.jsonl night3.jsonl
    python3 scripts/validate_server_power.py --import-startup DIR   # DIR holds <run id>.spl MLPerf meter logs
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import validate_light_load as light, validate_load_model as linear, validate_traffic as traffic  # noqa: E402

DESKTOP = ROOT / "data/desktop_load_power.json"
STARTUP = ROOT / "data/mlperf_startup_power.json"
RUNS = ROOT / "data/mlperf_power_runs.json"
REPORT = ROOT / "reports/Server power validation.md"
TDP = {"H100": 700, "B200": 1000, "NVIDIA H100 NVL": 400, "NVIDIA H200": 700, "h100": 700, "h200": 700, "h100_nvl": 400, "h100_pcie": 350, "b200": 1000}
RTX_5080_W = 360  # NVIDIA's published board power


def shares() -> dict[bool, tuple[tuple[float, ...], tuple[float, ...]]]:
    """GPU power as a share of its limit, at 8 requests and by 256, from ML.ENERGY. One vote per base model and GPU count."""
    sweeps = defaultdict(list)
    for r in json.loads((ROOT / "data/mlenergy_v3.json").read_text(encoding="utf-8"))["rows"]:
        base = re.sub(r"-(Instruct|Thinking).*", "", r["model_id"])
        sweeps[r["num_gpus"], base, r["model_id"], r["gpu_model"], r["precision"], r["task"]].append(
            (r["avg_batch_size"], r["avg_power_watts"] / r["num_gpus"] / TDP[r["gpu_model"]]))
    few, many = defaultdict(list), defaultdict(list)
    for (n, base, *_), points in sweeps.items():
        points.sort()
        if points[0][0] > 9:
            continue
        few[n > 4, n, base].append(points[0][1])
        seen = [p for p in points if p[0] <= 300]
        if seen[-1][0] > 100:
            many[n > 4, n, base].append(max(share for _, share in seen))

    def band(groups: dict, wide: bool) -> tuple[float, ...]:
        votes = [stats.mean(v) for k, v in groups.items() if k[0] == wide]
        return tuple(round(x, 2) for x in (min(votes), stats.mean(votes), max(votes)))
    return {wide: (band(few, wide), band(many, wide)) for wide in (False, True)}


def split_trend() -> dict[int, tuple[int, float]]:
    """Same model, chip, precision and task at 8 requests: GPU power after doubling the GPUs, over before. Pairs and average."""
    seen = defaultdict(dict)
    for r in json.loads((ROOT / "data/mlenergy_v3.json").read_text(encoding="utf-8"))["rows"]:
        if r["avg_batch_size"] <= 9:
            seen[r["model_id"], r["gpu_model"], r["precision"], r["task"]][r["num_gpus"]] = r["avg_power_watts"] / r["num_gpus"]
    pairs = {n: [x[2 * n] / x[n] for x in seen.values() if n in x and 2 * n in x] for n in (1, 2, 4)}
    return {n: (len(p), stats.geometric_mean(p)) for n, p in pairs.items()}


def gpu_watts(tdp: float, requests: float, steady: bool = False) -> list[float]:
    """The same curve for one GPU alone, without the server around it."""
    r = tc.server_power(tdp, 1, requests, steady=steady)
    prof = tc.RACK_PROFILES["air_node"]
    return [(w - b) / m for w, b, m in zip(r["server_w"], prof["base_w_band"], prof["slope_band"], strict=True)]


def row(label: str, read: float, band, **extra) -> dict:
    low, mid, high = band
    return {"label": label, "read": read, "mid": mid, "ratio": mid / read, "inside": low <= read <= high, "width": high / low, **extra}


def one_gpu() -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in traffic.score(traffic.load()):
        out[r["gpu"].removeprefix("NVIDIA ")].append(row(r["name"], r["watts"], gpu_watts(TDP[r["gpu"]], r["at_once"]), at_once=r["at_once"]))
    return dict(out)


def desktop() -> list[dict]:
    d = json.loads(DESKTOP.read_text(encoding="utf-8"))
    rows = [dict(zip(d["_meta"]["columns"], r, strict=True)) for r in d["rows"]]
    return [row(r["model"], r["gpu_w"], gpu_watts(RTX_5080_W, r["at_once"], r["pattern"] == "steady"), **r) for r in rows if r["pattern"] != "idle"]


def two_gpu_server() -> list[dict]:
    """Luo et al. gpt-oss-20b runs on one GPU, Qwen3.8 on both. Requests at once are worked out, because the paper gives none."""
    out, share = [], linear.orfeo()["idle"] / linear.orfeo()["busy"]
    old = linear.sensor_server(share)
    for (r, _), was in zip(light.sensor_sweep(), old, strict=True):
        name, params, active, bits = light.SENSOR_SHAPES[r["model"]]
        used = 1 if r["model"] == "gpt-oss-20b" else 2
        ls, _ = tc.model_context_profile(name, params, active)
        at_once = r["requests_s"] * tc._pred_duration_s(active, r["tokens_s"] / r["requests_s"], 500, 0, bits, ls)
        out.append(row(r["model"], r["server_w"], tc.server_power(linear.SENSOR_TDP_W, 2, at_once, gpus_per_copy=used, copies=1)["server_w"],
                       requests_s=r["requests_s"], at_once=at_once, linear=was["load"]))
    return out


def twenty_users(idle_w: float | None = None) -> list[dict]:
    o = linear.orfeo()
    return [row(r["model"], r["server_w"], tc.server_power(700, 8, 20, gpus_per_copy=r["gpus"], copies=1, steady=True, idle_w=idle_w)["server_w"], gpus=r["gpus"],
                linear=r["load"]) for r in o["steady"]]


def startup() -> list[dict]:
    """Our idle watts against AC readings before each MLPerf run: the lowest, and the level just before the test."""
    rows = json.loads(STARTUP.read_text(encoding="utf-8"))["rows"]
    chips = {r["id"]: r["gpu"] for r in json.loads(RUNS.read_text(encoding="utf-8"))["rows"]}
    groups = defaultdict(list)
    for r in rows:
        if chips[r["id"]] in TDP:
            groups[r["system"], chips[r["id"]]].append(r)
    return [{"system": s, "low": min(r["lowest_w"] for r in g), "high": max(r["lowest_w"] for r in g), "runs": len(g),
             "last": (min(r["last_w"] for r in g), max(r["last_w"] for r in g)),
             "ours": tc.server_power(TDP[chip], 8, 0, rack_profile="liquid_orv3" if "SR780a" in s else "air_node")["standing_w"]} for (s, chip), g in sorted(groups.items())]


def import_desktop(paths: list[Path]) -> list[list]:
    """Average the three sessions. Watts are GPU energy, and AC plug energy, over the window."""
    groups = defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["kind"] in ("idle", "open", "closed"):
                groups[r["model"], r["kind"], r.get("conc") or r.get("frac") or 0, r.get("output") or 0].append(r)
    out = []
    for (model, kind, load, reply), runs in sorted(groups.items()):
        plug = [r["shelly_aenergy_j"] / r["window_s"] for r in runs if r["shelly_aenergy_j"] is not None]
        out.append([model, {"open": "irregular", "closed": "steady", "idle": "idle"}[kind], load, reply, len(runs),
                    round(stats.mean(r["running_mean"] or 0 for r in runs), 2), round(stats.mean(r["tok_per_s"] for r in runs), 1),
                    round(stats.mean(r["power_mean_w"] for r in runs), 1), round(stats.mean(plug), 1)])
    return out


def import_startup(folder: Path) -> list[dict]:
    """Lowest 10-sample average before the scored window, and the median of the last 30 samples, from the meter logs pinned in data/mlperf_power_runs.json."""
    form, out = "%m-%d-%Y %H:%M:%S.%f", []
    for r in json.loads(RUNS.read_text(encoding="utf-8"))["rows"]:
        if r["n_gpu"] != 8:
            continue
        raw = (folder / f"{r['id']}.spl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["sha256"]["spl.txt"]:
            raise ValueError(f"{r['id']}: the meter log does not match the pinned file")
        begin, before = dt.datetime.strptime(r["power_begin"], form), []
        for line in raw.decode("utf-8", "replace").splitlines():
            cells = line.split(",")
            try:
                when, watts = dt.datetime.strptime(cells[1], form), float(cells[3])
            except (IndexError, ValueError):
                continue
            if when < begin:
                before.append(watts)
        if len(before) >= 10:
            out.append({"id": r["id"], "system": r["system"], "samples": len(before),
                        "lowest_w": round(min(stats.mean(before[i:i + 10]) for i in range(len(before) - 9)), 1),
                        "last_w": round(stats.median(before[-30:]), 1)})
    return out


def save(path: Path, rows: list) -> None:
    meta = json.loads(path.read_text(encoding="utf-8"))["_meta"]
    body = ",\n".join("  " + json.dumps(r) for r in rows)
    path.write_text('{\n "_meta": ' + json.dumps(meta, indent=1, ensure_ascii=False).replace("\n", "\n ") + ',\n "rows": [\n' + body + "\n ]\n}\n", encoding="utf-8")


def report() -> str:
    gpus, pc, pair, users, idle = one_gpu(), desktop(), two_gpu_server(), twenty_users(), startup()
    own_idle = linear.orfeo()["idle"]
    told = twenty_users(own_idle)
    sweep = [r for r in gpus["H200"] if r["label"] == "Llama 3.1 8B" and 1 <= r["at_once"] < 100]
    first, last = min(sweep, key=lambda r: r["at_once"]), max(sweep, key=lambda r: r["at_once"])
    nvl = [r["ratio"] for r in gpus["H100 NVL"] if r["label"] == "Llama 3.1 8B" and 1 < r["at_once"] < 25]
    trend = split_trend()
    asleep = [r for r in json.loads(DESKTOP.read_text(encoding="utf-8"))["rows"] if r[1] == "idle"]

    def err(rows, key="ratio"):
        return "{:.2f}×, {:.2f}".format(*light.errors([r[key] for r in rows]))

    def line(label, meter, rows, old=False):
        return f"| {label} | {meter} | {len(rows)} | {err(rows)} | {sum(r['inside'] for r in rows)} of {len(rows)} | {stats.mean(r['width'] for r in rows):.1f}× | {err(rows, 'linear') if old else 'not run'} |"
    few, many = tc.SERVING_POWER_SHARE[False], tc.SERVING_POWER_SHARE[True]
    irregular, constant = ([r for r in pc if r["pattern"] == p] for p in ("irregular", "steady"))
    one = [r for r in pc if r["load"] == 1]
    return "\n".join([
        "# Server power from the number of requests", "", "*Generated by `scripts/validate_server_power.py --write`.*", "",
        "If you run your own server and know how many requests run at once, `token_carbon.server_power` predicts its watts. **No default estimate uses it**, because people calling an API can't know this number.", "",
        "## The idea", "",
        f"One request takes a GPU a long way up. On a desktop, a single user kept the GPU at {min(r['gpu_w'] for r in one) / RTX_5080_W:.0%} to {max(r['gpu_w'] for r in one) / RTX_5080_W:.0%} of its power limit. More users added little there. On an H200 they add more: from {first['read']:.0f} W with {first['at_once']:.1f} requests at once to {last['read']:.0f} W with {last['at_once']:.0f}. "
        "Our [older formula](Load%20model.md) has power rise in line with tokens per second, so it reads too low on lightly loaded GPUs.", "",
        "The new rule has three steps:", "",
        f"1. **Waiting.** A GPU with a model loaded draws {tc.LOADED_IDLE_SHARE[1]:.0%} of its limit. That is [an H100 reading](https://arxiv.org/abs/2605.23918). The same paper has 23% for a B200, 27% for an A100 and 29% for an L40S, so our range goes up to {tc.LOADED_IDLE_SHARE[2]:.0%}.",
        f"2. **Working.** With up to 8 requests it draws {few[0][1]:.0%} of its limit, rising to {few[1][1]:.0%} at 256. If one model is spread over 8 GPUs, each draws {many[0][1]:.0%} to {many[1][1]:.0%}.",
        "3. **The rest of the server.** The estimator's usual fixed base and slope turn GPU watts into server watts.", "",
        "The working shares come from ML.ENERGY readings on H100 and B200 GPUs. They were not fitted to the tests below, but we did choose between two versions of the rule after seeing one of them.", "",
        "## Results", "",
        "Each cell is the typical error, then the average ratio of prediction to reading. 1.00 is exact.", "",
        "| Test | Meter | Settings | New rule | Inside its range | Top of range over bottom | Older formula |", "|---|---|---:|---:|---:|---:|---:|",
        *(line(f"One {name}, small models", "GPU sensor", rows) for name, rows in gpus.items()),
        line("Desktop RTX 5080, irregular requests", "GPU sensor", irregular), line("Desktop RTX 5080, steady users", "GPU sensor", constant),
        line("Two RTX PRO 6000 GPUs", "server sensor", pair, True), line("Eight H100s, 20 steady users", "server sensor", users, True), "",
        "**Use the new rule when you know the requests. Use the older formula when you know only tokens per second.** The older formula is still closer on the eight-H100 server. There it is told the real speed and that server's own idle power, and the new rule is told neither.", "",
        f"**Measuring your idle power doesn't fix this.** With that server's own {own_idle:,.0f} W, the new rule's typical error is {light.errors([r['ratio'] for r in told])[0]:.2f}× and only {sum(r['inside'] for r in told)} of {len(told)} readings fall inside its range. The part that reads high is the working power, and the range gets narrower.", "",
        "**Falling inside the range is weak evidence.** On the two servers the top of the range is about twice the bottom, so a rule that always reads high can still pass.", "",
        "### Eight H100s with 20 users", "",
        "| Model | GPUs used | Server W | New rule | Older formula |", "|---|---:|---:|---:|---:|",
        *(f"| {r['label']} | {r['gpus']} of 8 | {r['read']:,.0f} | {r['ratio']:.2f} | {r['linear']:.2f} |" for r in users), "",
        "The new rule reads high on every run. These are all expert models, which use only part of the model for each token and may keep the GPUs less busy.", "",
        "### Two RTX PRO 6000 GPUs", "",
        "| Model | Requests a second | At once, worked out | Server W | New rule | Older formula |", "|---|---:|---:|---:|---:|---:|",
        *(f"| {r['label']} | {r['requests_s']} | {r['at_once']:.0f} | {r['read']:,.0f} | {r['ratio']:.2f} | {r['linear']:.2f} |" for r in pair), "",
        "## Is our idle power right?", "",
        "MLPerf meters start before the test does. We compare our idle figure with the lowest reading in that stretch and with the last 30 readings before the test. **Neither is clean idle.** The logs don't say what the server was doing. The model may not be loaded at the lowest point, and on some B200 runs work had clearly begun by the end.", "",
        "| Eight-GPU server | Runs | Lowest, AC W | Last 30 readings, AC W | Our idle, W (range) |", "|---|---:|---:|---:|---:|",
        *(f"| {r['system']} | {r['runs']} | {r['low']:,.0f} to {r['high']:,.0f} | {r['last'][0]:,.0f} to {r['last'][1]:,.0f} | {r['ours'][1]:,.0f} ({r['ours'][0]:,.0f} to {r['ours'][2]:,.0f}) |" for r in idle), "",
        f"Our middle figure is above the lowest readings on {sum(r['ours'][1] > r['high'] for r in idle)} of {len(idle)} servers, but below the last ones on {sum(r['ours'][1] < r['last'][0] for r in idle)}. "
        "So this check can't say whether our idle power is too high or too low. The clear miss is the Gigabyte server, where we are far above both. The Lenovo SR780a is water-cooled, so it uses our liquid-cooled figures.", "",
        "## Limits", "",
        "- **We had seen most of these readings before choosing the rule**, so this isn't a blind test. We also tried a version set on the desktop alone and dropped it, because it read 1.4 times too high on the eight-H100 server.",
        "- No test here has an outside meter on a server with several GPUs. The desktop has one, but its small computer around the GPU says nothing about a data centre, so we score only its GPU.",
        f"- **It can read about {1 - min(nvl):.0%} low on a GPU with a low power limit.** With Llama 3.1 8B, the 400 W H100 NVL is already near its limit at 5 requests, where the rule expects {few[0][1]:.0%}.",
        f"- **Power per GPU falls step by step as a model is spread out, not only at 8.** For the same model it is {trend[1][1]:.2f} times as much on 2 GPUs as on 1 ({trend[1][0]} pairs), {trend[2][1]:.2f} from 2 to 4 ({trend[2][0]} pair) and {trend[4][1]:.2f} from 4 to 8 ({trend[4][0]} pairs). We kept the simpler rule, because changing it now would be fitting it to readings we have seen.",
        f"- The idle share is for data-centre GPUs. The desktop's RTX 5080 idles at {asleep[0][7]:.0f} W with a model loaded, {asleep[0][7] / RTX_5080_W:.0%} of its limit.",
        "- The idle share matches the eight-H100 server's own quiet hours, so that test isn't fully independent.",
        "- Requests at once are worked out for the two-GPU server, from its request rate and our estimate of how long each takes.",
        "- The GPU readings use short prompts and small models. Long prompts are untested.",
        "- We can't score the [quiet server's hours](Light%20load%20validation.md), because its log doesn't say how many requests overlapped.", "",
        "Data: [desktop](../data/desktop_load_power.json), [MLPerf before each test](../data/mlperf_startup_power.json), [one-GPU tests](../data/wattgpu_load.json), "
        "[two-GPU server](../data/server_sensor_power.json) and [20 users](../data/server_power_checks.json). Licences are in [DATA_LICENSES.md](../DATA_LICENSES.md).",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--import-desktop", nargs="+", type=Path, metavar="JSONL")
    mode.add_argument("--import-startup", type=Path, metavar="DIR")
    a = ap.parse_args(argv)
    if a.import_desktop:
        save(DESKTOP, import_desktop(a.import_desktop))
        return 0
    if a.import_startup:
        save(STARTUP, import_startup(a.import_startup))
        return 0
    text = report()
    if a.write:
        REPORT.write_text(text, encoding="utf-8")
    elif REPORT.read_text(encoding="utf-8") != text:
        print("Server power report is stale", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
