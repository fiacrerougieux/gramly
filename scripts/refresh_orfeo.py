#!/usr/bin/env python3
"""Rebuild data/orfeo_llm_server.json from the ORFEO telemetry archive (CC BY 4.0).

ORFEO (Area Science Park, Trieste) published 28 days of power readings and LLM token counts. This keeps
hourly means for dgx005, the eight-GPU H100 server that ran the LLM API, plus a check of the servers' own
power sensors (BMC) against the PDU on three days. Raw files total about 1.1 GB and stay outside the repo.

Needs numpy and pyarrow, which the package itself does not use:

    python3 scripts/refresh_orfeo.py --source DIR --download
    python3 scripts/refresh_orfeo.py --source DIR --check
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "orfeo_llm_server.json"
RECORDS = {"pdu": 19456383, "smi": 19455902, "llm": 19462222, "ipmi": 19453924}
SENSOR_DAYS = ("2026-03-12", "2026-03-24", "2026-03-27")
SENSOR_HOSTS = ("dgx003", "dgx004", "dgx005")
DOMAIN = ".hpc.rd.areasciencepark.it"
START, STEP, PER_HOUR = "2026-03-02T00:00:00", 30, 120
OUTLETS = 6
MODELS = {
    "gpt_oss_120b": "openai/gpt-oss-120b",
    "qwen3_vl_235b": "Qwen/Qwen3-VL-235B-A22B-Thinking-FP8",
    "llama4_scout": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
}


def fetch(folder: Path, download: bool) -> dict[str, list[Path]]:
    """List archive files, downloading missing ones and checking each against Zenodo's MD5."""
    found: dict[str, list[Path]] = {}
    jobs = []
    for table, record in RECORDS.items():
        (folder / table).mkdir(parents=True, exist_ok=True)
        if not download:
            found[table] = sorted((folder / table).glob("*.parquet"))
            continue
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
            files = json.load(r)["files"]
        for f in files:
            name = f["key"]
            if not name.endswith(".parquet") or (table == "ipmi" and name[11:21] not in SENSOR_DAYS):
                continue
            jobs.append((f"https://zenodo.org/api/records/{record}/files/{name}/content", folder / table / name, f["checksum"]))
            found.setdefault(table, []).append(folder / table / name)

    def get(job):
        url, path, checksum = job
        if not path.exists():
            with urllib.request.urlopen(url, timeout=600) as r:
                path.write_bytes(r.read())
        if "md5:" + hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {path.name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, jobs))
    return {k: sorted(v) for k, v in found.items()}


def build(files: dict[str, list[Path]]) -> dict:
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    t0 = np.datetime64(START)

    def seconds(column):
        return ((column.cast("timestamp[us]").to_numpy() - t0) / np.timedelta64(1, "s")).astype(int)

    def grid(slot, col, value, shape):
        """Mean per time slot and column, or NaN where nothing was logged."""
        total, count = np.zeros(shape), np.zeros(shape)
        np.add.at(total, (slot, col), value)
        np.add.at(count, (slot, col), 1)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def hourly(a):
        a = a.reshape(-1, PER_HOUR)
        n = np.isfinite(a).sum(1)
        return np.where(n > 0, np.nansum(a, 1) / np.maximum(n, 1), np.nan), n / PER_HOUR

    days = len(files["pdu"])
    slots = days * 86400 // STEP

    def pdu(host):
        t = ds.dataset(files["pdu"]).to_table(filter=pc.field("connected_device") == host.upper())
        keys = list(zip(t["pdu"].to_pylist(), t["outlet_num"].to_pylist()))
        names = sorted(set(keys))
        if len(names) != OUTLETS:
            raise ValueError(f"{host}: expected {OUTLETS} outlets, found {len(names)}")
        index = {k: i for i, k in enumerate(names)}
        slot = seconds(t["timestamp"]) // STEP
        # A plain sum gives NaN unless all six supplies reported.
        return grid(slot, np.array([index[k] for k in keys]), t["value_W"].to_numpy(), (slots, OUTLETS)).sum(1)

    server, coverage = hourly(pdu("dgx005"))
    g = ds.dataset(files["smi"]).to_table(columns=["timestamp", "index", "power_draw"], filter=pc.field("host") == "dgx005" + DOMAIN)
    gpu_slot = seconds(g["timestamp"]) // STEP
    keep = gpu_slot < slots
    gpu, _ = hourly(grid(gpu_slot[keep], np.array(g["index"].to_pylist(), int)[keep],
                         g["power_draw"].to_numpy()[keep], (slots, 8)).sum(1))

    u = ds.dataset(files["llm"]).to_table()
    hour, name = seconds(u["timestamp"]) // 3600, np.array(u["model"].to_pylist())
    if set(name) != set(MODELS.values()):
        raise ValueError("Unexpected model in the usage log")
    tokens = {}
    for key, model in MODELS.items():
        pick = (name == model) & (hour < days * 24)
        for column in ("prompt_tokens", "completion_tokens"):
            tokens[key, column] = np.bincount(hour[pick], u[column].to_numpy()[pick], days * 24)

    first = dt.datetime.fromisoformat(START)
    rows = []
    for h in range(days * 24):
        rows.append({
            "hour_utc": (first + dt.timedelta(hours=h)).isoformat(timespec="minutes"),
            "pdu_coverage": round(float(coverage[h]), 3),
            "server_w": round(float(server[h]), 1) if np.isfinite(server[h]) else None,
            "gpu_w": round(float(gpu[h]), 1) if np.isfinite(gpu[h]) else None,
            "tokens": {k: [int(tokens[k, "prompt_tokens"][h]), int(tokens[k, "completion_tokens"][h])]
                       for k in MODELS if tokens[k, "completion_tokens"][h]},
        })

    sensor = []
    for host in SENSOR_HOSTS:
        meter, cover = hourly(pdu(host))
        for path in files["ipmi"]:
            # Supply 0 is the server total. The others repeat it per supply.
            t = ds.dataset(path).to_table(columns=["timestamp", "value"], filter=(
                (pc.field("host") == host + DOMAIN) & (pc.field("psu_id") == "0") & (pc.field("type") == "Instantaneous_Power")))
            hr = seconds(t["timestamp"]) // 3600
            value = t["value"].to_numpy()
            for h in np.unique(hr):
                pick = hr == h
                if pick.sum() >= 3240 and cover[h] >= 0.9:
                    sensor.append({"server": host, "hour_utc": rows[h]["hour_utc"], "bmc_w": round(float(value[pick].mean()), 1),
                                   "pdu_w": round(float(meter[h]), 1)})
    return {
        "_meta": {
            "source": "ORFEO HPC infrastructure measures dataset, Area Science Park, Trieste",
            "dois": {k: f"10.5281/zenodo.{v}" for k, v in {"index": 19468082, **RECORDS}.items()},
            "paper": "https://arxiv.org/abs/2611.22160",
            "license": "CC-BY-4.0",
            "changes": "Reduced to hourly means and token totals for one server. User identifiers removed.",
            "server": "dgx005, 8x NVIDIA H100 80GB, serving the LLM API with vLLM (paper, footnote 7)",
            "meter": "Rack PDU, all six supply outlets, one reading every 30 s",
            "tokens": "[prompt, output] totals from the API usage log",
            "models": MODELS,
        },
        "hours": rows,
        "sensor_check": sensor,
    }


def render(data: dict) -> str:
    """One hour per line keeps the file small and diffs readable."""
    body = {k: ",\n".join("  " + json.dumps(r) for r in data[k]) for k in ("hours", "sensor_check")}
    return ('{\n "_meta": ' + json.dumps(data["_meta"], ensure_ascii=False) + ',\n "hours": [\n' + body["hours"]
            + '\n ],\n "sensor_check": [\n' + body["sensor_check"] + "\n ]\n}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render(build(fetch(args.source, args.download)))
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            print("ORFEO data differs from the raw archive", file=sys.stderr)
            return 1
    else:
        OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
