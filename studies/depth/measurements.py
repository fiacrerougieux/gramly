"""Audit upstream observations without adding them to calibration. See Evidence depth.md."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

FIM = "https://raw.githubusercontent.com/ml-energy/leaderboard/2bdd0070186956688e1f842dc28077980fe64013/public/data/models/Qwen__Qwen3-Coder-30B-A3B-Instruct__sourcegraph-fim.json"
BOARD = "https://huggingface.co/datasets/iBlessi/rtx-5080-llm-power-efficiency/resolve/e870284a5a107377c15c216c34c7045c7fb6f349/rtx-5080-llm-power-efficiency-raw/"
PROFILES = ("llama3-2-3b", "qwen2-5-7b", "qwen2-5-14b", "gpt-oss-20b")
FILES = {"fim": FIM}
for profile in PROFILES:
    for suffix in ("1", "256tok-validation"):
        name = f"stock448-{profile}-{suffix}.csv"
        FILES[name] = BOARD + name


def audit(folder):
    for name in FILES:
        print(hashlib.sha256((folder / name).read_bytes()).hexdigest(), name)
    raw = json.loads((folder / "fim").read_text())
    if raw["weight_precision"] != "bfloat16" or raw["task"] != "sourcegraph-fim":
        raise ValueError("unexpected workload")
    pairs = {}
    for row in raw["configurations"]:
        cap = row["max_num_seqs"]
        if row["num_gpus"] != 1 or cap not in (8, 16, 32, 64):
            continue
        key = cap, row["gpu_model"]
        if key in pairs or not .95 * cap <= row["avg_batch_size"] <= cap:
            raise ValueError("duplicate or underfilled configuration")
        pairs[key] = row
    for cap in (8, 16, 32, 64):
        a, b = (pairs[cap, gpu] for gpu in ("H100", "B200"))
        print(cap, "B200/H100", b["energy_per_token_joules"] / a["energy_per_token_joules"],
              "mean outputs", a["avg_output_len"], b["avg_output_len"])
    for model in PROFILES:
        samples = []
        for suffix in ("1", "256tok-validation"):
            with (folder / f"stock448-{model}-{suffix}.csv").open() as f:
                samples.append([float(r["power.draw"]) for r in csv.DictReader(f)
                                if float(r["utilization.gpu"]) >= 50])
        combined = samples[0] + samples[1]
        print(model, len(combined), "main W", median(samples[0]), "pooled W", median(combined))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--fetch" in sys.argv:
        import urllib.request
        folder.mkdir(parents=True, exist_ok=True)
        for name, url in FILES.items():
            with urllib.request.urlopen(url, timeout=45) as response:
                (folder / name).write_bytes(response.read())
    audit(folder)
