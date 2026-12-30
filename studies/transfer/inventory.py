"""Emit a provenance manifest to stdout. Source groups are conservative blocking labels."""

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "mlperf_power_runs": (
        "MLCommons",
        "AC",
        "design",
        "Wall / Candidate / Compare / MLPerf / loaded profiles",
    ),
    "mlenergy_v3": (
        "ML.ENERGY",
        "GPU",
        "fit",
        "Model / Serving / GPU count / leaderboard extracts",
    ),
    "tsinghua_gpu_energy": ("Tsinghua", "GPU", "seen", "Tsinghua / Evidence depth"),
    "sweetspot_h100": ("SweetSpot", "GPU", "partly reused", "SweetSpot / small dense"),
    "iggybench_gb300": ("IggyBench", "GPU", "seen", "GB300"),
    "orfeo_llm_server": ("ORFEO", "PDU hours", "design", "Light load / load cases"),
    "wattgpu_load": ("WattGPU+", "GPU", "seen", "Traffic"),
    "small_machine_power": ("multiple", "wall", "partly seen", "Load scaling"),
    "inferencex_power": ("InferenceX", "mixed references", "fit", "hardware transfer"),
    "stepsplit_h100_qwen2.5-7b": (
        "StepSplit",
        "busy GPU groups",
        "seen",
        "attribution",
    ),
    "engine_sensor_power": (
        "Niu et al.",
        "engine aggregates",
        "seen",
        "engine comparison",
    ),
    "server_sensor_power": ("Luo et al.", "BMC", "seen", "agentic comparison"),
    "cooling_power": ("Latif et al.", "cooling contrasts", "seen", "cooling"),
    "trace_windows": ("PowerTrace", "GPU display", "seen", "Phase H"),
    "a100_controls": ("PowerTrace", "GPU display", "seen", "Phase I"),
}


def inventory():
    for name, (publisher, boundary, role, uses) in SOURCES.items():
        path = (
            (
                "research_notes/Closed model sizing/"
                if publisher == "PowerTrace"
                else "data/"
            )
            + name
            + ".json"
        )
        d = json.loads((ROOT / path).read_text())
        rows = d.get("rows", d.get("hours", d.get("groups")))
        info = dict(
            path=path,
            publisher=publisher,
            boundary=boundary,
            role=role,
            uses=uses,
            independent_labs=None,
            independent_machines=None,
        )
        if name == "inferencex_power":
            rows = [r for m in d["models"].values() for r in m["rows"]]
            info["basis"] = Counter(r["basis"] for r in rows)
        elif name == "sweetspot_h100":
            rows = [r for group in d["models"].values() for r in group]
        elif name == "small_machine_power":
            info["collections"] = Counter(r["source"] for r in rows)
        elif name == "mlperf_power_runs":
            info["submitters"] = Counter(r["submitter"] for r in rows)
            info["frozen"] = sum(r["in_frozen_18"] for r in rows)
            info["secondary_filings"] = sum(bool(r["also_filed_as"]) for r in rows)
            info["unique_logs"] = len({r["sha256"]["spl.txt"] for r in rows})
            info["wall_subset"] = sum(
                r["sha256"]["spl.txt"]
                in {
                    w["sha256"]["spl.txt"]
                    for w in json.loads(
                        (ROOT / "reports/Wall measurements.json").read_text()
                    )
                }
                for r in rows
            )
            for key, fields in {
                "platforms": ["submitter", "system"],
                "round_blocks": ["submitter", "version"],
                "chips": ["gpu"],
                "workloads": ["workload"],
                "settings": [
                    "system",
                    "workload",
                    "scenario",
                    "precision",
                    "configured_batch",
                    "cap_w",
                ],
            }.items():
                info[key] = len({tuple(r[f] for f in fields) for r in rows})
        elif name == "mlenergy_v3":
            info["checkpoints"] = len({r["model_id"] for r in rows})
            info["settings"] = len(
                {
                    tuple(
                        r[f]
                        for f in (
                            "model_id",
                            "task",
                            "precision",
                            "gpu_model",
                            "tp",
                            "num_gpus",
                            "max_num_seqs",
                        )
                    )
                    for r in rows
                }
            )
        elif name == "tsinghua_gpu_energy":
            info["scored"] = sum(r["active_b"] is not None for r in rows)
            info["models"] = len({r["id"] for r in rows})
        yield dict(info, records=len(rows))


if __name__ == "__main__":
    print(json.dumps(list(inventory()), indent=2))
