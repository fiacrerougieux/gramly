"""Replay one frozen pilot cell against local vLLM and reconcile instrument logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from statistics import mean, median
import time

from .pilot import inspect_run, plan
from .reconcile import read_csv, require, utc


# A deep backlog can leave a request queued for over an hour.
QUEUE_TIMEOUT_S = 4 * 3600


def now():
    return datetime.now(timezone.utc).isoformat()


def gauges(body):
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    values = {}
    for line in body.splitlines():
        key = line.split("{", 1)[0].partition(" ")[0]
        if key in names:
            value = float(line.rsplit(None, 1)[1])
            require(
                key not in values and value.is_integer() and value >= 0,
                "Need one integer gauge per single-engine metric",
            )
            values[key] = int(value)
    require(len(values) == 2, "Missing vLLM scheduler gauges")
    return dict(running=values[names[0]], waiting=values[names[1]])


def gpu_sample():
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,power.draw,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    devices = {}
    for uuid, watts, util, memory in csv.reader(
        data.splitlines(), skipinitialspace=True
    ):
        w, u, m = float(watts), int(util), int(memory)
        require(
            uuid
            and uuid not in devices
            and math.isfinite(w)
            and w >= 0
            and 0 <= u <= 100
            and m >= 0,
            "Bad GPU telemetry",
        )
        devices[uuid] = dict(watts=w, utilization_pct=u, memory_MiB=m)
    require(devices, "Missing GPU telemetry")
    return devices


def sample(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        stamp = now()
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        require(response.status == 200, "Cannot read metrics")
        return dict(
            utc=stamp,
            **gauges(response.read().decode()),
            devices=gpu_sample(),
            end_utc=now(),
        )
    finally:
        conn.close()


def submit(port, request_id, payload, due):
    conn = HTTPConnection("127.0.0.1", port, timeout=QUEUE_TIMEOUT_S)
    try:
        time.sleep(max(0, due - time.monotonic()))
        start = time.monotonic()
        record = dict(
            request_id=request_id, sent_utc=now(), late_ms=(start - due) * 1000
        )
        conn.request(
            "POST",
            "/v1/completions",
            payload,
            {"Content-Type": "application/json", "X-Request-Id": request_id},
        )
        response = conn.getresponse()
        record["http_status"] = response.status
        body = response.read()
        if response.status == 200:
            usage = json.loads(body)["usage"]
            record.update(
                prompt_tokens=usage["prompt_tokens"],
                generated_tokens=usage["completion_tokens"],
            )
        return dict(record, end_utc=now(), latency_ms=(time.monotonic() - start) * 1000)
    finally:
        conn.close()


def replay(root, design, cell, start, port, interval):
    cfg = design["config"]
    raw = (root / "workload.json").read_bytes()
    require(sha256(raw).hexdigest() == cfg["workload_sha256"], "Workload mismatch")
    prompts = json.loads(raw)
    require(
        isinstance(prompts, list)
        and len(prompts) == max(map(len, design["offsets_us"].values()))
        and all(
            isinstance(p, list)
            and len(p) == cfg["prompt_tokens"]
            and all(type(t) is int and t >= 0 for t in p)
            for p in prompts
        ),
        "Bad token IDs",
    )
    model = json.loads((root / "setup.json").read_bytes())["model"]
    run = cell["run_id"]
    folder = root / "raw" / run
    folder.mkdir(parents=True, mode=0o700)
    initial = sample(port)
    require(initial["running"] == initial["waiting"] == 0, "Engine busy")
    epoch = time.monotonic() + (utc(start) - datetime.now(timezone.utc)).total_seconds()
    require(epoch > time.monotonic() + 1, "Schedule start further ahead")
    stop = Event()

    def monitor():
        with (folder / "telemetry.jsonl").open("x") as out:
            print(json.dumps(initial), file=out, flush=True)
            while not stop.wait(interval):
                print(json.dumps(sample(port)), file=out, flush=True)
            print(json.dumps(sample(port)), file=out)

    offsets = design["offsets_us"][cell["trace"]]
    with ThreadPoolExecutor(len(offsets) + 1) as pool:
        sampler = pool.submit(monitor)
        futures = []
        try:
            for i, offset in enumerate(offsets):
                due = epoch + offset / 1e6
                # Hand over just before dispatch so finished threads are reused.
                time.sleep(max(0, due - 1 - time.monotonic()))
                key = f"{run}-{i}"
                payload = json.dumps(
                    dict(
                        model=model,
                        prompt=prompts[i],
                        temperature=0,
                        max_tokens=cfg["output_tokens"],
                        ignore_eos=True,
                        add_special_tokens=False,
                        request_id=key,
                    )
                ).encode()
                futures.append(pool.submit(submit, port, key, payload, due))
            records = [f.result() for f in futures]
        finally:
            stop.set()
        sampler.result()
    (folder / "client.json").write_text(
        json.dumps(
            dict(
                **cell,
                start_utc=start,
                workload_sha256=cfg["workload_sha256"],
                setup_sha256=cfg["setup_sha256"],
                requests=records,
            ),
            allow_nan=False,
        )
    )


def write_rows(folder, name, rows, fields):
    with (folder / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(src, meta, client):
    start, end = utc(meta["start_utc"]), utc(meta["end_utc"])
    with (src / "telemetry.jsonl").open() as f:
        samples = [json.loads(line) for line in f]
    require(samples and samples[0]["devices"], "Missing telemetry")
    devices = set(samples[0]["devices"])
    require(all(set(s["devices"]) == devices for s in samples), "GPU set changed")
    inside = [s for s in samples if start <= utc(s["utc"]) <= utc(s["end_utc"]) <= end]
    requests = client["requests"]
    result = dict(
        samples_inside_window=len(inside),
        median_client_latency_ms=median(r["latency_ms"] for r in requests),
        max_dispatch_delay_ms=max(r["late_ms"] for r in requests),
    )
    if inside:
        result.update(
            mean_running=mean(s["running"] for s in inside),
            peak_waiting=max(s["waiting"] for s in inside),
            mean_gpu_utilization_pct=mean(
                d["utilization_pct"] for s in inside for d in s["devices"].values()
            ),
            mean_total_gpu_W=mean(
                sum(d["watts"] for d in s["devices"].values()) for s in inside
            ),
        )
    return result


def export(root, design, cell):
    run = cell["run_id"]
    src = root / "raw" / run
    client = json.loads((src / "client.json").read_bytes())
    meta = json.loads((src / "instrument.json").read_bytes())
    for k in (*cell, "setup_sha256", "workload_sha256", "start_utc"):
        require(meta[k] == client[k], "Instrument mismatch: " + k)
    attempts, steps = [], []
    with (src / "engine.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            require(event["run_id"] == run, "Wrong engine run")
            kind = event.pop("kind")
            if kind == "step":
                steps.append(event)
            else:
                require(kind == "attempt", "Unknown event")
                attempts.append(event)
    by_id = {a["request_id"]: a for a in attempts}
    require(
        len(by_id)
        == len(attempts)
        == len(client["requests"])
        == len(design["offsets_us"][cell["trace"]]),
        "Expected one attempt per task",
    )
    for i, record in enumerate(client["requests"]):
        key = f"{run}-{i}"
        require(record["request_id"] == key and key in by_id, "Unmatched request")
        a = by_id[key]
        del a["request_id"]
        a.update(task_id=str(i), attempt_id="1")
        require(
            (a["status"] == "success") == (record["http_status"] == 200),
            "Client/server outcome mismatch",
        )
        if a["status"] == "success":
            for k in ("prompt_tokens", "generated_tokens"):
                require(record[k] == a[k], "Client/server token mismatch")
    meter = list(read_csv(src, "meter.csv", run))
    dest = root / "exports"
    dest.mkdir(exist_ok=True, mode=0o700)
    require(not (dest / run).exists(), "Export exists")
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        (folder / "run.json").write_text(json.dumps(meta))
        write_rows(
            folder, "meter.csv", meter, "run_id utc feed_id cumulative_ac_Wh quality"
        )
        write_rows(folder, "steps.csv", steps, "run_id step utc active")
        write_rows(
            folder,
            "attempts.csv",
            attempts,
            "run_id task_id attempt_id arrival_utc end_utc status prompt_tokens cached_tokens generated_tokens first_token_utc last_token_utc",
        )
        result = inspect_run(folder, design, cell)
        result["diagnostics"] = diagnostics(src, meta, client)
        (folder / "diagnostics.json").write_text(
            json.dumps(result["diagnostics"], allow_nan=False)
        )
        folder.rename(dest / run)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "export"])
    parser.add_argument("root", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("run")
    parser.add_argument("--start")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=1)
    args = parser.parse_args()
    root = args.root
    raw = (root / "plan.json").read_bytes()
    require(sha256(raw).hexdigest() == args.sha256, "Plan digest mismatch")
    design = json.loads(raw)
    cfg = design["config"]
    require(plan(cfg) == design, "Plan or code changed")
    require(
        sha256((root / "setup.json").read_bytes()).hexdigest() == cfg["setup_sha256"],
        "Setup mismatch",
    )
    cell = next((c for c in design["runs"] if c["run_id"] == args.run), None)
    require(cell, "Unknown run")
    if args.action == "replay":
        require(
            args.start and math.isfinite(args.interval) and args.interval > 0,
            "Specify UTC start and positive interval",
        )
        replay(root, design, cell, args.start, args.port, args.interval)
    else:
        print(json.dumps(export(root, design, cell), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
