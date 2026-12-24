"""Offline Phase 4 checks with a loopback completions stub and invented counters."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from studies.server_meter import collect, holdout, pilot


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/metrics":
            self.reply(
                b'vllm:num_requests_running{engine="0"} 0.0\nvllm:num_requests_waiting 0\n'
            )

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, self.headers["X-Request-Id"], payload))
        self.reply(
            b'{"usage":{"prompt_tokens":2,"completion_tokens":2},"choices":[{"text":"secret"}]}'
        )


class Collection(unittest.TestCase):
    def test_gauges(self):
        for body in (
            "",
            "vllm:num_requests_running 1\nvllm:num_requests_waiting -1",
            "vllm:num_requests_running 1\nvllm:num_requests_running 2\nvllm:num_requests_waiting 1",
        ):
            with self.assertRaises(ValueError):
                collect.gauges(body)

    @patch(
        "studies.server_meter.collect.subprocess.check_output",
        return_value="GPU-A, 135.1, 90, 3000\n",
    )
    def test_replay_and_export(self, _):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        setup, workload = b'{"model":"stub"}', b"[[1,2],[3,4],[5,6],[7,8],[9,10],[11,12]]"
        (root / "setup.json").write_bytes(setup)
        (root / "workload.json").write_bytes(workload)
        cfg = dict(
            synthetic=True,
            stage="scored",
            blocks=1,
            seed=42,
            caps=[1, 2],
            arrival_s=1,
            rates_rps=[1, 2],
            backlog_rps=4,
            prompt_tokens=2,
            output_tokens=2,
            tolerance_ms=1000,
            setup_sha256=sha256(setup).hexdigest(),
            workload_sha256=sha256(workload).hexdigest(),
        )
        design = pilot.plan(cfg)
        cell = next(c for c in design["runs"] if c["trace"] == "2" and c["cap"] == 1)
        run = cell["run_id"]
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.calls = []
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        start = datetime.now(timezone.utc) + timedelta(seconds=2)
        collect.replay(root, design, cell, start.isoformat(), server.server_port, 0.1)
        self.assertEqual(len(server.calls), 3)
        for path, key, payload in server.calls:
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(key, payload["request_id"])
            self.assertTrue(payload["ignore_eos"])
        src = root / "raw" / run
        self.assertNotIn("secret", (src / "client.json").read_text())
        records = json.loads((src / "client.json").read_text())["requests"]

        def stamp(s):
            return (start + timedelta(seconds=s)).isoformat()

        meta = dict(
            **cell,
            synthetic=True,
            expected_attempts=3,
            expected_decode_steps=3,
            setup_sha256=cfg["setup_sha256"],
            workload_sha256=cfg["workload_sha256"],
            ac_feeds=["a", "b"],
            start_utc=stamp(0),
            end_utc=stamp(2),
            clock_alignment_checked=True,
            dedicated_and_drained=True,
        )
        (src / "instrument.json").write_text(json.dumps(meta))
        events = []
        for i, r in enumerate(records):
            events.append(
                dict(
                    kind="attempt",
                    run_id=run,
                    request_id=r["request_id"],
                    arrival_utc=r["sent_utc"],
                    end_utc=r["end_utc"],
                    status="success",
                    prompt_tokens=2,
                    generated_tokens=2,
                    cached_tokens=0,
                    first_token_utc=r["sent_utc"],
                    last_token_utc=r["end_utc"],
                )
            )
            events.append(
                dict(kind="step", run_id=run, step=i + 1, utc=r["sent_utc"], active=1)
            )
        (src / "engine.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        meter = "run_id,utc,feed_id,cumulative_ac_Wh,quality\n" + "".join(
            f"{run},{stamp(t)},{feed},{t},ok\n" for feed in "ab" for t in [0, 2]
        )
        (src / "meter.csv").write_text(meter.replace(",2,ok", ",2,bad"))
        with self.assertRaisesRegex(ValueError, "meter reading"):
            collect.export(root, design, cell)
        self.assertFalse((root / "exports" / run).exists())
        (src / "meter.csv").write_text(meter)
        result = collect.export(root, design, cell)
        self.assertEqual(result["ac_Wh"], 4)
        self.assertEqual(result["diagnostics"]["mean_gpu_utilization_pct"], 90)
        self.assertEqual(
            pilot.inspect_run(root / "exports" / run, design, cell)["mean_active"], 1
        )
        with self.assertRaisesRegex(ValueError, "exists"):
            collect.export(root, design, cell)

    def test_retrospective(self):
        result = holdout.run()
        folds = result["joint_holdout"]
        self.assertEqual(len(folds["folds"]), 5)
        self.assertEqual(len(folds["rows"]), 18)
        self.assertAlmostEqual(
            folds["all_runs"]["AC_J_per_token"]["mode_plus_cap"]["factor"], 1.471, 3
        )
        b = result["b300_throughput"]["scores"]
        self.assertEqual(b["Cap only"]["n"], 30)
        self.assertAlmostEqual(b["Mode + cap"]["factor"], 1.317, 3)
