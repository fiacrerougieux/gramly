"""grams-bench against a fake server and meter on this computer."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import bench


class Fake(BaseHTTPRequestHandler):
    users, prompts, fail, keys = 0, [], False, []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def reply(self, body, code=200):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/power":
            self.reply({"meter": [{"watts": 300 + 10 * Fake.users}]})
        elif self.path == "/v1/models":
            self.reply({"data": [{"id": "meta-llama/llama-3.1-8b-instruct"}]})
        else:
            self.reply({"data": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Fake.lock:
            Fake.prompts.append(body["messages"][0]["content"])
            Fake.keys.append(self.headers.get("Authorization"))
        time.sleep(0.02)
        if Fake.fail and len(Fake.prompts) > 1:
            self.reply({"error": "busy"}, 500)
        else:
            self.reply({"usage": {"prompt_tokens": 100, "completion_tokens": 25}})


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 drops connections when 30 users arrive, and a retry takes a second


class PatientSampler(bench.Sampler):
    """Ends a part only after two readings. These parts last under half a second, and a busy computer can pause for longer."""

    def __exit__(self, *exc):
        deadline = time.monotonic() + 30
        while len(self.samples) < 2 and not self.error and time.monotonic() < deadline:
            time.sleep(0.005)
        super().__exit__(*exc)


class Bench(unittest.TestCase):
    def setUp(self):
        patient = mock.patch.object(bench, "Sampler", PatientSampler)
        patient.start()
        self.addCleanup(patient.stop)
        Fake.users, Fake.prompts, Fake.fail, Fake.keys = 0, [], False, []
        self.server = Server(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "result.json"

    def run_bench(self, *extra, url=None, meter="wall"):
        args = ["--url", url or f"{self.base}/v1", "--meter", meter, "--power-url", f"{self.base}/power", "--power-field",
                "meter.0.watts", "--minutes", "0.02", "--full-users", "30", "--out", str(self.out), *extra]
        out, err, run_phase = io.StringIO(), io.StringIO(), bench.run_phase

        def phase(name, users, *rest):
            Fake.users = users  # power follows the load being tested, never thread timing
            return run_phase(name, users, *rest)

        patch = contextlib.nullcontext() if isinstance(run_phase, mock.Mock) else mock.patch.object(bench, "run_phase", phase)
        with patch, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bench.main(args, every=0.01)
        return code, out.getvalue(), err.getvalue()

    def test_full_run_measures_each_load_and_only_offers_a_link(self):
        code, out, err = self.run_bench("--hardware", "h100", "--precision", "fp8", "--price", "0.5", "--api-key", "secret-key", "--gpus", "8")
        self.assertEqual(code, 0, err)
        saved = json.loads(self.out.read_text())
        idle, one, twenty, full = saved["phases"]
        for part, watts in zip(saved["phases"], (300, 310, 500, 600)):
            self.assertAlmostEqual(part["watts"], watts, places=6)
        self.assertEqual((idle["requests"], idle["users"]), (0, 0))
        self.assertEqual((twenty["users"], full["users"]), (20, 30))
        self.assertEqual(one["output_tokens"], 25 * one["requests"])
        self.assertEqual(len(Fake.prompts), len(set(Fake.prompts)), "a repeated prompt could be served from a cache")
        self.assertEqual(set(Fake.keys), {"Bearer secret-key"})
        self.assertIn("219 kWh a month, or 109.50 at 0.5 per kWh", out)
        self.assertIn("Nothing has been sent.", out)
        link = next(line for line in out.splitlines() if line.startswith("https://"))
        fields = parse_qs(urlparse(link).query)
        self.assertEqual(fields["hardware"], ["h100, 8 in the server"])
        self.assertIn("20 users: ", fields["reading"][0])
        self.assertEqual(json.loads(fields["prediction"][0]), saved["prediction"])
        for private in ("127.0.0.1", "secret-key", Fake.prompts[0][:12]):
            self.assertNotIn(private, link)
        for line in fields["reading"][0].splitlines():
            self.assertIn(line, out, "the form text is shown before it is offered")

    def test_prediction_is_saved_before_the_first_request(self):
        with mock.patch.object(bench, "post", side_effect=OSError("refused")):
            code, _, err = self.run_bench("--hardware", "h100", "--precision", "fp8")
        self.assertEqual(code, 1)
        self.assertIn("did not answer a test request", err)
        saved = json.loads(self.out.read_text())
        self.assertEqual(saved["phases"], [])
        d = saved["prediction"]["default"]
        self.assertLess(0, d["low"])
        self.assertLess(d["low"], d["mid"])
        self.assertLess(d["mid"], d["high"])

    def test_gpu_readings_are_labelled_and_unknown_hardware_has_no_prediction(self):
        code, out, _ = self.run_bench("--hardware", "h100", "--precision", "fp8", meter="gpu")
        self.assertEqual(code, 0)
        self.assertIn("GPUs only", out)
        self.assertIn("it should read lower", out)
        self.assertIsNone(bench.predict("meta-llama/llama-3.1-8b-instruct", "abacus", "fp16", 1000, 250))
        self.assertIsNone(bench.predict(None, "h100", "fp16", 1000, 250))
        self.out.unlink()
        code, out, _ = self.run_bench("--model", "my-own-model")
        self.assertEqual(code, 0)
        self.assertIn("made no prediction", out)
        self.assertIn("precision+not+stated", out)
        self.assertNotIn("&prediction=", out)

    def test_home_test_stays_small_and_makes_no_guess_about_precision(self):
        code, out, err = self.run_bench("--home", "--hardware", "h100")
        self.assertEqual(code, 0, err)
        saved = json.loads(self.out.read_text())
        self.assertEqual([p["users"] for p in saved["phases"]], [0, 1, 4])
        self.assertIsNone(saved["precision"])
        self.assertIsNone(saved["prediction"])
        self.assertIn("Four users", out)

    def test_a_mac_uses_its_own_sensor(self):
        used = []
        with mock.patch.object(bench.sys, "platform", "darwin"), \
                mock.patch.object(bench, "MAC_SETTLE_S", 0.02), \
                mock.patch.object(bench, "power_reader", side_effect=lambda *a: used.append(a) or (lambda: 9.0)):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = bench.main(["--url", f"{self.base}/v1", "--home", "--meter", "server", "--minutes", "0.01",
                                   "--out", str(self.out)], every=0.01)
        self.assertEqual(code, 0)
        self.assertEqual(used, [(bench.MAC_COMMAND, None, None)])
        self.assertEqual(bench.watts_from('  "SystemPowerIn"=13250\n', None), 13.25)

    def test_a_mac_test_must_outlast_its_slow_sensor(self):
        err = io.StringIO()
        with mock.patch.object(bench.sys, "platform", "darwin"), contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            bench.main(["--home", "--meter", "server", "--minutes", "5", "--out", str(self.out)])
        self.assertIn("needs --minutes 15 or more", err.getvalue())

    def test_failures_stop_the_test(self):
        Fake.fail = True
        code, _, err = self.run_bench()
        self.assertEqual(code, 1)
        self.assertIn("requests failed", err)
        self.out.unlink()
        code, _, err = self.run_bench(url=f"{self.base}/empty")
        self.assertEqual(code, 1)
        self.assertIn("No model found", err)

    def test_an_interrupted_run_keeps_what_finished(self):
        with mock.patch.object(bench, "run_phase", side_effect=KeyboardInterrupt):
            code, _, err = self.run_bench()
        self.assertEqual(code, 130)
        self.assertIn("stopped", err)
        self.assertTrue(self.out.exists())

    def test_bad_arguments(self):
        self.out.write_text("{}")
        cases = {
            ("--meter", "wall"): "needs --power-command or --power-url",
            ("--meter", "gpu", "--url", "file:///etc/passwd"): "must start with http",
            ("--meter", "gpu", "--minutes", "0"): "must be above zero",
            ("--meter", "gpu", "--out", str(self.out)): "already exists",
        }
        for args, message in cases.items():
            err = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                bench.main(list(args))
            self.assertEqual(stop.exception.code, 2)
            self.assertIn(message, err.getvalue())


class Meters(unittest.TestCase):
    def test_reads_common_meter_formats(self):
        self.assertEqual(bench.watts_from("301.5\n298.5\n", None), 600)
        self.assertEqual(bench.watts_from("    Instantaneous power reading:                   412 Watts\n", None), 412)
        self.assertEqual(bench.watts_from('{"StatusSNS": {"ENERGY": {"Power": 88}}}', "StatusSNS.ENERGY.Power"), 88)

    def test_several_readings_are_added_only_when_they_are_a_plain_list(self):
        self.assertEqual(bench.watts_from("301.5 W\n298.5 W\n", None), 600)
        self.assertEqual(bench.watts_from("Power: 1,234.5 W", None), 1234.5)
        bmc = "Instantaneous power reading: 412 Watts\nMinimum during sampling period: 90 Watts\nMaximum: 700 Watts\n"
        self.assertEqual(bench.watts_from(bmc, None), 412)
        self.assertEqual(bench.watts_from("Instantaneous: 412 W (limit not shown)\nCap: 700 W", None), 412)
        for text in ("PSU1: 300 W\nPSU2: 310 W\n", "Limit 700 W, now 412 W", "412W / 700W", "Power: 220 (limit 700 W)", "-5 W", "NOMPOWER : 900 Watts", "Power: 123,4 W", "", "no reading"):
            with self.subTest(text=text), self.assertRaisesRegex(bench.BenchError, "need one"):
                bench.watts_from(text, None)

    def test_the_settling_time_is_left_out_of_watts_and_tokens(self):
        start = bench.time.monotonic()

        def read():
            return 100.0 if bench.time.monotonic() - start < 0.2 else 300.0

        def send(seed):
            bench.time.sleep(0.4)
            return 1000, 100

        phase = bench.run_phase("One user", 1, 0.4, read, send, 0.01, settle=0.2)
        self.assertAlmostEqual(phase.watts, 300, delta=1)
        self.assertLess(phase.seconds, 0.4)
        self.assertTrue(20 <= phase.output_tokens < 75, phase.output_tokens)

    def test_command_readings_and_their_failures(self):
        self.assertEqual(bench.power_reader("echo 250", None, None)(), 250)
        for command, message in (("exit 3", "Could not read"), ("echo 0", "gave 0.0 W"), ("echo soon", "Could not read")):
            with self.subTest(command=command), self.assertRaisesRegex(bench.BenchError, message):
                bench.power_reader(command, None, None)()

    def test_a_meter_that_stops_or_is_too_slow_fails_the_phase(self):
        def broken():
            raise bench.BenchError("Could not read the power meter: gone")
        with self.assertRaisesRegex(bench.BenchError, "gone"):
            bench.run_phase("Idle", 0, 0.02, broken, lambda seed: (0, 0), 0.01)
        with self.assertRaisesRegex(bench.BenchError, "fewer than two"):
            bench.run_phase("Idle", 0, 0.02, lambda: 5.0, lambda seed: (0, 0), 10)

    def test_average_weights_readings_by_time(self):
        sampler = bench.Sampler(lambda: 1.0)
        sampler.samples = [(0, 100), (1, 100), (11, 200)]
        self.assertAlmostEqual(sampler.mean(), (100 + 1500) / 11)


if __name__ == "__main__":
    unittest.main()
