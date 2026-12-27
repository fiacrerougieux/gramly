"""The meter reading checker: arithmetic, mistakes it must catch, and agreement with the form."""
import contextlib
import copy
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from scripts import share_reading as sr

ROOT = Path(__file__).resolve().parents[1]
GOOD = {
    "model": "meta-llama/Llama-3.3-70B-Instruct", "precision": "fp8", "chip": "h100", "chips_running_model": 8, "chips_on_meter": 8, "copies_on_meter": 1, "power_feeds": "2/2",
    "meter_type": "wall", "meter_unit": "kWh", "anything_else_on_meter": "no", "server_software": "vllm 0.9.1",
    "start": {"time": "2027-01-15 14:00", "meter": 100, "requests": 50, "input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 500, "requests_running": 0},
    "end": {"time": "2027-01-15 15:00", "meter": 104, "requests": 14450, "input_tokens": 14401000, "cached_input_tokens": 4000000, "output_tokens": 3600500, "requests_running": 2},
}


def changed(**paths):
    r = copy.deepcopy(GOOD)
    for path, value in paths.items():
        *outer, key = path.split("__")
        (r[outer[0]] if outer else r)[key] = value
    return r


class ShareReading(unittest.TestCase):
    def problem(self, reading):
        with self.assertRaises(sr.NotReady) as caught:
            sr.check(reading)
        return "\n".join(caught.exception.args)

    def test_subtracts_and_converts(self):
        r = sr.check(GOOD)
        self.assertEqual((r["wh"], r["seconds"], r["watts"]), (4000, 3600, 4000))
        self.assertEqual((r["requests"], r["input_tokens"], r["cached_input_tokens"], r["output_tokens"]), (14400, 14400000, 4000000, 3600000))
        self.assertIn("4 J per output token", sr.output(r))

    def test_blank_template_answers_nothing(self):
        text = self.problem(sr.blank())
        for key in set(sr.SETUP) - {"power_feeds"}:
            self.assertIn(f"{key} is blank", text)
        self.assertIn("power_feeds is blank", self.problem(changed(power_feeds=None)))
        sr.check(changed(power_feeds=None, meter_type="server"))   # only a wall meter has feeds to miss
        self.assertIn("start has not been saved", self.problem({**GOOD, "start": sr.blank()["start"]}))
        self.assertIn("end has not been saved", self.problem({**GOOD, "end": sr.blank()["end"]}))
        self.assertIn("end requests is blank", self.problem(changed(end__requests=None)))

    def test_questions_repeat_until_the_answer_can_be_right(self):
        answers = iter(["m", "fp8", "vllm 0.9.1", "h100", "all", "8", "4", "8", "1", "pdu", "wall", "2", "2/2", "", "kWh", "no"])
        with contextlib.redirect_stdout(io.StringIO()):
            reading = sr.ask(lambda _: next(answers))
        self.assertEqual({k: reading[k] for k in ("chips_running_model", "chips_on_meter", "meter_type", "meter_unit")},
                         {"chips_running_model": 8, "chips_on_meter": 8, "meter_type": "wall", "meter_unit": "kWh"})
        self.assertEqual(sr.setup_problems(reading), [])

    def test_a_coarse_meter_is_flagged(self):
        coarse = sr.output(sr.check(changed(start__meter=100, end__meter=104)))
        self.assertIn("moved only 4 of its smallest steps, so rounding could shift this by about 25%", coarse)
        self.assertNotIn("smallest steps", sr.output(sr.check(changed(start__meter=100.1, end__meter=104.2))))

    def test_units(self):
        for unit, amount in (("kWh", 4), ("Wh", 4000), ("J", 14.4e6), ("mJ", 14.4e9)):
            with self.subTest(unit):
                self.assertAlmostEqual(sr.check(changed(meter_unit=unit, end__meter=100 + amount))["wh"], 4000)
        r = sr.check(changed(meter_unit="W", start__meter=None, end__meter=None, average_watts=4000, end__time="2027-01-15 14:30"))
        self.assertEqual((r["watts"], r["wh"]), (4000, 2000))
        self.assertIn("average_watts is missing", self.problem(changed(meter_unit="W")))
        self.assertIn("set meter_unit to kWh. That gives 4,000 W", self.problem(changed(meter_unit="Wh")))

    def test_mistakes_are_named(self):
        for reading, want in (
            (changed(meter_unit="Wh"), "too low to be likely"),
            (changed(end__meter=5000), "too high to be likely"),
            (changed(end__output_tokens=10), "output_tokens went from 500 to 10"),
            (changed(end__time="2027-01-15 13:00"), "time went from"),
            (changed(end__time="2027-01-15T15:00+11:00"), "same way"),
            (changed(end__cached_input_tokens=99999999), "must include cached"),
            (changed(chips_running_model=9), "smaller than chips_running_model"),
            (changed(chips_on_meter="eight"), "whole number"),
            (changed(power_feeds="3/2"), "such as 2/2"), (changed(copies_on_meter=0), "copies_on_meter is 0"),
            (changed(meter_type="pdu"), "wall, server or gpu"),
            (changed(start__requests="many"), "start requests is 'many'"),
            (changed(start__time="noon"), "start time is 'noon'"),
            ({"model": "x"}, "--new"), ([], "--new")):
            with self.subTest(want):
                self.assertIn(want, self.problem(reading))

    def test_comparison_says_only_what_the_reading_supports(self):
        for reading, want in ((GOOD, "times our estimate, and outside"), (changed(end__meter=101.5), "inside our range"),
                              (changed(end__meter=100.5), "% of our estimate, and outside"),
                              (changed(meter_type="gpu"), "cover different things"), (changed(anything_else_on_meter="a storage server"), "includes other equipment"),
                              (changed(model="my/finetune"), "none for this model"), (changed(chip="mystery"), "none for this model")):
            with self.subTest(want):
                self.assertIn(want, "\n".join(sr.comparison(sr.check(reading))))

    def test_an_unmetered_feed_is_flagged_and_recorded(self):
        text = sr.output(sr.check(changed(power_feeds="1/2")))
        self.assertIn("covers 1/2 power feeds, so the server used more", text)
        self.assertIn("Power feeds metered: 1/2", text)
        self.assertNotIn("Warning: The meter covers", sr.output(sr.check(GOOD)))

    def test_unknown_cache_count_is_reported_as_unknown(self):
        r = sr.check(changed(start__cached_input_tokens="unknown", end__cached_input_tokens="unknown"))
        self.assertIn("Cached input tokens: unknown", sr.output(r))

    def test_link_and_choices_match_the_form(self):
        form = (ROOT / ".github/ISSUE_TEMPLATE/meter-reading.yml").read_text(encoding="utf-8")
        query = parse_qs(urlsplit(sr.link(sr.check(GOOD))).query)
        for key in set(query) - {"template", "title"}:
            self.assertRegex(form, rf"(?m)^    id: {key}$")
        self.assertEqual(query["template"], ["meter-reading.yml"])
        self.assertIn("4,000 Wh", query["reading"][0])
        for label in sr.METERS.values():
            self.assertIn(f'- "{label}"', form)

    def test_guide_names_every_entry(self):
        guide = (ROOT / "studies/server_meter/SHARE_A_READING.md").read_text(encoding="utf-8")
        for key in (*sr.COUNTERS, *sr.METERS, "average_watts"):
            self.assertRegex(guide, f'[`"]{key}[`"]')
        self.assertIn(f"at least {sr.MIN_STEPS} of its smallest steps", guide)
        self.assertNotIn("\u2014", guide)
        self.assertTrue(re.search(re.escape(sr.EMAIL), guide))

    PAGE = """# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0",finished_reason="stop",model_name="a b"} 40.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="a b"} 10.0
vllm:prompt_tokens_total{engine="0"} 1.0e+03
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 7.0
vllm:generation_tokens_total{engine="0"} 500.0
vllm:generation_tokens_created{engine="0"} 1.7e+09
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0"} 3.0
"""

    def test_vllm_page_is_added_up_across_labels_and_copies(self):
        one = {"requests": 50, "input_tokens": 1000, "cached_input_tokens": "unknown", "output_tokens": 500, "requests_running": 3}
        self.assertEqual(sr.vllm_counters(self.PAGE), one)
        two = sr.vllm_counters(self.PAGE * 2 + 'vllm:prompt_tokens_cached_total{engine="0"} 60.0\n')
        self.assertEqual(two, {"requests": 100, "input_tokens": 2000, "cached_input_tokens": 60, "output_tokens": 1000, "requests_running": 6})
        with self.assertRaises(sr.NotReady):
            sr.vllm_counters("<html>404</html>")

    def cli(self, *args, page=""):
        out, err = io.StringIO(), io.StringIO()
        stdin = io.StringIO(page or "")
        stdin.isatty = lambda: page is None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(sr.sys, "stdin", stdin):
            code = sr.main([str(a) for a in args])
        return code, out.getvalue(), err.getvalue()

    def test_start_and_end_are_saved_from_the_server(self):
        later = self.PAGE.replace("40.0", "14440.0").replace("1.0e+03", "1.4401e+07").replace("500.0", "3600500.0")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reading.json"
            self.assertEqual(self.cli("--new", path)[0], 0)
            self.assertIn("Not saved. Fix these", self.cli(path, "--start", "--meter", 100, page=self.PAGE)[2])

            path.write_text(json.dumps({**GOOD, "start": sr.blank()["start"], "end": sr.blank()["end"]}), encoding="utf-8")
            before = path.read_text(encoding="utf-8")
            for args, page, want in ((("--start",), self.PAGE, "--meter 18204.3"), (("--start", "--meter", 1), None, "Pipe in"),
                                     (("--start", "--meter", 1), "", "No metrics arrived"), (("--start", "--meter", 1), "<html>", "Could not find"), (("--end", "--meter", 1), self.PAGE, "no start yet")):
                self.assertIn(want, self.cli(path, *args, page=page)[2])
                self.assertEqual(path.read_text(encoding="utf-8"), before)
            code, out, _ = self.cli(path, "--start", "--meter", 100.1, page=self.PAGE)
            self.assertEqual(code, 0)
            self.assertIn("meter 100.1 kWh. Metrics from 1 copy of the model, 3 requests in progress.", out)
            self.assertIn("already saved", self.cli(path, "--start", "--meter", 101, page=self.PAGE)[2])
            self.assertIn("copies_on_meter is 1, but the metrics came from 2", self.cli(path, "--end", "--meter", 104.2, page=later * 2)[2])

            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["start"]["time"] = (sr.dt.datetime.now() - sr.dt.timedelta(hours=1)).isoformat(sep=" ", timespec="seconds")
            path.write_text(json.dumps(saved), encoding="utf-8")
            code, out, err = self.cli(path, "--end", "--meter", 104.2, page=later)
            self.assertEqual((code, err), (0, ""))
            self.assertIn("4.1 J per output token", out)

    def test_a_watts_log_replaces_the_meter(self):
        with tempfile.TemporaryDirectory() as d:
            path, watts = Path(d) / "reading.json", Path(d) / "watts.txt"
            path.write_text(json.dumps({**GOOD, "meter_unit": "W", "end": sr.blank()["end"]}), encoding="utf-8")
            self.assertIn("leave out --meter", self.cli(path, "--end", "--meter", 5, page=self.PAGE)[2])
            self.assertIn("--watts", self.cli(path, "--end", page=self.PAGE)[2])
            now = sr.dt.datetime.now()
            reading = json.loads(path.read_text(encoding="utf-8"))
            reading["start"]["time"] = (now - sr.dt.timedelta(hours=1)).isoformat(sep=" ", timespec="seconds")
            path.write_text(json.dumps(reading), encoding="utf-8")
            t = int(now.timestamp())
            old = [f"{t - 90000} 9000"]                                                            # yesterday's log
            full = old + [f"{t - s} {3900 if s % 20 else 4100}" for s in range(3590, 0, -10)]
            for lines, want in ((old, "It must cover the whole test"), (full[:60], "gap of 50 minutes"), (full + [f"{t} "], "Every line")):
                watts.write_text("\n".join(lines), encoding="utf-8")
                self.assertIn(want, self.cli(path, "--end", "--watts", watts, page=self.PAGE)[2])
            watts.write_text("\n".join(full), encoding="utf-8")
            self.assertRegex(self.cli(path, "--end", "--watts", watts, page=self.PAGE)[1], r"(3,999|4,000)\.\d W on average")
            self.assertAlmostEqual(json.loads(path.read_text(encoding="utf-8"))["average_watts"], 4000, delta=1)

    @unittest.skipUnless(shutil.which("awk"), "needs awk")
    def test_guide_command_adds_up_an_exporters_gpus(self):
        guide = (ROOT / "studies/server_meter/SHARE_A_READING.md").read_text(encoding="utf-8")
        program = re.search(r"awk '(/\^DCGM[^']+)'", guide).group(1)
        page = """# TYPE DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL counter
DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL{gpu="0",modelName="NVIDIA H100 80GB"} 5000000123
DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL{gpu="1",modelName="NVIDIA H100 80GB"} 7.0e+09
DCGM_FI_DEV_BOARD_POWER_WATTS{gpu="0"} 700
"""
        for name in ("DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL", "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", "kepler_node_gpu_joules_total"):
            self.assertIn(f"`{name}`", guide)
            old = "DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL"
            out = subprocess.run(["awk", program.replace(old, name)], input=page.replace(old, name), capture_output=True, text=True, check=True).stdout
            self.assertEqual(out, "12000000123\n")

    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reading.json"
            self.assertIn("Could not read", self.cli(path)[2])
            self.assertEqual(self.cli("--new", path)[0], 0)
            self.assertIn("model is blank", self.cli(path)[2])
            path.write_text(json.dumps(GOOD), encoding="utf-8")
            self.assertIn("already exists", self.cli("--new", path)[2])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), GOOD)   # a finished reading survives
            code, out, _ = self.cli(path)
            self.assertEqual(code, 0)
            self.assertIn("Nothing has been sent yet", out)
            path.write_text("{", encoding="utf-8")
            self.assertEqual(self.cli(path)[0], 1)
            with self.assertRaises(SystemExit):
                self.cli()


if __name__ == "__main__":
    unittest.main()
