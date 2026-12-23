"""Check the runtime selector against the separate retrospective study and browser."""
import contextlib
import io
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import patch

import token_carbon as tc
from scripts import serving_candidate, validate_candidate


class ServerProfileTests(unittest.TestCase):
    key = "h200-mixtral-8x7b-server"

    def test_all_profiles_reproduce_the_independent_calculation(self):
        data = json.loads(validate_candidate.SNAP.read_text(encoding="utf-8"))
        self.assertEqual(tc.SERVER_PROFILES, validate_candidate.profiles(data))
        self.assertEqual(len(tc.SERVER_PROFILES), 18)
        refs = validate_candidate.references(data)
        for case, watts, speed in validate_candidate.wall_rows():
            key = f"{case.gpu}-{case.workload}-{case.mode.lower()}"
            for source, readings, joules, quality in (
                ("server_forecast", {}, serving_candidate.estimate(case, refs), 3),
                ("server_rate", {"aggregate_tps": speed}, serving_candidate.with_rate(case, speed), 2),
                ("server_ac", {"aggregate_tps": speed, "ac_w": watts}, watts / speed, 1),
            ):
                with self.subTest(key=key, source=source):
                    fp = tc.server_footprint(key, pue=1.25, zones=["FR"], **readings)
                    self.assertAlmostEqual(fp.energy_wh * 3600 / fp.tokens_out / 1.25, joules)
                    self.assertAlmostEqual(fp.energy_wh * fp.zones[0]["carbonIntensity"] / 1000, fp.usage_g_mid)
                    self.assertEqual(fp.provenance["energy_source"], source)
                    self.assertEqual(fp.provenance["hw_gpus"], 8)
                    self.assertEqual(fp.data_quality["energy"], quality)
                    self.assertEqual(fp.idle_overhead, 1)
                    self.assertIsNone(fp.prefill_wh)
                    self.assertFalse(fp.token_split_g)
                    self.assertIsNone(fp.inferencex_benchmark)
                    self.assertIsNone(fp.provenance["range_coverage"])
                    self.assertNotIn("1/21", fp.summary())
                    self.assertLessEqual(fp.energy_wh_low, fp.energy_wh)
                    self.assertGreaterEqual(fp.energy_wh_high, fp.energy_wh)

    def test_target_readings_do_not_leak_into_forecast(self):
        data = json.loads(validate_candidate.SNAP.read_text(encoding="utf-8"))
        poisoned = [(case, math.nan, math.nan) for case, _, _ in validate_candidate.wall_rows()]
        with patch.object(validate_candidate, "wall_rows", return_value=poisoned):
            self.assertEqual(tc.SERVER_PROFILES, validate_candidate.profiles(data))

    def test_matched_window_and_hardware_allocation(self):
        a = tc.server_footprint(self.key, aggregate_tps=10000, ac_w=6000, pue=1, zones=["FR"])
        b = tc.server_footprint(self.key, aggregate_tps=20000, ac_w=6000, pue=1, zones=["FR"])
        self.assertAlmostEqual(a.energy_wh, 2 * b.energy_wh)
        self.assertAlmostEqual(a.embodied_g, 2 * b.embodied_g)
        self.assertAlmostEqual(a.energy_wh_low, a.energy_wh_high)
        self.assertAlmostEqual(a.energy_wh, 145 * 6000 / 10000 / 3600)

    def test_unsupported_or_incomplete_inputs_fail_closed(self):
        for value in [0, -1, True, "50", math.inf, math.nan]:
            for kwargs in [{"aggregate_tps": value}, {"aggregate_tps": 5000, "ac_w": value}]:
                with self.subTest(**kwargs), self.assertRaises(ValueError):
                    tc.server_footprint(self.key, **kwargs)
        with self.assertRaises(ValueError):
            tc.server_footprint(self.key, ac_w=6000)
        with self.assertRaises(ValueError):
            tc.server_footprint("b300-llama2-70b-server")
        gen = dict(model=tc.SERVER_PROFILES[self.key]["model"], tokens_prompt=500, tokens_completion=145)
        for overrides in [{"tokens_prompt": 499}, {"tokens_completion": 146}, {"native_tokens_cached": 1},
                          {"model": "other"}, {"quantization": "bf16"}]:
            with self.subTest(**overrides), self.assertRaises(ValueError):
                tc.footprint(gen | overrides, server_profile=self.key, offline=True)
        for kwargs in [{"hardware": "b200"}, {"serving_regime": "interactive"}, {"batch": 8},
                       {"speculative": "eagle"}, {"active_b": 12}, {"quantization": "int8"}]:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                tc.footprint(gen, server_profile=self.key, offline=True, **kwargs)
        with self.assertRaises(ValueError):
            tc.footprint(gen, aggregate_tps=50, offline=True)

    def test_even_a_similar_stream_is_not_a_server_measurement(self):
        gen = dict(model=tc.SERVER_PROFILES[self.key]["model"], tokens_prompt=500,
                   tokens_completion=145, streamed=True, generation_time=2900, quantization="fp8")
        f = tc.footprint(gen, hardware="h200", batch=256, offline=True, zones=["FR"])
        self.assertIsNone(f.provenance["server"])
        self.assertGreater(f.provenance["energy_tier"], 0)
        self.assertEqual(f.provenance["energy_method"], tc.ENERGY_METHODS[f.provenance["energy_source"]])
        self.assertGreater(f.idle_overhead, 1)
        self.assertTrue(f.token_split_g)

    def test_cli_works_offline_without_a_prompt(self):
        out = io.StringIO()
        with patch.object(tc, "CarbonOpenRouter") as api, contextlib.redirect_stdout(out):
            self.assertEqual(tc.main(["--server-profile", self.key, "--zones", "FR", "--json",
                                      "--aggregate-tps", "20000", "--ac-w", "5700"]), 0)
            api.assert_not_called()
        result = json.loads(out.getvalue())
        self.assertEqual(result["provenance"]["energy_source"], "server_ac")
        self.assertIn("data/server_profiles.json", result["run_provenance"]["inputs"])

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_browser_matches_python_all_methods(self):
        code = """
        const {estimateServer,SERVER_PROFILES}=require('./docs/estimator.js');
        const rows=[];
        for(const key of Object.keys(SERVER_PROFILES)){
          for(const [t,w] of [[null,null],[12500,null],[12500,6000]]){
            rows.push([key,t,w,estimateServer(key,t,w)]);
          }
          for(const args of [[null,6000],[0,null],[false,500],[-1,1],[3,NaN],[Infinity,1]]){
            require('node:assert').throws(()=>estimateServer(key,...args));
          }
        }
        console.log(JSON.stringify(rows));
        """
        rows = json.loads(subprocess.check_output(["node", "-e", code], cwd=validate_candidate.ROOT))
        self.assertEqual(len(rows), 54)
        for key, rate, watts, web in rows:
            with self.subTest(profile=key, method=web["method"]):
                fp = tc.server_footprint(key, aggregate_tps=rate, ac_w=watts, pue=1, zones=["FR"])
                self.assertEqual(web["method"], fp.provenance["energy_method"])
                self.assertAlmostEqual(web["itMid"], fp.energy_wh)
                self.assertAlmostEqual(web["itLo"], fp.energy_wh_low)
                self.assertAlmostEqual(web["itHi"], fp.energy_wh_high)
                self.assertAlmostEqual(web["emb"], fp.embodied_g * 1000)
                self.assertAlmostEqual(web["embLo"], (fp.g_per_out_token_low * fp.tokens_out - fp.usage_g_low) * 1000)
                self.assertAlmostEqual(web["embHi"], (fp.g_per_out_token_high * fp.tokens_out - fp.usage_g_high) * 1000)
