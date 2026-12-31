"""Load scenarios: measured ranges, equal treatment, and the same numbers in Python and the browser."""
import copy
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import mcp_server
import token_carbon as tc
from scripts import headline_results as headline

ROOT = Path(__file__).resolve().parents[1]


def call(**kw):
    gen = {"model": "deepseek/deepseek-r1", "provider_name": kw.pop("provider", "DeepInfra"),
           "tokens_prompt": 1500, "tokens_completion": 500}
    return tc.footprint(gen, offline=True, **kw)


class LoadScenarios(unittest.TestCase):
    def test_cases_rise_without_overlap_and_carry_no_midpoint(self):
        cases = call().load_scenarios()
        self.assertEqual([c["key"] for c in cases], ["busy", "moderate", "light"])
        for a, b in zip(cases, cases[1:]):
            self.assertLess(a["usage_g_low"], a["usage_g_high"])
            self.assertLess(a["usage_g_high"], b["usage_g_low"])
        self.assertFalse([k for c in cases for k in c if "mid" in k])

    def test_idle_power_is_not_counted_twice(self):
        light = tc.load_scenarios(1.11, 2.22, 1.11)[2]
        self.assertAlmostEqual(light["usage_g_high"], tc.LOAD_SCENARIOS[2][3])
        self.assertAlmostEqual(light["energy_wh_high"], 2 * tc.LOAD_SCENARIOS[2][3])

    def test_no_cases_when_the_load_is_set_or_the_chip_is_not_a_gpu(self):
        for kw in ({"serving_regime": "interactive"}, {"batch": 8}, {"speculative": "mtp"}, {"provider": "Groq"}):
            with self.subTest(kw):
                fp = call(**kw)
                self.assertEqual(fp.load_scenarios(), [])
                self.assertNotIn("server load unknown", fp.summary())
        self.assertEqual(tc.server_footprint(next(iter(tc.SERVER_PROFILES)), zones=["FR"]).load_scenarios(), [])

    def test_summary_puts_the_cases_before_the_default(self):
        text = call().summary()
        self.assertLess(text.index("Quiet H100 server"), text.index("default model"))
        self.assertNotIn("e+", text.split("default model")[0])

    def test_mcp_result_carries_the_cases(self):
        out = mcp_server._fp_to_dict(call())
        self.assertEqual(len(out["load_scenarios"]), 3)
        self.assertIn("Illustrative", out["load_scenario_note"])

    def test_readme_states_the_measured_ranges(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for _, _, lo, hi, where in tc.LOAD_SCENARIOS:
            self.assertIn(f"| {lo:g} to {hi:g} | {where[0].upper() + where[1:]} |", readme)

    def test_drift_from_the_measurements_is_caught(self):
        data = json.loads(headline.DATA.read_text(encoding="utf-8"))
        page = (ROOT / "app/public/dashboard.js").read_text(encoding="utf-8")
        self.assertEqual(headline.scenario_problems(data, tc.LOAD_SCENARIOS, page), [])
        summary = (ROOT / "app/src/summary.ts").read_text(encoding="utf-8")
        self.assertEqual(headline.scenario_problems(data, tc.LOAD_SCENARIOS, summary), [])
        self.assertTrue(headline.scenario_problems(data, tc.LOAD_SCENARIOS, page.replace("2.8, 15]", "2.8, 16]")))
        self.assertTrue(headline.scenario_problems(data, tc.LOAD_SCENARIOS, page.replace("IDLE_ALLOWANCE = 1.11", "IDLE_ALLOWANCE = 1.2")))
        moved = copy.deepcopy(data)
        moved["load_scenarios"]["light"]["hours"] = 5
        self.assertTrue(headline.scenario_problems(moved, tc.LOAD_SCENARIOS, page))

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_browser_gives_the_same_cases(self):
        code = ("const {loadScenarios:f}=require('./docs/estimator.js');"
                "console.log(JSON.stringify([f(300),f(300,'interactive'),f(300,'single_node',true)]))")
        cases, other, chip = json.loads(subprocess.check_output(["node", "-e", code], cwd=ROOT))
        self.assertEqual((other, chip), ([], []))
        for js, py in zip(cases, tc.load_scenarios(300, 1), strict=True):
            self.assertEqual((js["key"], js["label"], js["where"]), (py["key"], py["label"], py["measured_on"]))
            self.assertAlmostEqual(js["lo"], py["usage_g_low"])
            self.assertAlmostEqual(js["hi"], py["usage_g_high"])


if __name__ == "__main__":
    unittest.main()
