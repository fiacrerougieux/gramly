"""Checks for the page about servers with nothing to do."""
import re
import unittest

from scripts import validate_light_load as light, waiting


class WaitingTests(unittest.TestCase):
    def setUp(self):
        self.values = waiting.values()

    def test_page_and_report_give_the_same_readings(self):
        report = light.REPORT.read_text(encoding="utf-8")
        v = self.values
        for text in (f'**{v["WAIT_MONTH"]} joules per output token**', f'over {v["WAIT_HOURS"]} metered hours',
                     f'no requests in {v["WAIT_EMPTY"]} of those hours', f'about {v["WAIT_IDLE"]} W', f'server power rises by {v["WAIT_RISE"]}'):
            self.assertIn(text, report)
        for watts, joules in re.findall(r"watts: </span>([\d,]+)<.*?token: </span>([\d.,]+)<", v["FIG_WAIT_LOAD"]):
            self.assertRegex(report, rf"\| {watts} \| {re.escape(joules)}")

    def test_every_load_group_is_drawn(self):
        hours = light.usable(light.load())
        self.assertEqual(self.values["FIG_WAIT_LOAD"].count('class="name"'), len(light.bins(hours, 2500)))

    def test_bars_stay_inside_the_chart(self):
        for name, figure in self.values.items():
            if name.startswith("FIG"):
                for share in re.findall(r"--v:([\d.]+)", figure):
                    self.assertTrue(0 < float(share) <= 1, name)

    def test_an_open_program_always_costs_power_and_the_setting_removes_it(self):
        for name, empty, loaded, fixed in waiting.GPUS:
            with self.subTest(gpu=name):
                self.assertGreater(loaded, empty)
                self.assertLess(abs(fixed - empty), 2)

    def test_first_fix_matches_its_gpu_readings(self):
        _, _, loaded, fixed = waiting.GPUS[0]
        self.assertEqual(waiting.FIXES[0][2], f"−{1 - fixed / loaded:.0%}")


if __name__ == "__main__":
    unittest.main()
