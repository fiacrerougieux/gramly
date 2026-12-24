"""Offline checks for the lightly loaded server comparison."""
import math
import unittest

from scripts import validate_light_load as light


def hour(watts, out=0, coverage=1.0):
    return {"pdu_coverage": coverage, "server_w": watts, "gpu_w": 900.0, "tokens": {"gpt_oss_120b": [out, out]} if out else {}}


class LightLoad(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(light.main(["--check"]), 0)

    def test_joules_per_token_weights_by_energy_not_by_hour(self):
        s = light.score([hour(1000, 3600), hour(3000, 36000)], idle_w=1000)
        self.assertAlmostEqual(s["measured"], 4000 * 3600 / 39600)
        self.assertAlmostEqual(s["extra"], 2000 * 3600 / 39600)

    def test_idle_hours_count_against_the_month(self):
        busy = light.score([hour(2500, 3600)], 2500)
        month = light.score([hour(2500, 3600), hour(2500)], 2500)
        self.assertAlmostEqual(month["measured"], 2 * busy["measured"])
        self.assertAlmostEqual(month["mid"], busy["mid"])

    def test_idle_power_skips_hours_beside_traffic(self):
        self.assertEqual(light.idle_watts([hour(1), hour(2), hour(3, 10), hour(4), hour(5), hour(6)]), [1, 5, 6])

    def test_partly_metered_hours_are_dropped(self):
        self.assertEqual(light.usable({"hours": [hour(1, coverage=0.5), hour(2)]}), [hour(2)])

    def test_each_active_hour_lands_in_one_group(self):
        data = light.load()
        hours = light.usable(data)
        groups = light.bins(hours, 2500)
        self.assertEqual(sum(s["hours"] for _, s in groups), sum(bool(h["tokens"]) for h in hours))
        measured = [s["measured"] for _, s in groups]
        self.assertEqual(measured, sorted(measured, reverse=True))

    def test_single_model_groups_exclude_mixed_hours(self):
        mixed = hour(2600, 1000)
        mixed["tokens"]["llama4_scout"] = [10, 500]
        self.assertEqual(light.bins([mixed], 2500, "gpt_oss_120b"), [])
        self.assertEqual(len(light.bins([mixed], 2500)), 1)

    def test_source_data_is_consistent_and_anonymous(self):
        data = light.load()
        self.assertEqual(data["_meta"]["license"], "CC-BY-4.0")
        self.assertNotIn("user_", light.DATA.read_text(encoding="utf-8"))
        self.assertEqual(len({h["hour_utc"] for h in data["hours"]}), len(data["hours"]))
        for h in light.usable(data):
            self.assertTrue(math.isfinite(h["server_w"]))
            self.assertGreater(h["server_w"], h["gpu_w"])
        for r in data["sensor_check"]:
            self.assertAlmostEqual(r["bmc_w"] / r["pdu_w"], 1, delta=0.02)


if __name__ == "__main__":
    unittest.main()
