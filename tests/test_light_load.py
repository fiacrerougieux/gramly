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

    def test_baselines_learn_only_from_earlier_days(self):
        def on(day, h, watts, out=0):
            return {**hour(watts, out), "hour_utc": f"2026-01-{day:02}T{h:02}:00"}
        hours = [on(1, 0, 1000), on(1, 1, 1000), on(1, 2, 1000), on(1, 3, 2000, 3600), on(2, 0, 4000, 3600), on(2, 1, 9000)]
        result = light.baselines(hours, 1)
        self.assertEqual((result["idle_w"], result["constant_w"], result["train_hours"]), (1000, 2000, 1))
        scores = {label: (n, e) for label, n, e in result["groups"] if n}["All later hours"]
        self.assertEqual(scores[0], 1)  # the idle hour has no tokens to score
        self.assertAlmostEqual(scores[1]["constant"][0], 2)
        self.assertAlmostEqual(scores[1]["constant"][1], 0.5)
        self.assertAlmostEqual(scores[1]["idle"][1], 0.25)

    def test_constant_power_is_hard_to_beat_on_quiet_hours(self):
        result = light.baselines(light.usable(light.load()))
        scores = {label: e for label, _, e in result["groups"]}
        self.assertAlmostEqual(result["constant_w"], 2729, delta=1)
        self.assertLess(scores["All later hours"]["constant"][0], 1.07)
        self.assertGreater(scores["20 steady users"]["constant"][0], 1.3)
        self.assertGreater(scores["20 steady users"]["idle_plus"][0], 1.2)   # closer than constant power, still not close

    def test_profile_conversion_matches_the_estimator_constants(self):
        self.assertAlmostEqual(light.server_from_gpu(4000), light.tc.SERVER_NON_GPU_W + light.tc.SERVER_GPU_SLOPE * 4000)
        self.assertAlmostEqual(light.server_from_gpu(4000, 8, "liquid_orv3"), 130 * 8 + 1.25 * 4000)

    def test_air_conversion_predicts_servers_it_never_saw(self):
        rows = light.cooling_check()
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertTrue(r["air_inside"], r["model"])
            self.assertAlmostEqual(r["air_ratio"], 1, delta=0.04)

    def test_liquid_conversion_misses_are_kept_visible(self):
        rows = {r["model"]: r for r in light.cooling_check()}
        self.assertEqual([m for m, r in rows.items() if not r["liquid_inside"]], ["X-CLIP"])
        self.assertEqual(sum(r["liquid_ratio"] > 1.04 for r in rows.values()), 6)
        for r in rows.values():
            if r["kind"] == "language":
                self.assertLess(r["predicted_saving"], r["saving"])

    def test_one_multiplier_fails_on_quiet_servers(self):
        scores = {label: (one[0], base[0]) for label, _, one, base in light.multiplier_check(light.usable(light.load()))}
        self.assertLess(scores["8x H100, air, training"][0], 1.08)
        self.assertGreater(scores["8x H100, quiet hours"][0], 1.6)
        self.assertLess(scores["8x H100, quiet hours"][1], 1.03)
        # Cold plates are the one group where the base plus slope is no better.
        self.assertEqual([k for k, (one, base) in scores.items() if base >= one], ["8x H100, liquid, training"])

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
