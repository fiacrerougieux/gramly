"""Consistency checks for the small-machine and server-sensor power tables."""
import collections
import json
import unittest
from pathlib import Path

import token_carbon as tc
from scripts import validate_light_load as light

ROOT = Path(__file__).resolve().parents[1]
OPEN = {"Apache-2.0", "MIT", "CC-BY-4.0"}
HELD_BACK = ("rothgar", "trx50-arc", "strix-halo-guide", "greenaisubmission", "geerling")


class SmallMachines(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / "data/small_machine_power.json").read_text(encoding="utf-8")
        data = json.loads(self.text)
        self.rows, self.sources = data["rows"], data["_meta"]["sources"]

    def test_energy_per_token_follows_from_watts_and_rate(self):
        for r in self.rows:
            if "watts" in r:
                self.assertAlmostEqual(r["watts"] / r["output_tok_s"] / r["j_per_token"], 1, delta=0.01, msg=r["id"])
            else:
                self.assertEqual(r["not_comparable"], "draft", r["id"])

    def test_every_row_has_a_pinned_open_source(self):
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        self.assertEqual(collections.Counter(r["source"] for r in self.rows),
                         {"inferd": 532, "gb10-cluster-bench": 53, "yt-experiment-002": 33, "strix-halo-energy": 32, "wattlab": 9})
        for r in self.rows:
            source = self.sources[r["source"]]
            self.assertIn(source["license"], OPEN)
            self.assertRegex(source["commit"], r"^[0-9a-f]{40}$")
            self.assertLess(r["file"], len(source["files"]))

    def test_projects_without_an_open_licence_stay_out(self):
        for name in HELD_BACK:
            self.assertNotIn(name, self.text.lower())


class ServerSensor(unittest.TestCase):
    def test_published_energy_matches_power_and_rate(self):
        for row, guesses in light.sensor_sweep():
            self.assertAlmostEqual(row["server_w"] / row["tokens_s"] / row["published_j_per_token"], 1, delta=0.002)
            for low, mid, high in guesses.values():
                self.assertTrue(low < mid < high)

    def test_agent_range_covers_the_measured_server_share(self):
        """The range must span the GPU-only shortfall measured on agent tasks, with the mid near the model that fills its GPUs."""
        missed = json.loads(light.SENSOR_DATA.read_text(encoding="utf-8"))["_meta"]["agent_gpu_missed_share"]
        ratio = {m: [1 / (1 - x) for x in v] for m, v in missed.items()}
        low, mid, high = tc.AGENTIC_SINGLE_STREAM_IT_TO_GPU
        self.assertLess(low, min(ratio["qwen3.8-27b"]))
        self.assertAlmostEqual(high, max(ratio["gpt-oss-20b"]), delta=0.05)
        self.assertAlmostEqual(mid, max(ratio["qwen3.8-27b"]), delta=0.1)

    def test_server_watts_follow_from_gpu_watts_across_engines(self):
        rows = light.engine_check()
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertGreater(r["server_w"], r["gpu_w"])
            self.assertAlmostEqual(r["predicted_w"] / r["server_w"], 1, delta=0.1, msg=r["engine"])

    def test_twenty_user_runs_agree_with_the_server_sensor(self):
        rows = light.load_test()
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertLess(r["gpu_w"], r["server_w"])
            self.assertAlmostEqual(r["predicted_w"] / r["server_w"], 1, delta=0.06, msg=r["model"])
            self.assertTrue(r["low"] < r["mid"] < r["high"])
            self.assertEqual(r["idle_gpu"] == 0, r["gpus"] == 8)

    def test_liquid_profile_fits_the_liquid_rack_better_than_air(self):
        r = light.rack_check()
        self.assertTrue(r["gpu_w"] < r["server_w"] < r["rack_w"])
        miss = {k: abs(w / r["rack_w"] - 1) for k, w in r["predicted"].items()}
        self.assertLess(miss["liquid_orv3"], 0.05)
        self.assertLess(miss["liquid_orv3"], miss["air_node"])
        self.assertAlmostEqual(r["rack_kwh"] * 3.6e6 / r["output_tokens"], 0.87, delta=0.005)

    def test_conversion_scales_the_host_base_with_gpu_count(self):
        self.assertAlmostEqual(light.server_from_gpu(0, 8), 4 * light.server_from_gpu(0, 2))

    def test_engine_token_counts_disagree_so_energy_per_token_is_not_scored(self):
        data = json.loads(light.ENGINE_DATA.read_text(encoding="utf-8"))
        over = {r["engine"] for r in light.engine_check() if r["implied_tokens"] > data["_meta"]["max_output_tokens"]}
        self.assertEqual(over, {"TensorRT-LLM", "vLLM"})


if __name__ == "__main__":
    unittest.main()
