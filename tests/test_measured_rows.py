"""Consistency checks for the small-machine and server-sensor power tables."""
import collections
import json
import unittest
from pathlib import Path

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
            self.assertAlmostEqual(row["server_w"] / row["tokens_s"], row["published_j_per_token"], delta=0.002)
            for low, mid, high in guesses.values():
                self.assertTrue(low < mid < high)


if __name__ == "__main__":
    unittest.main()
