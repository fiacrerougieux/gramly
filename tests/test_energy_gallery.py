"""Tests for the Energy Anatomy Model Gallery generator and outputs."""
import csv
import itertools
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EnergyGalleryTests(unittest.TestCase):
    def test_check_flag_passes_offline(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_energy_gallery.py"), "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("Energy gallery OK", proc.stdout)

    def test_json_csv_and_html_parity(self):
        data = json.loads((ROOT / "data" / "energy_gallery.json").read_text(encoding="utf-8"))
        models = data["models"]
        summ = data["_meta"]["summary"]
        self.assertEqual(len(models), summ["total_models"])
        self.assertGreaterEqual(summ["open_weight_models"], 30)
        self.assertGreaterEqual(summ["closed_weight_models"], 12)
        self.assertGreaterEqual(summ["metered_models"], 10)

        with (ROOT / "data" / "energy_gallery.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(models))

        page = (ROOT / "docs" / "lab" / "gallery.html").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", page)
        self.assertIn("Energy gallery", page)
        pairs = list(itertools.combinations(models, 2))
        overlaps = sum(a["g_low"] <= b["g_high"] and b["g_low"] <= a["g_high"] for a, b in pairs)
        self.assertIn(f"Ranges overlap for <span>{overlaps / len(pairs):.0%}</span> of model pairs", page)
        self.assertIn("Compare two models", page)
        self.assertIn('id="sel-a"', page)
        self.assertIn('id="sel-b"', page)
        self.assertIn('data-slot="a"', page)
        self.assertIn('id="btn-diff-svg"', page)
        self.assertIn('id="btn-diff-png"', page)
        self.assertIn('id="m-dl-svg"', page)
        self.assertIn('id="m-dl-png"', page)
        self.assertIn('id="timeline"', page)
        self.assertIn("How much energy does each chip use?", page)
        self.assertIn('id="bibtex-box"', page)
        self.assertIn("sebastianraschka.com/llm-architecture-gallery", page)
        priced = sum(1 for m in models if m.get("cost_ref_usd") is not None)
        self.assertGreaterEqual(priced, 25)
        for m in models:
            self.assertGreater(m["g_mid"], 0)
            self.assertLessEqual(m["g_low"], m["g_mid"])
            self.assertGreaterEqual(m["g_high"], m["g_mid"])
            self.assertAlmostEqual(sum(m["stack"].values()), 1.0, places=2)
            self.assertIn(f'data-id="{m["id"]}"', page)


if __name__ == "__main__":
    unittest.main()
