import json
import tempfile
import unittest
from pathlib import Path

from scripts import hourly_grid as hg
from scripts import request_patterns as rp


class HourlyGrid(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(hg.main(["--check"]), 0)

    def test_fuel_columns(self):
        names = {"Hydropower Excluding Pumped Storage (Adjusted)": "hydro", "Pumped Storage  (Adjusted)": "storage",
                 "Solar with Integrated Battery Storage (Adjusted)": "solar", "Battery Storage (Adjusted)": "storage",
                 "Natural Gas (Adjusted)": "gas", "Other Fuel Sources (Adjusted)": "unknown"}
        self.assertEqual({n: hg.fuel(n) for n in names}, names)

    def test_import_weights_the_year_by_generation(self):
        head = ["Balancing Authority", "Data Date", "Hour Number", "Net Generation (MW) from Coal (Adjusted)", "Net Generation (MW) from Wind with Integrated Battery Storage (Adjusted)"]
        rows = [["ERCO", "d", "1", "1,000", ""], ["ERCO", "d", "24", "", "3000"], ["ERCO", "d", "2", "", ""], ["XX", "d", "1", "5", "5"]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, body in zip(hg.EIA_FILES, (rows, []), strict=True):
                (folder / name).write_text("\n".join(",".join(f'"{c}"' for c in r) for r in [head, *body]))
            (folder / "gb.json").write_text(json.dumps({"2025-07-01T00:00Z": 100, "2025-07-01T00:30Z": 200, "2025-07-01T01:00Z": None}))
            original, hg.summarise = hg.summarise, lambda hours, annual: hours
            try:
                zones = hg.import_data(folder)["zones"]
            finally:
                hg.summarise = original
        self.assertEqual(zones["US-TEX-ERCO"], [(0, 820.0, 1000.0), (23, 11.0, 3000.0)])
        self.assertEqual(len(zones["GB"]), 2)

    def test_summary(self):
        s = hg.summarise([(h, 100.0 if h < 12 else 300.0, 1.0) for h in range(24)], 200.0)
        self.assertEqual((s["year_mean"], s["readings"], s["by_hour"][0]), (200.0, 24, 100.0))
        self.assertGreater(s["typical_off_annual"], 1.4)


class RequestPatterns(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(rp.main(["--check"]), 0)

    def test_both_layouts(self):
        self.assertEqual(rp.parse("2024-05-12 01:00:00.001163+00:00,1452,3\n"), (12 * 24 + 1, 1452, 3))
        self.assertEqual(rp.parse("7205,ChatGPT,472,18,490,Conversation log\n"), (2, 472, 18))

    def test_failures_and_part_hours_are_left_out(self):
        rows = ["head", *(f"{h * 3600},M,10,{o},0,x" for h, o in ((0, 1), (1, 2), (1, 0), (2, 3), (2, 3), (3, 4)))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.csv"
            path.write_text("\n".join(rows))
            s = rp.summarise(path)
        self.assertEqual((s["requests"], s["without_output"], s["hours"]), (5, 1, 2))
        self.assertEqual(s["hourly_requests"], {"mean": 2, "peak": 2})

    def test_reading_between_measured_lengths(self):
        # Energy per request is input x output here, so interpolation on log scales is exact.
        rows = [[i, o, float(i), 700] for i in rp.sweetspot.LENGTHS for o in rp.sweetspot.LENGTHS]
        for i, o in ((64, 64), (4096, 4096), (500, 290), (2511, 64)):
            self.assertAlmostEqual(rp.reading(rows, i, o) / (i * o), 1)

    def test_reading_refuses_lengths_that_were_not_run(self):
        for i, o in ((63, 64), (64, 5000)):
            with self.assertRaises(ValueError):
                rp.reading([[a, b, 1.0, 700] for a in rp.sweetspot.LENGTHS for b in rp.sweetspot.LENGTHS], i, o)

    def test_ratio_matches_the_sweetspot_test_at_a_measured_length(self):
        name = "Llama-3.1-8B-Instruct"
        read = {(i, o): j for i, o, j, _ in json.loads(rp.sweetspot.READINGS.read_text())["models"][name]}
        self.assertAlmostEqual(rp.busy_ratios(512, 256)[name],
                               rp.sweetspot.predict(*rp.sweetspot.MODELS[name], 512, 256)[1] / read[512, 256])


if __name__ == "__main__":
    unittest.main()
