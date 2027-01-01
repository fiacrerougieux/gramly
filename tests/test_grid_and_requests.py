import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import grid
from scripts import hourly_grid as hg
from scripts import request_patterns as rp

MIX = {f"BA{code}PR": 0.0 for code in hg.EPA_FUELS}


class HourlyGrid(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(hg.main(["--check"]), 0)

    def test_fuel_columns(self):
        names = {"Hydropower Excluding Pumped Storage (Adjusted)": "hydro", "Pumped Storage  (Adjusted)": "storage", "Hydropower and Pumped Storage (Adjusted)": "hydro",
                 "Solar with Integrated Battery Storage (Adjusted)": "solar", "Battery Storage (Adjusted)": "storage",
                 "Natural Gas (Adjusted)": "gas", "Other Fuel Sources (Adjusted)": "unknown"}
        self.assertEqual({n: hg.fuel(n) for n in names}, names)

    def test_import_weights_the_year_by_generation(self):
        head = ["Balancing Authority", "Data Date", "Hour Number", "Demand (MW) (Adjusted)", "Total Interchange (MW) (Adjusted)", "Net Generation (MW) from Coal (Adjusted)", "Net Generation (MW) from Wind with Integrated Battery Storage (Adjusted)"]
        rows = [["ERCO", "d", "1", "1,000", "-100", "1,000", ""], ["ERCO", "d", "24", "3000", "-300", "", "3000"],
                ["ERCO", "d", "2", "", "", "", ""], ["XX", "d", "1", "5", "5", "5", "5"]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, body in zip(hg.EIA_FILES, (rows, []), strict=True):
                (folder / name).write_text("\n".join(",".join(f'"{c}"' for c in r) for r in [head, *body]))
            (folder / "gb.json").write_text(json.dumps({"2025-07-01T00:00Z": 100, "2025-07-01T00:30Z": 200, "2025-07-01T01:00Z": None}))
            with (mock.patch.object(hg, "summarise", lambda hours, annual: {"hours": hours}),
                  mock.patch.object(hg, "corrections", lambda *_: (grid.EIA_FOSSIL_SCALE, grid.EIA_OTHER, grid.EIA_OTHER_STORAGE)),
                  mock.patch.object(hg, "read_epa", lambda path: {"ERCO": {"BAC2ERTA": 1000.0, **MIX, "BACLPR": 1.0}})):
                zones = hg.import_data(folder)["zones"]
        self.assertEqual(zones["US-TEX-ERCO"], {"hours": [(0, 820.0 + 820.0 * (grid.EIA_FOSSIL_SCALE["US-TEX-ERCO"] - 1), 1000.0), (23, 11.0, 3000.0)], "net_imports": 0.1,
                                                "epa_2023": {"direct": 453.6, "lifecycle": 489.4, "fossil_scale": 0.597}})
        self.assertEqual(len(zones["GB"]["hours"]), 2)

    def test_epa_figure_adds_supply_and_construction(self):
        # 453.6 g measured. Half coal scales by 820/760, half wind adds 0.5 x 11.
        self.assertEqual(hg.epa_area({"BAC2ERTA": 1000.0, **MIX, "BACLPR": 0.5, "BAWIPR": 0.5}),
                         {"direct": 453.6, "lifecycle": 494.9, "fossil_scale": 1.194})
        self.assertEqual(hg.epa_area({"BAC2ERTA": 0.0, **MIX, "BAHYPR": 1.0}), {"direct": 0.0, "lifecycle": 24.0, "fossil_scale": None})

    def test_corrections_come_from_epa_and_eias_2023_mix(self):
        head = ["Balancing Authority"] + [f"Net Generation (MW) from {f} (Adjusted)" for f in ("Coal", "Wind", "Other Fuel Sources")]
        epa = {"ERCO": {"BAC2ERTA": 1000.0, "BANGENAN": 200.0, **MIX, "BACLPR": 0.5, "BAWIPR": 0.4, "BABMPR": 0.1},
               "PJM": {"BAC2ERTA": 1000.0, "BANGENAN": 200.0, **MIX, "BACLPR": 0.5, "BAWIPR": 0.5},
               "CISO": {"BAC2ERTA": 1.0, "BANGENAN": 200.0, **MIX, "BACLPR": 0.01, "BAWIPR": 0.9, "BAGTPR": 0.09}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # ERCO agrees with EPA's totals, so its own mix is used. PJM reports half the power, so EPA's is.
            for name, rows in ((hg.EIA_2023_FILES[0], [["ERCO", 105, 75, 20], ["PJM", 50, 50, 0]]), (hg.EIA_2023_FILES[1], []),
                               (hg.EIA_FILES[0], [["CISO", 1, 9, 5], ["CISO", 1, 9, -4], ["ERCO", 1, 1, 5]]), (hg.EIA_FILES[1], [])):
                (folder / name).write_text("\n".join(",".join(f'"{c}"' for c in r) for r in [head, *rows]))
            scales, others, storage = hg.corrections(folder, epa)
            measured = 453.59237
            self.assertEqual(scales, {"US-TEX-ERCO": round(measured * 200 / (105 * 760), 3), "US-MIDA-PJM": round(measured / 380, 3)})
            self.assertEqual((others, storage), ({"US-TEX-ERCO": (1.0, 0.0)}, {"US-CAL-CISO"}))
            with mock.patch.object(hg, "read_epa", lambda path: epa), self.assertRaisesRegex(SystemExit, "Update grid.py first"):
                hg.import_data(folder)

    def test_other_power_is_split_by_area(self):
        life = grid.FACTORS["lifecycle"]
        self.assertEqual(grid._eia_intensity({"unknown": 1.0}, "US-NW-PACW", "lifecycle"), life["biomass"])
        self.assertEqual(grid._eia_intensity({"unknown": 1.0}, "US-CAL-CISO", "lifecycle"), life["storage"])
        self.assertAlmostEqual(grid._eia_intensity({"unknown": 1.0}, "US-NW-NEVP", "lifecycle"), 0.01 * life["biomass"] + 0.99 * life["geothermal"])
        self.assertEqual(grid._eia_intensity({"unknown": 1.0}, "ZZ", "lifecycle"), life["unknown"])

    def test_live_us_readings_use_epas_measured_fossil_rate(self):
        self.assertIsNone(grid._eia_intensity({}, "US-TEX-ERCO", "direct"))
        self.assertEqual(grid._eia_intensity({"coal": 1.0}, "ZZ", "direct"), grid.FACTORS["direct"]["coal"])

    def test_corrected_zones_use_the_balancing_area(self):
        zones = json.loads(hg.DATA.read_text())["zones"]
        for z in ("US-TEN-TVA", "US-NW-NEVP", "US-NW-PACE"):
            with self.subTest(zone=z):
                self.assertEqual(hg.ANNUAL[z]["intensity"], zones[z]["epa_2023"]["lifecycle"])
                self.assertEqual(hg.ANNUAL[z]["direct_intensity"], zones[z]["epa_2023"]["direct"])

    def test_study_uses_the_current_annual_figures(self):
        for z, v in json.loads(hg.DATA.read_text())["zones"].items():
            with self.subTest(zone=z):
                self.assertEqual(v["annual_factor"], hg.ANNUAL[z]["intensity"])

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
