"""Decision policy, meter boundaries, data contracts and offline publication."""
from __future__ import annotations

import csv
from dataclasses import replace
from itertools import product
import json
from math import fsum
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import build_reporting as build, disclosure_value as value, measured_factors as meters
from tests.test_routing_study import example


class DisclosureValue(unittest.TestCase):
    def test_exact_values_shared_zones_and_overlapping_benefits(self):
        a, b, c = example("A", [10, 90]), example("B", [40]), example("C", [10, 90])
        self.assertEqual(value.benefit([a, b], "A"), 15)
        self.assertEqual(value.benefit([a, b], "B"), 0)
        self.assertEqual(value.benefit([a, a, b]), 15)
        self.assertEqual(value.benefit([a, c, b]), 22.5)
        self.assertEqual(value.benefit([a, a]), 0)
        self.assertEqual(value.benefit([a, b], "absent"), 0)
        # Same provider, two different placement distributions. Reveal together.
        d = example("A", [5, 10, 100])
        oracle = fsum(min(x, y, 40) for x, y in product(a.intensities, d.intensities)) / 6
        self.assertAlmostEqual(value.informed_mean([a, b, d], "A"), oracle)
        invalid = replace(a, location=("A", ("X", "Y"), (0.2, 0.9)))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            value.benefit([invalid])
        with self.assertRaisesRegex(ValueError, "increased"):
            value.benefit([replace(a, mean_mg=0)])

    def test_signal_noise_and_known_zone_controls(self):
        a, b = example("A", [10, 90]), example("B", [40])
        self.assertEqual(value.benefit([a, b], signal=0), 0)
        self.assertEqual(value.benefit([a, b], signal=0.5), 5)
        self.assertEqual(value.benefit([a, b], signal=1), 15)
        with self.assertRaisesRegex(ValueError, "reliability"):
            value.informed_mean([a, b], signal=1.01)
        self.assertEqual(value.joint_mean([a, b], zones=False), 40)
        self.assertEqual(value.joint_mean([a, b]), 25)
        self.assertEqual(value.joint_mean([example("A", [0]), b]), 0)

    def test_exact_uniform_minimum_and_shared_supplier_crossing(self):
        # Two independent uniform [10, 20] variables have E[min] = 10 + 10/3.
        def uniform(provider, zones):
            c = example(provider, zones)
            c.score.pue, c.pue_span = 1.5, 0.5
            c.mean_mg *= 1.5
            return c

        x = uniform("A", [10])
        y = uniform("B", [10])
        self.assertAlmostEqual(value.joint_mean([x, y]), 10 + 10/3)
        self.assertAlmostEqual(value.joint_mean([x, x]), 15)
        self.assertAlmostEqual(value.joint_mean([x, y, uniform("C", [10])]), 12.5)
        # One provider's fixed 15 wins on the upper half of the shock.
        self.assertAlmostEqual(value.joint_mean([x, example("A", [15])]), 13.75)
        # Alone, learning the zone or PUE cannot beat 15. Together they can.
        z = uniform("A", [10, 30])
        fixed = example("B", [15])
        self.assertEqual(value.informed_mean([z, fixed]), 15)
        result = value.signal_tests([z, fixed])
        self.assertEqual(result["pue_only_mg"], 15)
        self.assertAlmostEqual(result["zone_and_pue_mg"], 14.375)
        self.assertAlmostEqual(result["pue_after_zone_mg"], 0.625)
        self.assertAlmostEqual(value.joint_mean([fixed, z, z]), 14.375)

    def test_pue_is_shared_only_within_a_provider(self):
        a, b = example("A", [30]), example("B", [31])
        for row in (a, b):
            row.score.pue = 1.1
            row.score.pue_low = 1.0
            row.score.pue_high = 1.25
            row.pue_span = .1
        self.assertTrue(value.pue_switch([a, b]))
        b.score.provider_name = "A"
        self.assertFalse(value.pue_switch([a, b]))
        self.assertFalse(value.pue_switch([a, b], wide=True))

    def test_policy_changes_include_withdrawal_and_reversal(self):
        c = example("A", [10, 90])
        c.score.energy_wh_low = c.score.energy_wh_mid = c.score.energy_wh_high = 1
        with patch.object(value, "decision", side_effect=[None, "B"]):
            self.assertEqual(value.transitions([c], c.location, "A"),
                             dict(recommend=0, withdraw=.5, reverse=.5, unchanged=0))
        self.assertEqual(len(c.score.zones), 2)
        c.score.task_cost_usd = None
        with self.assertRaisesRegex(ValueError, "prices"):
            value.price_limited([c])
        with self.assertRaisesRegex(ValueError, "comparable"):
            value.evaluate({"incomplete": [c.score]}, dict(companies=[], providers=[]))

    def test_coverage_cap_does_not_raise_or_hide_the_frontier(self):
        index = {"_meta": {"criteria": ["per_request_energy", "training"]}, "companies": [
            {"role": "host", "grades": {"per_request_energy": {"g": 3, "checked": "2026-12-26"},
                                        "training": {"g": "na"}}},
            {"role": "maker", "grades": {"per_request_energy": {"g": 1, "checked": "2026-12-26"},
                                         "training": {"g": 2, "checked": "2026-12-26"}}},
        ]}
        for company in index["companies"]:
            company["scored"] = {k: v["g"] for k, v in company["grades"].items()}
        energy, na, _, training = build.coverage(index)
        self.assertEqual((energy["points_at_cap"], energy["available_at_cap"], energy["full"]), (8, 8, 1))
        self.assertEqual((na["applicable"], na["reference_cap"]), (0, None))
        self.assertEqual((training["published"], training["available_at_cap"]), (1, None))


class ServerElectricity(unittest.TestCase):
    def test_units_and_unusable_observations(self):
        self.assertAlmostEqual(meters.wh_per_thousand(3600, 1000), 1)
        for power, rate in [(1, 0), (-1, 10), (3, float("nan")), (float("inf"), 2)]:
            with self.assertRaises(ValueError):
                meters.wh_per_thousand(power, rate)
        with self.assertRaisesRegex(ValueError, "No metered"):
            meters.aggregate([], "test", "test", "above idle", {})
        data = meters.light.load()
        original = data["_meta"]["dois"]["index"]
        data["_meta"]["dois"]["index"] = "changed"
        with self.assertRaisesRegex(ValueError, "citation"):
            meters.orfeo(data)
        data["_meta"]["dois"]["index"] = original
        data["hours"].append(data["hours"][0])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            meters.orfeo(data)

    def test_each_allocation_preserves_the_original_meter(self):
        rows, summary = meters.catalogue()
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(len(by_id), len(rows))
        full, active = by_id["orfeo-all"], by_id["orfeo-active"]
        self.assertEqual(full["output_tokens"], active["output_tokens"])
        self.assertEqual(full["observations"], active["observations"] + summary["idle_hours"])
        self.assertAlmostEqual(full["assigned_kwh"], active["assigned_kwh"] + active["residual_kwh"])
        self.assertAlmostEqual(full["wh_per_1000_output"], 24.318756, places=5)
        self.assertAlmostEqual(active["wh_per_1000_output"], 8.161220, places=5)
        self.assertLess(summary["default_high_wh"], active["wh_per_1000_output"])
        bands = [r for r in rows if r["id"].startswith("orfeo-rate-") and r["allocation"] == "full window"]
        self.assertEqual(sum(r["output_tokens"] for r in bands), full["output_tokens"])
        self.assertAlmostEqual(sum(r["assigned_kwh"] for r in bands), active["assigned_kwh"])
        for row in bands:
            extra = by_id.get(row["id"] + "-extra")
            if row["output_tokens_s"] < summary["min_extra_rate"]:
                self.assertIsNone(extra)
                continue
            self.assertEqual(extra["output_tokens"], row["output_tokens"])
            self.assertAlmostEqual(extra["residual_kwh"], summary["idle_w"] * extra["observations"] / 1000)
            self.assertAlmostEqual(row["assigned_kwh"], extra["assigned_kwh"] + extra["residual_kwh"])
        for run in meters.mlperf.load():
            if run["workload"] in meters.mlperf.WORK:
                item = by_id[run["id"]]
                self.assertAlmostEqual(item["wh_per_1000_output"] * 3.6, meters.mlperf.measured_j(run))
                self.assertTrue(item["citation"].endswith("/spl.txt"))
                self.assertIsNone(item["idle_w_removed"])


class Release(unittest.TestCase):
    def test_factor_edition_is_immutable(self):
        # Keep historical hashes. Publish corrections under a new edition and
        # document the changed rows and the old/new bridge in the changelog.
        editions = {"2026.1-preview": "b516c6b7a4cfc81d3c3ac1dad74f8e2372283386ec33362e99501a75aeef1eb7"}
        table = (build.PUBLIC / "factors.csv").read_text(encoding="utf-8")
        self.assertEqual(build.digest(table), editions[meters.EDITION])

    def test_export_and_cross_checks(self):
        self.assertEqual(build.main(["--check"]), 0)
        data = json.loads((build.PUBLIC / "evidence.json").read_text(encoding="utf-8"))
        summary, tables = data["routing"], data["tables"]
        self.assertEqual(summary["endpoints"], summary["host"] + summary["maker"] + summary["unlinked"])
        self.assertEqual(summary["endpoints"], sum(p["endpoint_count"] for p in tables["placements"]))
        self.assertEqual(summary["endpoints"], sum(p["endpoints"] for p in tables["providers"]))
        self.assertEqual(summary["groups"], len(tables["placements"]))
        self.assertEqual(summary["abstentions"], json.loads(value.study.audit.DEFAULT_MANIFEST.read_text())["headline"]["n_abstain"])
        self.assertAlmostEqual(summary["reduction_pct"], 11.857715979, places=5)
        self.assertAlmostEqual(summary["noisy_reduction_pct"], 3.627123082, places=5)
        self.assertAlmostEqual(summary["base_mg"] - summary["pue_only_mg"], 4.2169693, places=6)
        self.assertAlmostEqual(summary["pue_after_zone_mg"], 2.007496803, places=6)
        self.assertAlmostEqual(summary["zone_and_pue_mg"] + summary["pue_after_zone_mg"], summary["known_mg"])
        self.assertEqual((summary["noisy_helped"], summary["zone_and_pue_helped"]), (10, 13))
        decisions = tables["decisions"]
        self.assertEqual(sum(row["reduction_mg"] is None for row in decisions), 6)
        self.assertEqual(next(row for row in decisions if row["timing"] == "after dispatch")["reduction_mg"], 0)
        self.assertIsNone(next(row for row in decisions if row["field"] == "location+pue")["host_full"])
        self.assertEqual(max(tables["providers"], key=lambda p: p["noisy_reduction_mg"])["provider"], "DeepInfra")
        self.assertEqual((summary["helped"], summary["pue_switch"], summary["wide_pue_switch"]), (13, 2, 3))
        self.assertEqual((summary["recommend"], summary["withdraw"], summary["unchanged"]), (40, 1, 21))
        for table in tables.values():
            for row in table:
                if "location_grade" in row and row["linked_role"] != "host":
                    self.assertIsNone(row["location_grade"])
        for group in tables["placements"]:
            chances = [v for k, v in group.items() if k.startswith("p_")]
            if group["zone_count"] == 1:
                self.assertTrue(all(p is None for p in chances))
            else:
                self.assertAlmostEqual(sum(chances), 1)
        # Improvements to a forced minimum-mean choice that never lead to a recommendation.
        self.assertTrue(any(r["reduction_mg"] > 0 and not r["p_recommend"] for r in tables["placements"]))
        for m in tables["models"]:
            rows = [r for r in tables["by_model"] if r["model"] == m["model"]]
            self.assertTrue(all(r["reduction_mg"] <= m["reduction_mg"] + 1e-8 for r in rows))
            self.assertTrue(all(0 <= r["noisy_reduction_mg"] <= r["reduction_mg"] + 1e-8 for r in rows))
            self.assertLessEqual(m["zone_and_pue_mg"], m["known_mg"] + 1e-8)
            self.assertLessEqual(m["known_mg"], m["noisy_known_mg"] + 1e-8)
            self.assertTrue(all(r["capped_reduction_mg"] == 0 for r in rows if not r["eligible"]))
        for role in data["roles"]:
            fields = [r for r in tables["fields"] if r["role"] == role]
            self.assertEqual(sum(r["published"] for r in fields), data["roles"][role]["published_fields"])
        manifest = json.loads((build.PUBLIC / "manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["files"].items():
            text = (build.PUBLIC / name).read_text(encoding="utf-8")
            self.assertEqual(build.digest(text), digest)
            if name.endswith(".csv"):
                rows = list(csv.DictReader(text.splitlines()))
                self.assertEqual(len(rows), len(tables[Path(name).stem]))
                self.assertFalse(any(None in r or None in r.values() for r in rows))

    def test_write_check_and_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench" / "table.csv"
            with patch.object(build, "outputs", return_value={path: "demo\n"}), patch.object(build, "ROOT", Path(tmp)):
                with patch("sys.stderr"):
                    self.assertEqual(build.main(["--check"]), 1)
                self.assertFalse(path.exists())
                self.assertEqual(build.main(["--write"]), 0)
                self.assertEqual(path.read_text(), "demo\n")
                self.assertEqual(build.main(["--check"]), 0)
        with self.assertRaises(ValueError):
            build.as_csv([dict(a=1), dict(b=2)])
