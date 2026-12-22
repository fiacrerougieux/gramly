import csv
import json
import unittest

from scripts import task_study as study


class TaskStudy(unittest.TestCase):
    def test_failed_attempts_and_retry_identity(self):
        row = study.policy({"a": (True, 2), "b": (False, 9), "c": (False, 1)})
        self.assertEqual(row["g_per_solved"], 12)
        self.assertEqual(row["failed_g"], 10)
        self.assertAlmostEqual(study.retry(row, 1 / 3), 12)
        self.assertEqual(study.retry(row, 0), 22)
        self.assertAlmostEqual(study.retry(row, 1), 16 / 3)
        with self.assertRaises(ValueError):
            study.retry(row, -1)

    def test_cascade_uses_matching_failures_only(self):
        first = {"a": (True, 1), "b": (False, 3), "c": (False, 4)}
        second = {"c": (False, 5), "b": (True, 6), "a": (True, 100)}
        r = study.policy(first, second)
        self.assertEqual((r["attempts"], r["solved"], r["failed_g"]), (5, 2, 12))
        self.assertEqual(r["g_per_rescue"], 11)
        self.assertEqual(r["g_per_solved"], 9.5)
        with self.assertRaises(ValueError):
            study.policy(first, {"x": (False, 3)})
        fail = study.policy({"a": (False, 1)})
        self.assertIsNone(fail["g_per_solved"])
        self.assertIsNone(study.best({"fail": fail}, 0))
        self.assertIsNone(study.best({"pair": r}, 0.7))

    def test_compaction_charges_cold_once_then_stops_at_reset(self):
        def cost(t):
            p, c, o, _ = t
            return p - c / 2 + o

        turns = [[20, 20, 1, 0]] * 6 + [[10, 0, 1, 0], [21, 0, 1, 0]]
        r = study.compact(turns, cost, threshold=20, summary=2)
        self.assertEqual(r["steps"], 6)
        self.assertEqual(r["summary_g"], 12)
        self.assertEqual(r["invalidation_g"], 6)
        self.assertEqual(r["saved_g"], 6)
        self.assertEqual(r["payback"], 5)
        self.assertIsNone(study.compact(turns[:1], cost, 20, 2)["payback"])
        self.assertIsNone(study.compact(turns, cost))

    def test_reasoning_is_part_of_output(self):
        self.assertEqual(study.half_reasoning([[10, 4, 8, 5]]), [[10, 4, 6, 3]])
        with self.assertRaises(ValueError):
            study.replay({}, {"bad": {"turns": [[2, 0, 1, 2]]}})

    def test_generated_policy_inventory(self):
        data = json.loads((study.NOTES / "results.json").read_text())
        baseline = json.loads((study.ROOT / "data/pareto_results.json").read_text())[
            "models"
        ]
        self.assertEqual(len(data["cascades"]), 90)
        self.assertEqual(len(data["singles"]), 10)
        for key, row in data["singles"].items():
            self.assertEqual(row["tasks"], 500)
            # Published Pareto data rounds the intermediate figures as well.
            self.assertAlmostEqual(
                row["g_per_solved"], baseline[key]["pjm"], delta=0.006
            )
            self.assertAlmostEqual(
                row["inferred_g_per_solved"], baseline[key]["pjmInf"], delta=0.006
            )
            self.assertLessEqual(row["paid"], row["compact_tasks"])
            if not row["cache_tasks"]:
                self.assertEqual(row["compact_tasks"], 0)
        with (study.NOTES / "results.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 100)
        self.assertEqual(
            study.REPORT.read_bytes(), (study.NOTES / study.REPORT.name).read_bytes()
        )
