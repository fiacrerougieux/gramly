import json
from statistics import median
import unittest

from studies.validation import comparison as study


class ComparativeAccuracy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = study.benchmark(
            study.references(json.loads(study.SNAP.read_text()))
        )

    def test_absolute(self):
        result = self.result["absolute"]
        self.assertEqual(result["scored"], 18)
        self.assertAlmostEqual(
            result["metrics"]["forecast"]["skill"], 0.02895, places=5
        )
        self.assertEqual(result["metrics"]["compute_only"]["skill"], 0)

    def test_modes(self):
        modes = self.result["modes"]
        self.assertEqual(modes["scored"], 9)
        self.assertEqual(modes["metrics"]["forecast"]["correct"], 8)
        self.assertEqual(modes["metrics"]["default"]["abstained"], 9)
        for row in modes["rows"]:
            self.assertEqual(row["a"]["mode"], "Offline")
            self.assertEqual(row["b"], dict(row["a"], mode="Server"))
            self.assertEqual(
                row["values"]["other_pairs"],
                median(
                    other["measured"] for other in modes["rows"] if other is not row
                ),
            )

    def test_systems(self):
        systems = self.result["systems"]
        self.assertEqual(systems["scored"], 14)
        for row in systems["rows"]:
            self.assertEqual(row["a"]["mode"], row["b"]["mode"])
            self.assertEqual(row["a"]["workload"], row["b"]["workload"])
            self.assertNotEqual(row["a"]["gpu"], row["b"]["gpu"])
        metric = systems["metrics"]["forecast"]
        self.assertEqual(metric["correct"], 11)
        for name, errors in (("default", 1), ("forecast", 3), ("compute_only", 5)):
            common = systems["metrics"][name]["common_choices"]
            self.assertEqual((common["selected"], common["worse"]), (12, errors))
        self.assertAlmostEqual(metric["skill"], 0.60182, places=5)

    def test_abstention_and_reversal(self):
        rows = [
            dict(measured=a, values={"p": p})
            for a, p in [(2, 0.5), (0.5, 2), (1, 1), (0.5, 0.9)]
        ]
        choices = study.decisions(rows, "p", 2)
        self.assertEqual(choices["selected"], 2)
        self.assertEqual(choices["mean_excess"], 1)
        self.assertIsNone(study.decisions(rows, "p", 3)["mean_excess"])
        self.assertIsNone(study.summarize(rows[2:3], "p")["p"]["skill"])

    def test_missing_references(self):
        for section, count in zip(("absolute", "modes", "systems"), (18, 9, 14)):
            result = study.benchmark([])[section]
            self.assertEqual(len(result["unsupported"]), count)
            self.assertEqual(result["metrics"], {})
