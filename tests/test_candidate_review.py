import json
from pathlib import Path
import shutil
import tempfile
import unittest

from studies.validation import review
from studies.validation.comparison import paired_refs
from studies.validation.trial import Case, DEVICES, family


class CandidateReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds = review.evaluate([])["folds"]

    def test_separate_screens(self):
        for fold in self.folds.values():
            self.assertTrue(all(fold["lower_error_than_default"].values()))
            self.assertFalse(fold["routing"]["passes_screen"])
            self.assertEqual(fold["benchmark"]["modes"]["scored"], 9)
            self.assertEqual(fold["benchmark"]["absolute"]["scored"], 18)
        gpu = self.folds["gpu"]
        self.assertAlmostEqual(
            gpu["routing"]["common_forecast"]["mean_excess"], 0.02200228
        )
        self.assertFalse(gpu["routing_125"]["passes_screen"])
        self.assertEqual(gpu["routing_125"]["forecast"]["correct"], 6)
        outside = gpu["outside_b200_llama2_125"]
        self.assertIsNone(outside["passes_screen"])
        self.assertEqual(outside["forecast"]["eligible"], 8)
        self.assertEqual(outside["forecast"]["selected"], 0)
        self.assertIsNone(outside["forecast"]["mean_excess"])

    def test_generation_exclusions(self):
        for key in ("generation", "generation_and_family"):
            systems = self.folds[key]["benchmark"]["systems"]
            self.assertEqual(systems["scored"], 8)
            self.assertEqual(len(systems["unsupported"]), 6)
            for pair in systems["unsupported"]:
                a, b = (DEVICES[pair[k]["gpu"]] for k in ("a", "b"))
                self.assertNotEqual(a.generation, b.generation)
        refs = review.references(json.loads(review.SNAP.read_text()))
        a, b = (Case(gpu, "llama2-70b", "Server") for gpu in ("h100", "h200"))
        pool = paired_refs(a, b, refs, True, True)
        self.assertTrue(pool)
        for ref in pool:
            self.assertEqual(ref.case.mode, a.mode)
            self.assertNotEqual(family(ref.case), family(a))
            self.assertEqual(DEVICES[ref.case.gpu].generation, "Blackwell")

    def test_coverage_cannot_be_replaced_by_other_choices(self):
        rows = [
            dict(measured=2, values=dict(default=d, forecast=f))
            for d, f in [(2, 2), (2, 1.1), (1, 2)]
        ]
        self.assertTrue(review.routing(rows, 1)["passes_screen"])
        self.assertFalse(review.routing(rows, 1.25)["passes_screen"])
        self.assertIsNone(review.routing([], 1)["passes_screen"])

    def test_meter_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = Path(review.__file__).parents[1] / "server_meter/synthetic"
            folders = []
            for gpu in ("h100", "h200"):
                folder = root / gpu
                shutil.copytree(source, folder)
                folders.append(folder)
                meta = folder / "run.json"
                config = json.loads(meta.read_text())
                config.update(
                    gpus=8,
                    bits=8,
                    case=dict(gpu=gpu, workload="llama2-70b", mode="Server"),
                )
                meta.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "Synthetic"):
                    review.meter_runs([folder])
                config.update(synthetic=False, run_id=gpu)
                meta.write_text(json.dumps(config))
                for path in folder.glob("*.csv"):
                    path.write_text(path.read_text().replace("synthetic-01", gpu))
                with self.assertRaisesRegex(ValueError, "workload"):
                    review.meter_runs([folder])
                attempts = folder / "attempts.csv"
                attempts.write_text(
                    attempts.read_text()
                    .replace("8000,6000,1000", "500,0,290")
                    .replace("5000,0,2000", "500,0,290")
                )
            with self.assertRaisesRegex(ValueError, "Duplicate run ID"):
                review.meter_runs(folders * 2)
            result = review.evaluate(folders)
            self.assertEqual(result["evidence"], "meter_exports_unverified")
            gpu = result["folds"]["gpu"]
            self.assertEqual(gpu["benchmark"]["absolute"]["scored"], 2)
            self.assertEqual(gpu["benchmark"]["systems"]["scored"], 1)
            self.assertIsNone(gpu["lower_error_than_default"]["modes"])
            self.assertEqual(gpu["routing"]["forecast"]["measured_ties"], 1)
            self.assertEqual(gpu["routing"]["forecast"]["correct"], 0)
