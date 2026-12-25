"""The SweetSpot comparison: frozen predictions, reduced readings and the scores."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import validate_sweetspot as sw


class SweetSpot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = json.loads(sw.FROZEN.read_text(encoding="utf-8"))
        cls.readings = json.loads(sw.READINGS.read_text(encoding="utf-8"))

    def test_report_is_current(self):
        self.assertEqual(sw.main(["--check"]), 0)

    def test_every_setting_has_one_prediction_and_one_reading(self):
        want = {(m, i, o) for m in sw.MODELS for i in sw.LENGTHS for o in sw.LENGTHS}
        rows = self.frozen["sweetspot"]["rows"]
        self.assertEqual((len(rows), {(r["model"], r["input"], r["output"]) for r in rows}), (len(want), want))
        read = [(m, *r[:2]) for m, rs in self.readings["models"].items() for r in rs]
        self.assertEqual((len(read), set(read)), (len(want), want))
        for rs in self.readings["models"].values():
            self.assertTrue(all(j > 0 and 50 < w <= 750 for _, _, j, w in rs))   # a 700 W card, plus sensor error

    def test_predictions_cannot_be_replaced(self):
        before = sw.FROZEN.read_bytes()
        with mock.patch("sys.stderr"):
            self.assertEqual(sw.main(["--freeze"]), 1)
        self.assertEqual(sw.FROZEN.read_bytes(), before)

    def test_rules_and_files_match_the_frozen_ones(self):
        self.assertEqual(self.frozen["sweetspot"]["rules"], sw.RULES)
        self.assertEqual(self.frozen["sweetspot"]["file_sha256"], self.readings["_meta"]["file_sha256"])
        self.assertEqual(self.frozen["elf"]["status"], "sealed")

    def test_other_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.zip"
            path.write_bytes(b"not it")
            with self.assertRaises(SystemExit):
                sw.read_dataset(path)

    def test_energy_rises_with_size(self):
        mids = [sw.predict("x/y", size, 256, 256)[1] for size in (0.5, 1.2, 3, 6.9, 7, 8, 70)]
        self.assertEqual(mids, sorted(mids))

    def test_scores(self):
        self.assertAlmostEqual(sw.typical([2, 0.5]), 2)
        self.assertAlmostEqual(sw.average([2, 0.5]), 1)
        rows = [{"model": m, "input": i, "output": o, "mid": n + 1.0, "read": 20.0 - n}
                for n, m in enumerate(sw.MODELS) for i in sw.LENGTHS for o in sw.LENGTHS]
        self.assertAlmostEqual(sw.rank_agreement(rows), -1)


if __name__ == "__main__":
    unittest.main()
