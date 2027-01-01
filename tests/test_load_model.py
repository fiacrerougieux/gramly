import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import validate_light_load as light, validate_load_model as model


class LoadModelTests(unittest.TestCase):
    def test_idle_and_full_servers_are_the_limits(self):
        self.assertEqual(model.load_model(2500, 7500, 0), 2500)
        # A server whose default already equals full power is not charged for idle twice.
        self.assertAlmostEqual(model.load_model(2500, 7500, 7500), 7500)
        self.assertEqual(model.load_model(2500, 7500, 30000), 7500)
        self.assertAlmostEqual(model.load_model(2500, 7500, 3000), 4500)

    def test_impossible_inputs_are_rejected(self):
        for args in ((0, 7500, 1), (7500, 7500, 1), (2500, 7500, -1)):
            with self.subTest(args), self.assertRaises(ValueError):
                model.load_model(*args)

    def test_loses_to_constant_power_at_two_of_four_loads(self):
        found = model.orfeo()
        groups = [[r for r in found["rows"] if lo <= r["rate"] < hi] for _, lo, hi in model.BANDS] + [found["steady"]]
        self.assertEqual(sum(map(len, groups)), 189 + 8)
        for (label, *_), rows in zip([*model.BANDS, ("20 steady users",)], groups, strict=True):
            ours, constant = (light.errors([r[k] for r in rows])[0] for k in ("load", "constant"))
            if label in ("30 to 100", "100 to 300"):
                self.assertGreater(ours, constant, label)
            else:
                self.assertLess(ours, constant, label)
        self.assertIn("**It does not pass.**", model.report())
        self.assertAlmostEqual(model.day_interval(found["rows"])[1], 1, delta=0.005)   # no clear lead

    def test_later_hours_do_not_set_the_idle_or_constant_watts(self):
        data = light.load()
        cut = sorted({h["hour_utc"][:10] for h in light.usable(data)})[light.TRAIN_DAYS]
        changed = {**data, "hours": [{**h, "server_w": h["server_w"] * 2} if h["hour_utc"] >= cut else h for h in data["hours"]]}
        before = model.orfeo()
        with mock.patch.object(light, "load", return_value=changed):
            after = model.orfeo()
        self.assertEqual((before["idle"], before["constant"]), (after["idle"], after["constant"]))

    def test_left_out_system_cannot_set_its_own_correction(self):
        rows = model.transfer()
        self.assertEqual(len(rows), 21)
        worse = [r for r in rows if "SR780a" in r["system"]]
        self.assertFalse(any(r["covered"] for r in worse))
        self.assertGreater(light.errors([r["corrected"] for r in worse])[0], light.errors([r["default"] for r in worse])[0])

    def test_report_is_current_and_stale_copies_fail(self):
        self.assertEqual(model.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            path.write_text("old", encoding="utf-8")
            with mock.patch.object(model, "REPORT", path), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(model.main(["--check"]), 1)
                self.assertEqual(model.main(["--write"]), 0)
                self.assertEqual(model.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
