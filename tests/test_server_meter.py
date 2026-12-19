import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from studies.server_meter.reconcile import reconcile


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "studies/server_meter/synthetic",
            self.root,
        )

    def replace(self, name, a, b):
        p = self.root / name
        assert a in p.read_text()
        p.write_text(p.read_text().replace(a, b))

    def test_retry(self):
        r = reconcile(self.root)
        self.assertEqual(
            (
                r["mean_ac_W"],
                r["ac_Wh_per_success"],
                r["ac_J_per_successful_output_token"],
            ),
            (1800, 15, 36),
        )
        self.assertEqual(r["unsuccessful_attempts"], 1)

    def test_all_fail(self):
        self.replace("attempts.csv", "success", "failed")
        r = reconcile(self.root)
        self.assertEqual(r["ac_Wh"], 30)
        self.assertIsNone(r["ac_J_per_successful_output_token"])
        self.assertIsNone(r["ac_Wh_per_success"])

    def test_rejections(self):
        for name, a, b in [
            ("run.json", '"expected_attempts": 3', '"expected_attempts": 4'),
            ("meter.csv", "1010", "980"),
            ("meter.csv", "feed-b", "feed-c"),
            ("meter.csv", "00:00:00Z", "00:00:02Z"),
            ("meter.csv", "00:00:30Z", "00:01:00Z"),
            ("attempts.csv", "00:00:59Z", "00:01:01Z"),
            ("attempts.csv", "6000", "9000"),
            ("attempts.csv", "task-b,1", "task-a,1"),
            ("attempts.csv", "task-b,1", "task-a,3"),
        ]:
            with self.subTest(a=a):
                p = self.root / name
                old = p.read_text()
                self.replace(name, a, b)
                with self.assertRaises(ValueError):
                    reconcile(self.root)
                p.write_text(old)
