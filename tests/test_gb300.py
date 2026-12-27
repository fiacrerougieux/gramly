"""The GB300 study: idle removal, the import filter, and that hiding readings or trying a correction does not leak."""
import csv
from pathlib import Path
import tempfile
import unittest

import token_carbon as tc
from scripts import validate_gb300 as vg


class GB300(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(vg.main(["--check"]), 0)

    def test_idle_start_up_is_removed(self):
        # 10 s idle at 200 W, then 10 s at 800 W: the average is 500 W and the load used 8,000 J over 4 requests.
        self.assertAlmostEqual(vg.joules({"gpu_w": 500, "window_s": 20, "load_s": 10, "requests": 4}, 200), 2000)

    def test_split_predicts_shapes_it_did_not_use(self):
        checks = [v for r in vg.score(vg.load()) for v in r["unseen"].values()]
        self.assertGreater(len(checks), 10)
        self.assertTrue(all(0.8 < v < 1.25 for v in checks), checks)

    def test_trials_do_not_leak(self):
        table, value = tc.INFERENCEX_POWER, tc.PREFILL_WH_PER_B_ACTIVE_BF16
        now, more = vg.score(vg.load(), True), vg.score(vg.load(), True, vg.CORRECTION)
        self.assertIs(tc.INFERENCEX_POWER, table)
        self.assertEqual(tc.PREFILL_WH_PER_B_ACTIVE_BF16, value)
        for a, b in zip(now, more, strict=True):
            self.assertGreater(b["prompt"], a["prompt"])

    def test_import_drops_cached_and_failed_tests_and_repeats(self):
        base = {"tag": "m", "runid": "r", "test": "T3", "profile": "chat", "in": "1024", "out": "512", "prefix": "0", "conc": "16", "rate": "inf"}
        runs = [base, base | {"prefix": "8192"}, base | {"conc": "64"}, base | {"tag": "other"}]
        extra = {"fallos": "0", "gpu_w_media": "500", "ok": "64", "duracion_s": "30"}
        summary = [dict(zip(vg.RAW_KEY, (r[k] for k in vg.KEY), strict=True)) | extra for r in runs]
        summary[2]["fallos"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / "derived").mkdir()
            (raw / "results/m/r").mkdir(parents=True)
            with (raw / "results/m/r/runs.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, [*vg.KEY, "start", "end"])
                w.writeheader()
                w.writerows(r | {"start": "100", "end": "140"} for r in runs)
            for name in ("a", "b"):
                with (raw / f"derived/{name}_resumen_runs.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, [*vg.RAW_KEY, *extra])
                    w.writeheader()
                    w.writerows(summary)
            self.assertEqual(vg.import_rows(raw, {"m"}), [["m", "r", "T3", 1024, 512, 16, 64, 30.0, 40.0, 500.0]])


if __name__ == "__main__":
    unittest.main()
