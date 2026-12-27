"""The traffic study: repeats add up, load follows arrivals and time, and the main finding holds."""
import csv
from pathlib import Path
import tempfile
import unittest

from scripts import validate_traffic as vt


class Traffic(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(vt.main(["--check"]), 0)

    def test_requests_at_once_is_arrivals_times_time_taken(self):
        data = vt.load()
        # 600 requests in 300 s, 5 s each: 2 a second for 5 seconds is 10 at once.
        data["rows"] = [["meta-llama/Llama-3.1-8B-Instruct", "NVIDIA H100 NVL", 2.0, 3, 600, 8400, 153600, 30000.0, 300.0, 5.0]]
        row = vt.score(data)[0]
        self.assertAlmostEqual(row["at_once"], 10)
        self.assertAlmostEqual(row["read"], 30000 / 153600)
        self.assertAlmostEqual(row["watts"], 100)

    def test_knowing_the_load_helps_once_the_gpu_is_working(self):
        rows = [r for r in vt.score(vt.load()) if r["at_once"] >= 1]
        self.assertGreater(len(rows), 40)
        self.assertLess(vt.typical([r["told"] for r in rows]), 0.6 * vt.typical([r["default"] for r in rows]))

    def test_import_adds_repeats_and_drops_failures_and_other_gpus(self):
        base = {"model": "m", "gpu_type": "NVIDIA H200", "lambda_qps": "2", "experiment_success": "True", "gpu_energy": "100", "generation_tokens_total": "50",
                "prompt_tokens_total": "10", "processed_queries": "5", "measurement_duration": "4", "e2e_latency_mean_s": "1"}
        runs = [base, base | {"processed_queries": "15", "e2e_latency_mean_s": "3"}, base | {"experiment_success": "False"},
                base | {"gpu_type": "Tesla T4"}, base | {"lambda_qps": ""}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "load.csv"
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, list(base))
                w.writeheader()
                w.writerows(runs)
            rows = vt.import_rows(path)
        self.assertEqual(rows[0], ["m", "NVIDIA H200", 2.0, 2, 20, 20, 100, 200.0, 8.0, 2.5])
        self.assertEqual([r[2] for r in rows], [2.0, None])


if __name__ == "__main__":
    unittest.main()
