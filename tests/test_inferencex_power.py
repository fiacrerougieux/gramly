"""Offline checks for InferenceX power validity."""
import contextlib
import io
import unittest
from unittest import mock

from scripts import refresh_inferencex as source
from scripts import validate_inferencex_power as power


def run(id, date, watts, valid=None, speed=10.0, **config):
    metrics = {"avg_power_w": watts, "output_tput_per_gpu": speed, **({} if valid is None else {"power_valid": valid})}
    return {"id": str(id), "date": date, "model": "m", "hardware": "b200", "framework": "vllm", "precision": "fp8",
            "isl": 1024, "osl": 1024, "conc": 8, "metrics": metrics, **config}


class PerToken(unittest.TestCase):
    def test_energy_counts_the_gpus_that_read_the_prompt(self):
        row = {"measuredGpuWatts": 600, "metrics": {"outputTputPerGpu": 300}}
        self.assertEqual(source.gpu_joules_per_output_token(row), 2)
        split = {**row, "deployment": "disagg", "decodeGpus": 24, "prefillGpus": 12}
        self.assertEqual(source.gpu_joules_per_output_token(split), 3)
        for bad in ({**split, "decodeGpus": None}, {**row, "measuredGpuWatts": None}, {"measuredGpuWatts": 600}):
            with self.subTest(bad):
                self.assertIsNone(source.gpu_joules_per_output_token(bad))


class Pairs(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(power.main(["--check"]), 0)

    def test_pairs_the_runs_closest_to_the_change(self):
        rows = [run(1, "2026-05-01", 500), run(2, "2026-07-01", 600), run(3, "2026-09-01", 620, 1), run(4, "2026-11-01", 700, 1)]
        [p] = power.pair(rows)
        self.assertEqual((p["unchecked_id"], p["checked_id"]), (2, 3))
        self.assertEqual(power.ratios([p]), [(600 / 620, 1.0)])

    def test_different_settings_are_never_paired(self):
        self.assertEqual(power.pair([run(1, "2026-05-01", 500), run(2, "2026-09-01", 500, 1, conc=16)]), [])

    def test_failed_readings_are_not_treated_as_unchecked(self):
        self.assertEqual(power.verdict(run(1, "2026-09-01", 500, 0)), "failed")
        self.assertEqual(power.pair([run(1, "2026-08-20", 500, 0), run(2, "2026-09-01", 500, 1)]), [])

    def test_stored_pairs_are_distinct_and_in_time_order(self):
        pairs = power.json.loads(power.DATA.read_text(encoding="utf-8"))["pairs"]
        self.assertEqual(len({p["unchecked_id"] for p in pairs}), len(pairs))
        for p in pairs:
            self.assertLess(p["unchecked_date"], p["checked_date"])


class Refresh(unittest.TestCase):
    def test_counts_checked_points_and_keeps_the_rest(self):
        def row(watts, status, reason):
            return {"gpu": "b200", "precision": "fp8", "x": 50.0, "measuredGpuWatts": watts, "status": status,
                    "unavailableReason": reason, "metrics": {"outputTputPerGpu": 100.0}}
        rows = [row(600, "available", None), row(500, "unavailable", "telemetry"), row(550, "unavailable", "topology"),
                row(400, "unavailable", "hardware"), row(None, "unavailable", "telemetry")]
        payload = {"tableRows": rows, "xAxis": {"mode": "interactivity"}}
        with mock.patch.object(source, "TARGETS", {"a/b": "B"}), mock.patch.object(source, "DENSE_WATCH", {}), \
                mock.patch.object(source, "TDP_TARGETS", {}), \
                mock.patch.object(source, "_fetch", lambda m, s, p: ("u", payload if p == "fp8" else None)), \
                contextlib.redirect_stderr(io.StringIO()):
            entry = source.collect()["models"]["a/b"]["rows"][0]
        self.assertEqual((entry["n_points"], entry["n_power_checked"]), (4, 2))


if __name__ == "__main__":
    unittest.main()
