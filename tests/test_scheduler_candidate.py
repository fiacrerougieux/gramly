"""Synthetic checks for the optional H100 scheduler experiment."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import validate_scheduler as scheduler


def calibration():
    rows = []
    for m in (1, 2, 4, 8, 16):
        for d in (1, 4):
            prefill_ms = 1 + 9 * m
            steps = [[0, prefill_ms, 512 * m]] + [
                [prefill_ms + i, 1, m] for i in range(d - 1)
            ]
            busy_j = 0.01 * 512 * m + (d - 1) * (2 + 0.25 * m)
            rows.append(
                dict(
                    m=m,
                    p=[512] * m,
                    d=[d] * m,
                    rep=0,
                    steps=steps,
                    idle_w=100,
                    duration_s=0.1 + (prefill_ms + d - 1) / 1000,
                    energy_j=busy_j + 10,
                )
            )
    return rows


def mixed():
    # First request decodes while the second prefills. Both decode at the last step.
    return dict(
        members=[0, 1],
        steps=[[0, 1, 1, 4], [1, 1, 3, 6], [2, 1, 3, 2]],
        prefill={"0": {"0": 4}, "1": {"1": 5}},
    )


class SchedulerTests(unittest.TestCase):
    def test_recovers_coefficients_and_ignores_larger_batches(self):
        rows = calibration()
        rows[-1]["energy_j"] *= 10
        model = scheduler.fit(rows)
        self.assertAlmostEqual(model.prompt_j, 0.01)
        self.assertAlmostEqual(model.step_j, 2)
        self.assertAlmostEqual(model.decode_token_j, 0.25)
        self.assertAlmostEqual(model.predict(10, 0, 0), 0.1)
        self.assertAlmostEqual(model.predict(10, 3, 2), 4.85)
        for args in [(0, 1, 1), (1, 9, 1), (1, 1, 2), (1, math.nan, 1)]:
            with self.assertRaises(ValueError):
                model.predict(*args)

    def test_stalls_and_gaps_exclude_idle_only_outside_active_time(self):
        rows = calibration()
        rows[1]["steps"][-1][1] += 20
        rows[1]["steps"][0][1] += 200
        rows[1]["duration_s"] += 0.22
        rows[1]["energy_j"] += 22
        actual = list(scheduler.calibration_energy(rows))
        for x, y in zip(
            actual, scheduler.calibration_energy(calibration()), strict=True
        ):
            self.assertAlmostEqual(x, y)
        rows[0]["duration_s"] = 0
        with self.assertRaises(ValueError):
            scheduler.fit(rows)

    def test_mixed_steps_and_first_token(self):
        self.assertEqual(scheduler.counts(mixed(), [[4, 3], [5, 2]]), (9, 3, 2))
        for index, value in [(2, 4), (2, 1), (3, 7)]:
            run = mixed()
            run["steps"][1][index] = value
            with self.assertRaises(ValueError):
                scheduler.counts(run, [[4, 3], [5, 2]])
        with self.assertRaises(ValueError):
            scheduler.counts(mixed(), [[4, 2], [5, 3]])

    def test_absolute_log_error_does_not_cancel(self):
        groups = [dict(predicted_j={"estimate": j}, measured_j=2) for j in (1, 4)]
        score = scheduler.score(groups, "estimate")
        self.assertEqual(score["under"], 1)
        self.assertAlmostEqual(score["factor"], 2)
        self.assertAlmostEqual(score["geometric_ratio"], 1)

    def test_offline_evaluation_checks_hashes_and_separates_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal = root / "calibration" / f"{scheduler.DEVICE}.jsonl"
            cal.parent.mkdir()
            cal.write_text("\n".join(map(json.dumps, calibration())))
            base = root / "groups" / scheduler.DEVICE
            (base / "continuous").mkdir(parents=True)
            hashes = {}
            snapshot = {
                "_meta": {"commit": scheduler.COMMIT, "upstream_sha256": hashes},
                "groups": [],
            }
            for trace, run, outputs in [
                ("first", mixed(), (3, 2)),
                (
                    "second",
                    dict(
                        members=[0, 1],
                        steps=[[0, 1, 3, 9], [1, 1, 3, 2]],
                        prefill={"0": {"0": 4, "1": 5}},
                    ),
                    (2, 2),
                ),
            ]:
                path = f"continuous/{trace}_g00.json"
                (base / path).write_text(
                    json.dumps({"full_run": run, "subset_busy_energy_j": {"3": 1000}})
                )
                hashes[path] = hashlib.sha256((base / path).read_bytes()).hexdigest()
                snapshot["groups"].append(
                    dict(
                        regime="continuous",
                        trace=trace,
                        group=0,
                        requests=[[4, outputs[0]], [5, outputs[1]]],
                        subset_busy_energy_j=[1000],
                    )
                )
            with (
                patch.object(scheduler, "load", return_value=snapshot),
                patch.object(
                    scheduler,
                    "CALIBRATION_SHA",
                    hashlib.sha256(cal.read_bytes()).hexdigest(),
                ),
                patch.multiple(
                    scheduler, N=2, TRACES=("first", "second"), GROUPS_PER_TRACE=1
                ),
            ):
                result = scheduler.evaluate(root)
                predictions = result["groups"][0]["predicted_j"]
                self.assertAlmostEqual(predictions["scheduler"], 4.84)
                self.assertAlmostEqual(predictions["other_traces"], 3.84)
                (base / path).write_text("{}")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    scheduler.evaluate(root)
