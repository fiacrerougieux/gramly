"""Small invented export for checking paired server measurements."""

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import tempfile
import unittest

from studies.server_meter.pilot import analyse, plan, score_group, watts_at


def write_runs(design, root):
    """Every run lasts 60 s, draws 480 W and takes 1.5 active sequences at cap two."""
    cfg = design["config"]
    for idx, cell in enumerate(design["runs"]):
        run, cap = cell["run_id"], cell["cap"]
        offsets = design["offsets_us"][cell["trace"]]
        n = len(offsets)
        folder = root / run
        folder.mkdir()
        start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=idx * 100)

        def stamp(s):
            return (start + timedelta(seconds=s)).isoformat()

        active = [2, 1] * n if cap == 2 else [1] * n * 2
        meta = dict(
            cell,
            synthetic=True,
            setup_sha256=cfg["setup_sha256"],
            workload_sha256=cfg["workload_sha256"],
            expected_attempts=n,
            expected_decode_steps=len(active),
            ac_feeds=["a", "b"],
            dedicated_and_drained=True,
            clock_alignment_checked=True,
            start_utc=stamp(0),
            end_utc=stamp(60),
        )
        (folder / "run.json").write_text(json.dumps(meta))
        (folder / "meter.csv").write_text(
            "run_id,utc,feed_id,cumulative_ac_Wh,quality\n"
            + "".join(
                f"{run},{stamp(s)},{feed},{wh},ok\n"
                for feed in "ab"
                for s, wh in [(0, 0), (60, 4)]
            )
        )
        (folder / "attempts.csv").write_text(
            "run_id,task_id,attempt_id,arrival_utc,end_utc,status,prompt_tokens,"
            "cached_tokens,generated_tokens,first_token_utc,last_token_utc\n"
            + "".join(
                f"{run},{i},1,{stamp(us / 1e6)},{stamp(55)},success,512,0,2,{stamp(50)},{stamp(51)}\n"
                for i, us in enumerate(offsets)
            )
        )
        (folder / "steps.csv").write_text(
            "run_id,step,utc,active\n"
            + "".join(f"{run},{i},{stamp(2 + i)},{a}\n" for i, a in enumerate(active, 1))
        )


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "studies/server_meter/example.json"
            ).read_text()
        )
        self.example = plan(dict(cfg))
        self.assertEqual(len(self.example["runs"]), 45)
        # Two, three and six tasks for the slow, fast and backlog traces.
        cfg.update(blocks=2, arrival_s=1, caps=[1, 2], rates_rps=[1, 2], backlog_rps=4, output_tokens=2)
        self.bare = dict(cfg)
        tasks = {t: len(o) for t, o in plan(cfg)["offsets_us"].items()}
        self.assertEqual(tasks, {"backlog": 6, "1": 2, "2": 3})
        keys = {f"{c}/{t}": 8 / n for c in (1, 2) for t, n in tasks.items()}
        cfg.update(
            estimator_revision="synthetic",
            commissioning_sha256="c" * 64,
            idle_W=240,
            constant_W=480,
            forecasts={
                k: {"default": 2 * wh, **{str(i): wh * (3 - i) for i in range(1, int(k[0]) + 1)}}
                for k, wh in keys.items()
            },
            # Actual throughput is two tokens per task over 60 s. Forecast half of it.
            forecast_output_tokens_per_s={f"{c}/{t}": n / 60 for c in (1, 2) for t, n in tasks.items()},
            load_model_W={"1": [[0, 480]], "2": [[0, 480]]},
        )
        self.design = plan(cfg)
        write_runs(self.design, self.root)

    def test_paired(self):
        report = analyse(self.design, self.root)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["complete_blocks"], [1, 2])
        self.assertEqual(len(report["paired_Wh_per_success"]), 7)
        by_cap = [p for p in report["paired_Wh_per_success"] if p["setting"][1] == p["reference"][1]]
        for pair in by_cap:
            self.assertEqual(pair["geometric_ratio"], 1)
        for row in report["runs"]:
            self.assertEqual(row["mean_active"], 1.5 if row["cap"] == 2 else 1)
            self.assertEqual(row["median_time_per_output_token_ms"], 1000)
            self.assertAlmostEqual(row["ac_Wh_per_success"], 8 / row["tasks"])

    def test_scores_split_by_information(self):
        report = analyse(self.design, self.root)
        measured, forecast = report["scores"]["measured"], report["scores"]["forecast"]
        self.assertEqual(set(measured), {"observed", "idle", "constant", "load"})
        self.assertEqual(set(forecast), {"default", "cap", "idle_forecast", "constant_forecast", "load_forecast"})
        self.assertAlmostEqual(measured["constant"]["typical_error"], 1)
        self.assertAlmostEqual(measured["idle"]["bias"], 0.5)
        # The same watts with half the throughput give twice the energy per task.
        self.assertAlmostEqual(forecast["constant_forecast"]["bias"], 2)
        self.assertAlmostEqual(forecast["idle_forecast"]["typical_error"], 1)
        self.assertAlmostEqual(report["throughput_forecast"]["bias"], 0.5)
        self.assertAlmostEqual(forecast["default"]["bias"], 2)
        for gain in measured["idle"]["gain_over_constant_by_block"].values():
            self.assertAlmostEqual(gain, -math.log(2))
        for gain in forecast["idle_forecast"]["gain_over_constant_by_block"].values():
            self.assertAlmostEqual(gain, math.log(2))
        self.assertAlmostEqual(
            report["absolute_log_error_reduction"]["average"],
            math.log(2) - (math.log(2) + math.log(1.5)) / 2,
        )

    def test_invented_runs_never_pass(self):
        report = analyse(self.design, self.root)
        self.assertEqual(report["accepted_runs"], 0)
        for group in report["scores"].values():
            self.assertFalse(any(s["passes"] for s in group.values()))

    def test_pass_marks(self):
        def block(load):
            errors = {"measured": {"constant": math.log(1.1), "load": math.log(load)}}
            return {("cap", "trace"): {"log_errors": errors}}

        good = {i: block(1.02) for i in range(5)}
        self.assertTrue(score_group("measured", good, True)["load"]["passes"])
        self.assertFalse(score_group("measured", good, False)["load"]["passes"])
        # Accurate enough overall, but one block does no better than constant power.
        self.assertFalse(score_group("measured", {**good, 4: block(1.1)}, True)["load"]["passes"])
        # Beats constant power, but outside the bias range.
        self.assertFalse(score_group("measured", {i: block(1.06) for i in range(5)}, True)["load"]["passes"])

    def test_commissioning_sets_the_constant_and_never_counts(self):
        cfg = dict(self.bare, stage="commissioning", blocks=1)
        design = plan(cfg)
        root = self.root / "commissioning"
        root.mkdir()
        write_runs(design, root)
        report = analyse(design, root)
        self.assertEqual((len(report["runs"]), report["accepted_runs"]), (6, 0))
        self.assertAlmostEqual(report["constant_W"], 480)
        self.assertNotIn("scores", report)
        for change in (dict(blocks=2), dict(forecasts={}), dict(stage="rehearsal")):
            with self.assertRaises(ValueError):
                plan({**cfg, **change})

    def test_real_runs_need_long_windows_and_frozen_forecasts(self):
        real = {**self.design["config"], "synthetic": False}
        with self.assertRaisesRegex(ValueError, "15 minutes"):
            plan(real)
        with self.assertRaisesRegex(ValueError, "Freeze forecasts"):
            plan({**self.example["config"], "synthetic": False})
        plan({**real, "arrival_s": 900, "backlog_rps": 4})
        for offsets in self.example["offsets_us"].values():
            self.assertGreaterEqual(offsets[-1], 900e6)
        self.assertEqual(self.example["offsets_us"]["backlog"][:64], [0] * 64)

    def test_incomplete_forecasts(self):
        cfg = self.design["config"]
        for change, reason in [
            (dict(constant_W=0), "constant watts"),
            (dict(commissioning_sha256="x"), "commissioning"),
            (dict(forecast_output_tokens_per_s={**cfg["forecast_output_tokens_per_s"], "1/1": None}), "throughput forecast"),
            (dict(forecasts={**cfg["forecasts"], "2/1": {"default": 1, "1": 1}}), "curve"),
            (dict(load_model_W={"1": [[1, 500], [1, 600]], "2": [[0, 480]]}), "increasing"),
            (dict(backlog_rps=2), "outpace"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                plan({**cfg, **change})

    def test_load_model_interpolates_and_stays_flat_outside(self):
        points = [[10, 100], [20, 200], [40, 300]]
        self.assertEqual([watts_at(points, r) for r in (0, 10, 15, 30, 99)], [100, 100, 150, 250, 300])

    def test_backlog_must_not_run_dry(self):
        cell = next(c for c in self.design["runs"] if c["trace"] == "backlog" and c["cap"] == 2)
        folder = self.root / cell["run_id"]
        start = datetime.fromisoformat(json.loads((folder / "run.json").read_text())["start_utc"])

        def stamp(s):
            return (start + timedelta(seconds=s)).isoformat()

        # All but one early task finish before the last arrival at 1 s, leaving a slot free.
        lines = (folder / "attempts.csv").read_text().splitlines()
        for i in range(1, 6):
            row = lines[i].split(",")
            row[4], row[9], row[10] = stamp(0.8), stamp(0.76), stamp(0.77)
            if i > 1:
                lines[i] = ",".join(row)
        (folder / "attempts.csv").write_text("\n".join(lines) + "\n")
        steps = (folder / "steps.csv").read_text().replace(f",{stamp(3)},2", f",{stamp(0.9)},1", 1)
        (folder / "steps.csv").write_text(steps)
        with self.assertRaisesRegex(ValueError, "ran dry"):
            analyse(self.design, self.root)

    def test_failed_block(self):
        path = self.root / "run-0001" / "attempts.csv"
        path.write_text(path.read_text().replace("success", "timeout"))
        report = analyse(self.design, self.root)
        self.assertEqual(report["failed_blocks"], [1])
        self.assertEqual(report["runs"][0]["ac_Wh"], 8)
        self.assertIsNone(report["runs"][0]["ac_Wh_per_success"])
        self.assertEqual(list(report["absolute_log_error_reduction"]["by_block"]), [2])

    def test_reject_invalid_exports(self):
        for filename, old, new, reason in [
            ("steps.csv", ",1,2026", ",9,2026", "sequence"),
            ("run.json", '"synthetic": true', '"synthetic": false', "Setup"),
            ("attempts.csv", "00:00:00+", "00:00:01+", "Arrival"),
            ("attempts.csv", "512,0", "512,1", "token counts"),
            (
                "run.json",
                '"expected_decode_steps": ',
                '"expected_decode_steps": 9',
                "Missing decode",
            ),
        ]:
            with self.subTest(reason=reason):
                path = self.root / "run-0001" / filename
                original = path.read_text()
                path.write_text(original.replace(old, new, 1))
                with self.assertRaisesRegex(ValueError, reason):
                    analyse(self.design, self.root)
                path.write_text(original)

    def test_plan_integrity(self):
        self.design["runs"].reverse()
        with self.assertRaisesRegex(ValueError, "Plan"):
            analyse(self.design, self.root)
        cfg = self.design["config"]
        cfg["rates_rps"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "rates"):
            plan(cfg)
