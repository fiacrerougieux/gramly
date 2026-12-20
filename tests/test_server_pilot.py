"""Small invented export for checking paired server measurements."""

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import tempfile
import unittest

from studies.server_meter.pilot import analyse, plan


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
        self.assertEqual(len(plan(cfg)["runs"]), 45)
        cfg.update(
            blocks=2,
            tasks=3,
            caps=[1, 2],
            output_tokens=2,
            forecasts={},
            estimator_revision="synthetic",
        )
        for cell in plan({k: v for k, v in cfg.items() if k != "forecasts"})["runs"]:
            cap = cell["cap"]
            cfg["forecasts"][f"{cap}/{cell['trace']}"] = {
                "default": 4,
                **{str(i): 3 - i for i in range(1, cap + 1)},
            }
        self.design = plan(cfg)
        for idx, cell in enumerate(self.design["runs"]):
            run = cell["run_id"]
            folder = self.root / run
            folder.mkdir()
            start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
                seconds=idx * 10
            )

            def stamp(s):
                return (start + timedelta(seconds=s)).isoformat()

            meta = dict(
                cell,
                synthetic=True,
                setup_sha256=cfg["setup_sha256"],
                workload_sha256=cfg["workload_sha256"],
                expected_attempts=3,
                expected_decode_steps=4 if cell["cap"] == 2 else 6,
                ac_feeds=["a", "b"],
                dedicated_and_drained=True,
                clock_alignment_checked=True,
                start_utc=stamp(0),
                end_utc=stamp(9),
            )
            (folder / "run.json").write_text(json.dumps(meta))
            (folder / "meter.csv").write_text(
                "run_id,utc,feed_id,cumulative_ac_Wh,quality\n"
                + "".join(
                    f"{run},{stamp(s)},{feed},{wh},ok\n"
                    for feed in "ab"
                    for s, wh in [(0, 0), (9, 3)]
                )
            )
            (folder / "attempts.csv").write_text(
                "run_id,task_id,attempt_id,arrival_utc,end_utc,status,prompt_tokens,"
                "cached_tokens,generated_tokens,first_token_utc,last_token_utc\n"
                + "".join(
                    f"{run},{i},1,{stamp(us / 1e6)},{stamp(8)},success,512,0,2,{stamp(3 + i // cell['cap'] * 2)},{stamp(4 + i // cell['cap'] * 2)}\n"
                    for i, us in enumerate(self.design["offsets_us"][cell["trace"]])
                )
            )
            active = [2, 2, 1, 1] if cell["cap"] == 2 else [1] * 6
            (folder / "steps.csv").write_text(
                "run_id,step,utc,active\n"
                + "".join(
                    f"{run},{i},{stamp(2 + i)},{a}\n" for i, a in enumerate(active, 1)
                )
            )

    def test_paired(self):
        report = analyse(self.design, self.root)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["complete_blocks"], [1, 2])
        self.assertEqual(len(report["paired_Wh_per_success"]), 7)
        for pair in report["paired_Wh_per_success"]:
            self.assertEqual(pair["geometric_ratio"], 1)
        self.assertEqual(report["scores"]["default"]["bias"], 2)
        self.assertAlmostEqual(
            report["absolute_log_error_reduction"]["average"],
            math.log(2) - math.log(2 / 1.5) / 2,
        )
        for row in report["runs"]:
            self.assertEqual(row["mean_active"], 1.5 if row["cap"] == 2 else 1)
            self.assertEqual(row["median_time_per_output_token_ms"], 1000)
            self.assertEqual(row["ac_Wh_per_success"], 2)

    def test_failed_block(self):
        path = self.root / "run-0001" / "attempts.csv"
        path.write_text(path.read_text().replace("success", "timeout"))
        report = analyse(self.design, self.root)
        self.assertEqual(report["failed_blocks"], [1])
        self.assertEqual(report["runs"][0]["ac_Wh"], 6)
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
