import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import token_carbon as tc
from scripts.trace_windows import bounds
from studies.transfer import audit, boards, inventory, paired


class Transfer(unittest.TestCase):
    def test_lineage(self):
        wall, ml, gpu, *_ = inventory.inventory()
        self.assertEqual(
            (
                wall["unique_logs"],
                wall["wall_subset"],
                wall["frozen"],
                len(wall["submitters"]),
            ),
            (35, 6, 18, 5),
        )
        self.assertEqual(
            (ml["settings"], ml["checkpoints"], gpu["scored"]), (450, 22, 24)
        )
        self.assertIsNone(wall["independent_labs"])

    def test_paths(self):
        original = tc.INFERENCEX_POWER
        a, _, labels = audit.replay("baseline")
        b, _, _ = audit.replay("exact")
        self.assertIs(tc.INFERENCEX_POWER, original)
        self.assertEqual(a, audit.replay("anchors")[0])
        self.assertEqual(b, audit.replay("direct")[0])
        self.assertEqual(
            {g for x, y, g in zip(a, b, labels) if x != y},
            {"openai/gpt-oss-120b"},  # Qwen3.5 now has its own H100 reading
        )
        self.assertEqual(audit.metrics(b)[3], 1.4005)

    def test_width_and_holdout(self):
        rows = [(1, 2, 3, 2), (1, 2, 3, 4)]
        self.assertGreater(
            audit.metrics([(1, 2, 20, 2)])[-1], audit.metrics(rows[:1])[-1]
        )
        self.assertEqual(audit.folds(rows, ["a", "b"])[0], (1.0, 2, 4.0, 2))
        self.assertEqual(audit.folds(rows, ["a", "b"])[1], (2.0, 2, 2.0, 4))

    def test_sliding(self):
        raw = [(0, 3), (1.1, 10), (2, 1), (3, 1)]
        ref = bounds([dict(time_relative_s=t, power_w=w) for t, w in raw], 1.4)
        for x, y in zip(boards.windows(raw, 1.4), ref):
            self.assertAlmostEqual(x, y)
        for bad in ([(0, 3), (2, 3)], [(0, 3), (1, float("nan"))], [(0, 4), (0, 3)]):
            with self.assertRaises(ValueError):
                boards.windows(bad, 1)

    def test_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            times = ["2026-01-01T00:00:0" + str(i) + "Z" for i in range(3)]
            run = dict(run_id="a", start_utc=times[0], end_utc=times[-1])
            (folder / "run.json").write_text(json.dumps(run))
            summary = dict(
                successful_prompt_tokens=10,
                successful_output_tokens=5,
                largest_meter_gap_s=1,
                ac_Wh=1,
            )
            data = dict(
                summary,
                run_id="a",
                machine="m",
                boundary="gross_gpu_and_server_inlet",
                gpu_ids=["g"],
                samples=[
                    dict(utc=t, watts={"g": 300}, joules={"g": 300 * i})
                    for i, t in enumerate(times)
                ],
            )

            def check(n=1, **changes):
                (folder / "paired.json").write_text(json.dumps(dict(data, **changes)))
                with patch.object(paired, "reconcile", return_value=summary):
                    return paired.validate([folder] * n)

            self.assertEqual(check()[0]["gpu_J"], 600)
            for overrides in (
                dict(n=2),
                dict(samples=data["samples"][::2]),
                dict(ac_Wh=2),
                dict(successful_output_tokens=6),
                dict(boundary="facility"),
                dict(gpu_ids=["g", "x"]),
            ):
                with self.assertRaises(ValueError):
                    check(**overrides)
            data["samples"][-1]["joules"]["g"] = 800
            with self.assertRaisesRegex(ValueError, "integral"):
                check()
