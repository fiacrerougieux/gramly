import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import token_carbon as tc
from studies.depth import measurements, replay


class EvidenceDepthTests(unittest.TestCase):
    def test_transfer_and_decisions(self):
        original = tc.INFERENCEX_POWER
        with contextlib.redirect_stdout(io.StringIO()):
            before, after = replay.hardware_gate()
            wall = replay.wall_gate()
            counts, decisions, signals = replay.routes()
        self.assertIs(original, tc.INFERENCEX_POWER)
        self.assertEqual(wall["wall", "baseline"], wall["wall", "matched"])
        self.assertEqual(len(before), 24)
        self.assertEqual([replay.metrics(side)[4] for side in (before, after)], [15, 17])
        self.assertEqual({a["model"] for a, b in zip(before, after) if a["mid"] != b["mid"]},
                         {"gpt-oss-120b", "Qwen3.5-397B"})
        self.assertEqual(counts["placement can erase lead"], 17)
        self.assertEqual(sum(v[1] for v in decisions.values()), 17)
        self.assertEqual(signals["intensity", "below"], 51)
        self.assertEqual(signals["it_wh pue intensity", "below"], 14)
        self.assertFalse(any(n for (_, key), n in signals.items() if key == "picks"))

    def test_signal_screen(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            folder = Path(tmp)
            rows = [dict(max_num_seqs=n, num_gpus=1, gpu_model=g, avg_batch_size=n,
                         energy_per_token_joules=j, avg_output_len=100)
                    for n in (8, 16, 32, 64) for g, j in (("H100", 2), ("B200", 1))]
            for name in measurements.FILES:
                (folder / name).write_text("utilization.gpu,power.draw\n49,5\n50,200\n")
            data = dict(task="sourcegraph-fim", weight_precision="bfloat16", configurations=rows)
            (folder / "fim").write_text(json.dumps(data))
            measurements.audit(folder)
            self.assertIn("64 B200/H100 0.5", output.getvalue())
            self.assertIn("pooled W 200", output.getvalue())
            rows[0]["avg_batch_size"] = 1
            (folder / "fim").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "underfilled"):
                measurements.audit(folder)
