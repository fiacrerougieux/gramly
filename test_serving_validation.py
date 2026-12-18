"""Offline validation of the matched-concurrency experiment."""

import copy
import json
import unittest

from scripts import validate_serving as v


def row(gpu, cap, energy, ms=15):
    return dict(
        model_id="example/test",
        gpu_model=gpu,
        task="lm-arena-chat",
        num_gpus=1,
        tp=1,
        precision="bf16",
        known_artefact=False,
        max_num_seqs=cap,
        basis="gpu_measured",
        energy_per_token_joules=energy,
        avg_batch_size=cap,
        avg_output_len=500,
        median_itl_ms=ms,
    )


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.panel = [
            row("H100", 16, 8),
            row("H100", 64, 4, 45),
            row("B200", 16, 4),
            row("B200", 64, 2, 30),
        ]

    def test_ratios_and_matching(self):
        (effect,) = v.contrasts(v.group_runs(self.panel), 16, 64).values()
        self.assertEqual(effect["gpu"], 0.5)
        self.assertEqual(effect["batch"], 0.5)
        self.assertAlmostEqual(effect["latency"], 6**0.5)
        for field, change in (
            ("tp", 2),
            ("num_gpus", 2),
            ("precision", "fp8"),
            ("task", "gpqa"),
            ("model_id", "different"),
            ("known_artefact", True),
        ):
            rows = copy.deepcopy(self.panel)
            rows[0][field] = change
            self.assertFalse(v.contrasts(v.group_runs(rows), 16, 64))

    def test_duplicate_cells_are_excluded_regardless_of_order(self):
        rows = self.panel + [row("B200", 64, 1)]
        for items in (rows, reversed(rows)):
            self.assertFalse(v.contrasts(v.group_runs(items), 16, 64))

    def test_latency_after_common_menu(self):
        groups = v.group_runs(self.panel + [row("B200", 128, 0.5)])
        self.assertEqual(v.frontier(groups, 30), [(0.25, 16, 64)])
        self.assertEqual(v.frontier(groups, 30, common=False), [(0.0625, 16, 128)])
        self.assertFalse(v.frontier(groups, 10))

    def test_invalid_measurements(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                v.group_runs([row("B200", 16, bad)])
        with self.assertRaises(ValueError):
            v.group_runs([dict(self.panel[0], basis="node_ac")])

    def test_equal_checkpoint_weight(self):
        rows = [("H100", "a", "modelA", 0.5)] * 3 + [("H100", "a", "modelB", 8)]
        self.assertAlmostEqual(v.error_factor(rows, 3), 4)

    def test_held_publisher_has_no_influence_on_own_fit(self):
        rows = json.loads(v.SOURCE.read_text(encoding="utf-8"))["rows"]

        def fold():
            return [r for r in v.cross_validate(v.group_runs(rows)) if r[1] == "Qwen"]

        before = fold()
        for r in rows:
            if r["model_id"].startswith("Qwen/"):
                r[v.J] *= 2
        after = fold()
        self.assertGreater(len(before), 0)
        self.assertEqual(len(before), len(after))
        for a, b in zip(before, after):
            for i in (3, 4):
                self.assertAlmostEqual(a[i], 2 * b[i])

    def test_report(self):
        self.assertEqual(v.report(), v.REPORT.read_text(encoding="utf-8"))
