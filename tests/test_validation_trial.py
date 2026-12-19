import gzip
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from studies.validation import replay, trial


class ValidationTrial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metadata = json.loads(
            Path(trial.__file__).with_name("example.json").read_text()
        )

    def test_group_holdout(self):
        groups = trial.calibration(trial.references(json.loads(trial.SNAP.read_text())))
        audit = trial.audit(groups, 0.8)
        self.assertEqual((audit["groups"], audit["covered"]), (9, 8))
        for fold in audit["folds"]:
            self.assertEqual(
                fold["held_out_factor"],
                max(v for k, v in groups.items() if k != fold["configuration"]),
            )
        self.assertEqual(trial.audit(groups, 0.9)["scored"], 0)
        self.assertIsNone(trial.factor([1] * 8, 0.9))
        self.assertEqual(trial.factor([1] * 9, 0.9), 1)

    def test_joint_holdout(self):
        refs = trial.references(json.loads(trial.SNAP.read_text()))
        for case, _, _ in trial.wall_rows():
            eligible = trial.transfer_refs(case, refs, True, True)
            self.assertTrue(eligible)
            for r in eligible:
                self.assertEqual(case.mode, r.case.mode)
                self.assertNotEqual(
                    trial.DEVICES[case.gpu].generation,
                    trial.DEVICES[r.case.gpu].generation,
                )
                self.assertNotEqual(
                    case.workload.startswith("llama"),
                    r.case.workload.startswith("llama"),
                )
        result = trial.transfer(refs, True, True)
        self.assertEqual(result["scored"], 18)
        self.assertEqual(result["metrics"]["forecast"]["within_2x"], 15)
        self.assertAlmostEqual(
            result["metrics"]["forecast"]["typical_factor"], 1.41946, places=5
        )
        self.assertEqual(len(trial.transfer([], True, True)["unsupported"]), 18)

    def test_direct_score(self):
        folder = self.root / "meter"
        shutil.copytree(
            Path(trial.__file__).resolve().parents[1] / "server_meter/synthetic", folder
        )
        run = folder / "run.json"
        config = {**json.loads(run.read_text()), **self.metadata}
        run.write_text(json.dumps(config))
        result = trial.score(folder)
        self.assertTrue(result["readings"]["synthetic"])
        self.assertFalse(result["matches_assumed_mean_lengths_and_cache"])
        self.assertIsNone(result["covered"])
        self.assertEqual(result["calibration_pairs"], 9)
        self.assertEqual(
            result["predicted_over_measured"]["forecast"],
            result["predicted_J_per_token"]["forecast"] / 36,
        )
        for field, value in (
            ("gpus", 2),
            ("bits", 8),
            ("synthetic", "false"),
            ("case", None),
        ):
            run.write_text(json.dumps({**config, field: value}))
            with self.assertRaises(ValueError):
                trial.score(folder)
        config["case"].update(gpu="h100", cap_w=450)
        config.update(bits=8)
        run.write_text(json.dumps(config))
        known = trial.score(folder)
        self.assertTrue(known["known_configuration"])
        self.assertEqual(known["calibration_pairs"], 8)

    def test_public_replay(self):
        totals = replay.replay(replay.grouped())["total"]
        self.assertEqual((totals["observed"], totals["missing"]), (9054995, 255260))
        self.assertEqual(
            (totals["prompt"], totals["cached"], totals["output"]),
            (631395603592, 540950119440, 4914571617),
        )
        self.assertGreater(totals["cold_batched_Wh"], totals["batched_Wh"])
        self.assertGreater(totals["interactive_Wh"], totals["batched_Wh"])

    def test_individual_calls(self):
        path = self.root / "sample.jsonl.gz"
        counts = dict(prompt=100, cached=80, completion=10)

        def write():
            with gzip.open(path, "wt") as f:
                print(
                    json.dumps(dict(turns=[dict(llm_calls=[dict(tokens=counts), {}])])),
                    file=f,
                )

        write()
        totals = replay.replay(replay.calls(path))["total"]
        self.assertEqual(totals["batched_Wh"], replay.energy(20, 80, 10, "single_node"))
        self.assertEqual(totals["missing"], 1)
        counts["cached"] = 101
        write()
        with self.assertRaises(ValueError):
            list(replay.calls(path))
