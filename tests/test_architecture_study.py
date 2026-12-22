import unittest
from unittest.mock import patch

from scripts import architecture_study as study


class ArchitectureStudy(unittest.TestCase):
    def test_frozen_splits_and_candidate_comparison(self):
        frozen = study.load(study.BASE)
        current = study.snapshot()
        self.assertEqual(
            [174, 61, 299],
            [len(current["membership"][k]) for k in ("dense", "moe", "mask")],
        )
        current["grouped"]["dense"]["median_factor"] += 0.2
        self.assertAlmostEqual(
            study.compare(current, frozen)["dense"]["median_factor"], 0.2
        )
        for key in ("rules", "inputs", "membership", "version"):
            with self.assertRaisesRegex(ValueError, key):
                study.compare(dict(current, **{key: None}), frozen)
        with self.assertRaises(FileExistsError):
            study.freeze()

    def test_deployment_only(self):
        deployment = dict(
            max_num_seqs=64, gpu_model="H100", precision="bf16", num_gpus=1
        )
        hidden = dict(
            deployment,
            total_params_b=99,
            active_params_b=5,
            routing=(8, 2, 1, 1),
            y=999,
            group="unseen",
            avg_batch_size=0,
            model_id="model-99B",
        )
        self.assertEqual(study.features(deployment, "E"), study.features(hidden, "E"))
        self.assertEqual(
            study.features(deployment, "no count"),
            study.features(dict(hidden, num_gpus=8), "no count"),
        )
        for mode, key in (("active", "active_params_b"), ("total", "total_params_b")):
            self.assertEqual(
                study.features(dict(deployment, **{key: hidden[key]}), mode),
                study.features(hidden, mode),
            )

    def test_nested_holdouts_and_report(self):
        real = study.predictor
        calls = set()

        def checked(train, mode):
            groups = {r["group"] for r in train}
            calls.add(len(groups))
            fn = real(train, mode)

            def predict(row):
                self.assertTrue(
                    {"group", "y", "model_id", "openrouter_id"}.isdisjoint(row)
                )
                return fn(row)

            return predict

        with patch.object(study, "predictor", checked):
            results = study.study()
        self.assertEqual(calls, {2, 3})
        self.assertEqual(results["mask"]["median"]["ties"], 41)
        self.assertEqual(results["mask"]["median"]["accuracy"], 0.5)
        self.assertEqual(
            study.markdown(results), study.REPORT.read_text(encoding="utf-8")
        )

    def test_wall_identity(self):
        rows = study.wall_replay()
        self.assertEqual(len(rows), 6)
        for r in rows:
            self.assertAlmostEqual(r["ratio"], r["batch"] * r["cap"] * r["residual"])
            self.assertGreater(r["floor"], 1)
            self.assertFalse(r["covered"])
