"""Offline tests for paired meter export ingestion, standing table updates, and regime caveats."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import token_carbon as tc  # noqa: E402
from scripts import calibration_leaderboard as cl  # noqa: E402
from scripts import ingest_meter_export as ime  # noqa: E402


def _sample_record(**overrides):
    base = {
        "id": "op-h100-llama70b-interactive-01",
        "operator": "Example University Lab",
        "model": "meta-llama/llama-3.3-70b-instruct",
        "hardware": "h100",
        "precision": "fp8",
        "serving_regime": "interactive",
        "meter_type": "external_ac",
        "n_gpus": 8,
        "metered_scope": "it",
        "metered_attribution": "allocated",
        "metered_energy_wh": 5.0,
        "pue": 1.2,
        "prompt_tokens": 20000,
        "cached_tokens": 5000,
        "output_tokens": 10000,
        "n_requests": 20,
        "window_s": 60.0,
        "provenance_url": "https://example.org/meter-run-01",
        "license": "CC-BY-4.0",
        "date": "2026-12-22",
        "synthetic": False,
    }
    base.update(overrides)
    return base


class MeteredExportsTests(unittest.TestCase):
    def test_tracked_registry_validates_offline(self):
        self.assertEqual(ime.main(["--validate"]), 0)

    def test_meter_scope_and_attribution_rules(self):
        # IT + allocated is wall-eligible
        norm_it = ime.validate_record(_sample_record())
        self.assertTrue(norm_it["wall_eligible"])
        self.assertAlmostEqual(norm_it["observed_it_j_per_out_tok"], 5.0 * 3600.0 / 10000.0, places=4)

        # Facility + request strips PUE to IT boundary
        norm_fac = ime.validate_record(
            _sample_record(metered_scope="facility", metered_attribution="request", metered_energy_wh=6.0, pue=1.2)
        )
        self.assertTrue(norm_fac["wall_eligible"])
        self.assertAlmostEqual(norm_fac["observed_it_j_per_out_tok"], 5.0 * 3600.0 / 10000.0, places=4)

        # Shared window requires metered_share in (0, 1]
        with self.assertRaises(ValueError):
            ime.validate_record(_sample_record(metered_attribution="shared_window"))
        norm_sw = ime.validate_record(
            _sample_record(metered_attribution="shared_window", metered_energy_wh=20.0, metered_share=0.25)
        )
        self.assertTrue(norm_sw["wall_eligible"])
        self.assertAlmostEqual(norm_sw["attributed_wh"], 5.0, places=5)

        # GPU-only reading is never wall-eligible (retained as GPU evidence only)
        norm_gpu = ime.validate_record(_sample_record(metered_scope="gpu", meter_type="gpu_sensor"))
        self.assertFalse(norm_gpu["wall_eligible"])
        self.assertEqual(norm_gpu["meter_check"]["reason"], "gpu_only")
        self.assertIsNone(norm_gpu["observed_it_j_per_out_tok"])
        self.assertIsNotNone(norm_gpu["observed_gpu_j_per_out_tok"])

        # Synthetic records are rejected
        with self.assertRaises(ValueError):
            ime.validate_record(_sample_record(synthetic=True))

    def test_meter_type_and_gpu_count_are_required(self):
        for bad in ({"meter_type": None}, {"meter_type": "guess"}, {"meter_type": "gpu_sensor"}, {"n_gpus": None}, {"n_gpus": 0},
                    {"n_gpus": 1.5}, {"n_requests": None}, {"n_requests": 0}, {"n_requests": 1.5}, {"precision": "mystery"}, {"metered_scope": "gpu"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                ime.validate_record(_sample_record(**bad))
        sensor = ime.validate_record(_sample_record(meter_type="server_sensor"))
        self.assertFalse(sensor["wall_eligible"])
        self.assertIsNotNone(sensor["observed_it_j_per_out_tok"])

    def test_a_facility_reading_needs_its_cooling_share(self):
        for scope in ("facility", " Facility"):
            with self.subTest(scope=scope), self.assertRaisesRegex(ValueError, "needs pue"):
                ime.validate_record(_sample_record(metered_scope=scope, metered_attribution="request", pue=None))

    def test_a_prediction_for_another_request_shape_is_refused(self):
        pred = self._predict()
        near = _sample_record(date="2099-01-01", prediction=pred, output_tokens=11000)
        self.assertTrue(ime.validate_record(near))
        for change in ({"output_tokens": 30000}, {"prompt_tokens": 60000}, {"cached_tokens": 15000}):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "per request"):
                ime.validate_record({**near, **change})

    def test_precision_reaches_the_estimate(self):
        fp8, bf16 = (ime.score_record(ime.validate_record(_sample_record(precision=p)))["pred_default_single_node"]["mid_j"] for p in ("fp8", "bf16"))
        self.assertGreater(bf16, fp8)

    def _predict(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(ime.main(["--predict", "--model", "meta-llama/llama-3.3-70b-instruct", "--hardware", "h100",
                                       "--prompt-tokens", "20000", "--cached-tokens", "5000", "--output-tokens", "10000", "--n-requests", "20", *extra]), 0)
        return json.loads(out.getvalue())

    def test_frozen_prediction_matches_the_scorer_and_is_kept_with_the_reading(self):
        pred = self._predict()
        rec = _sample_record(date="2099-01-01", prediction=pred)
        scored = ime.score_record(ime.validate_record(rec))
        self.assertEqual(pred["default"], scored["pred_default_single_node"])
        self.assertEqual(pred["declared_regime"], scored["pred_declared_regime"])
        self.assertEqual(scored["ratio_frozen_vs_observed"], scored["ratio_default_vs_observed"])
        self.assertLess(pred["by_load"]["busy"]["hi_j"], pred["by_load"]["light"]["lo_j"])
        # A later change to the estimator must not move the frozen score.
        pred["default"]["mid_j"] *= 2
        again = ime.score_record(ime.validate_record(_sample_record(date="2099-01-01", prediction=pred)))
        self.assertAlmostEqual(again["ratio_frozen_vs_observed"], 2 * scored["ratio_frozen_vs_observed"], places=2)
        self.assertIsNone(ime.score_record(ime.validate_record(_sample_record()))["ratio_frozen_vs_observed"])

    def test_predictions_made_afterwards_or_for_another_run_are_rejected(self):
        pred = self._predict()
        for rec in (_sample_record(date="2020-01-01", prediction=pred), _sample_record(date="", prediction=pred),
                    _sample_record(date="2099-01-01", hardware="h200", prediction=pred),
                    _sample_record(date="2099-01-01", prediction={"default": {"mid_j": 1}})):
            with self.subTest(rec["date"]), self.assertRaises(ValueError):
                ime.validate_record(rec)
        for bad in (["--output-tokens", "0"], ["--n-requests", "0"], ["--hardware", "abacus"], ["--precision", "mystery"], ["--cached-tokens", "30000"],
                    ["--serving-regime", "mystery"], ["--model", "nobody/nothing"]):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self._predict(*bad)

    def test_a_longer_window_does_not_look_like_a_longer_context(self):
        def mid(n):
            rec = _sample_record(n_requests=20 * n, prompt_tokens=20000 * n, cached_tokens=5000 * n, output_tokens=10000 * n,
                                 metered_energy_wh=5.0 * n)
            return ime.score_record(ime.validate_record(rec))["pred_default_single_node"]["mid_j"]
        self.assertEqual(mid(1), mid(1000))

    def test_record_from_reconcile_conversion(self):
        summary = {
            "synthetic": False,
            "window_s": 60.0,
            "ac_Wh": 30.0,
            "successful_tasks": 2,
            "successful_prompt_tokens": 4000,
            "successful_cached_tokens": 1000,
            "successful_output_tokens": 3000,
        }
        rec = ime.record_from_reconcile(
            summary,
            record_id="op-pilot-01",
            operator="Pilot Lab",
            model="meta-llama/llama-3.3-70b-instruct",
            hardware="h100",
            precision="fp8",
            serving_regime="interactive",
            provenance_url="https://example.org/pilot-01",
            license_id="CC-BY-4.0",
            meter_type="external_ac",
            n_gpus=8,
        )
        norm = ime.validate_record(rec)
        self.assertTrue(norm["wall_eligible"])
        self.assertAlmostEqual(norm["observed_it_j_per_out_tok"], 36.0, places=4)

        with self.assertRaises(ValueError):
            ime.record_from_reconcile(
                {**summary, "synthetic": True},
                record_id="bad",
                operator="Pilot Lab",
                model="meta-llama/llama-3.3-70b-instruct",
                hardware="h100",
                precision="fp8",
                serving_regime="interactive",
                provenance_url="https://example.org/bad",
                license_id="CC-BY-4.0",
                meter_type="external_ac",
                n_gpus=8,
            )

    def test_standing_table_updates_when_operator_export_arrives(self):
        wall = cl.evaluate_wall_suite()
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "metered_exports.json"
            reg.write_text(
                json.dumps(
                    {
                        "_meta": {"schema_version": "1.0"},
                        "records": [
                            _sample_record(),
                            _sample_record(id="op-gpu-only-01", metered_scope="gpu", meter_type="gpu_sensor"),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            standing = cl.evaluate_standing_observed_vs_predicted(wall, registry_path=reg)
            self.assertEqual(standing["n_mlperf"], 18)
            self.assertEqual(standing["n_operator_wall"], 1)
            self.assertEqual(standing["n_operator_gpu_only"], 1)
            self.assertEqual(standing["n_total"], 19)
            self.assertIn("interactive", standing["operator_regimes_covered"])
            ids = [r["id"] for r in standing["rows"]]
            self.assertIn("op-h100-llama70b-interactive-01", ids)
            self.assertNotIn("op-gpu-only-01", ids)

    def test_cli_summary_states_assumed_serving_regime(self):
        fp = tc.footprint(
            {
                "model": "meta-llama/llama-3.3-70b-instruct",
                "provider_name": "DeepInfra",
                "native_tokens_prompt": 1000,
                "native_tokens_completion": 200,
                "generation_time": 4000,
            },
            offline=True,
        )
        summary = fp.summary()
        self.assertIn("regime: single-node B=16", summary)
        self.assertIn("1/21 in separate AC wall tests", summary)


class ShortTestPredictions(unittest.TestCase):
    def test_document_quotes_the_frozen_predictions(self):
        folder = Path(__file__).resolve().parents[1] / "studies/server_meter"
        runs = json.loads((folder / "three_state_predictions.json").read_text(encoding="utf-8"))["runs"]
        text = (folder / "SHORT_TEST.md").read_text(encoding="utf-8")
        self.assertEqual(len(runs), 4)
        for name, run in runs.items():
            load = run["by_load"]["busy" if name.endswith("full") else "moderate"]
            d = run["default"]
            self.assertIn("mailto:gramly.research@gmail.com", text)  # the form is public, so anonymity needs another way in
            self.assertIn(f"| {d['mid_j']:.1f} ({d['lo_j']:.1f} to {d['hi_j']:.1f}) | {load['lo_j']:.1f} to {load['hi_j']:.1f} |", text)


if __name__ == "__main__":
    unittest.main()
