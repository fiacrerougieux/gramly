"""Offline verification tests for the Open LLM Energy Calibration Leaderboard."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import calibration_leaderboard as cl  # noqa: E402


class CalibrationLeaderboardTests(unittest.TestCase):
    def test_check_cli_passes_offline(self):
        self.assertEqual(cl.main(["--check"]), 0)

    def test_suite_counts_and_input_hashes(self):
        board = json.loads(cl.OUT_JSON.read_text(encoding="utf-8"))
        meta = board["_meta"]
        suites = board["suites"]
        self.assertEqual(suites["wall_ac_18"]["n_rows"], 18)
        self.assertEqual(suites["mlenergy_dense_gpu"]["n_rows"], 202)
        self.assertEqual(suites["mlenergy_moe_gpu"]["n_rows"], 250)
        self.assertEqual(meta["total_measured_runs"], 470)

        for rel, digest in meta["input_hashes"].items():
            self.assertEqual(digest, cl._sha256_file(ROOT / rel), rel)

    def test_external_tests_match_their_own_reports(self):
        """The same readings are scored in two places, so the figures must agree."""
        tests = {t["name"]: t for t in json.loads(cl.OUT_JSON.read_text(encoding="utf-8"))["external_tests"]["tests"]}
        self.assertEqual({k: t["n_runs"] for k, t in tests.items()},
                         {"MLPerf chat runs": 21, "Tsinghua benchmark": 24, "SweetSpot, 7B and over": 245, "SweetSpot, under 7B": 392})
        for name, wanted in (("MLPerf chat runs", "**{in_band}/{n_runs}** measurements"),
                             ("Tsinghua benchmark", "{in_band} of {n_runs} readings fall inside its range"),
                             ("SweetSpot, 7B and over", "| {n_runs} | {typical_error_x:.2f}× | {average_ratio:.2f}× | {in_band} of {n_runs} |"),
                             ("SweetSpot, under 7B", "| {n_runs} | {typical_error_x:.2f}× | {average_ratio:.2f}× | {in_band} of {n_runs} |")):
            with self.subTest(name):
                report = (ROOT / "reports" / tests[name]["report"]).read_text(encoding="utf-8")
                self.assertIn(wanted.format(**tests[name]), report)

    def test_wall_suite_scientific_invariants(self):
        board = json.loads(cl.OUT_JSON.read_text(encoding="utf-8"))
        wall = board["suites"]["wall_ac_18"]
        by_id = {r["method_id"]: r for r in wall["leaderboard"]}

        self.assertLess(by_id["gramly_candidate_roofline"]["typical_error_x"], 1.5)
        self.assertEqual(by_id["gramly_candidate_roofline"]["within_2x"], 18)
        self.assertLess(by_id["diagnostic_measured_tps"]["typical_error_x"], 1.1)
        self.assertAlmostEqual(by_id["gramly_default"]["typical_error_x"], 3.904, places=3)
        self.assertIsNotNone(by_id["gramly_default"]["in_band"])
        # Diagnostic row stays sorted after blind forecasts
        self.assertEqual(wall["leaderboard"][-1]["category"], "diagnostic")

    def test_mlenergy_dense_and_moe_invariants(self):
        board = json.loads(cl.OUT_JSON.read_text(encoding="utf-8"))
        dense = board["suites"]["mlenergy_dense_gpu"]
        d_by_id = {r["method_id"]: r for r in dense["leaderboard"]}
        self.assertLess(d_by_id["gramly_dense_with_batch"]["typical_error_x"], 1.5)
        self.assertGreaterEqual(d_by_id["gramly_dense_with_batch"]["within_2x_pct"], 85.0)
        h100_by_id = {r["method_id"]: r for r in dense["slices"]["h100_in_sample"]["leaderboard"]}
        self.assertLess(h100_by_id["gramly_dense_with_batch"]["typical_error_x"], 1.25)

        moe = board["suites"]["mlenergy_moe_gpu"]
        m_by_id = {r["method_id"]: r for r in moe["leaderboard"]}
        self.assertLess(m_by_id["gramly_moe_with_batch"]["typical_error_x"], 1.6)
        self.assertLess(
            m_by_id["gramly_moe_with_batch"]["typical_error_x"],
            m_by_id["gramly_moe_default_b64"]["typical_error_x"],
        )

    def test_peer_formula_monotonicity(self):
        eco_70 = cl.ecologits_server_j_per_tok(70.0, 70.0, 8)
        eco_8 = cl.ecologits_server_j_per_tok(8.0, 8.0, 8)
        self.assertGreater(eco_70, eco_8)
        gai_zero = cl.green_ai_server_j_per_tok(70.0, 70.0, 8, prompt_tokens=0, output_tokens=200)
        gai_pos = cl.green_ai_server_j_per_tok(70.0, 70.0, 8, prompt_tokens=1000, output_tokens=200)
        self.assertAlmostEqual(gai_zero, eco_70, places=9)
        self.assertGreater(gai_pos, eco_70)
        # green-ai adds the prompt to GPU energy only, so the host share must not grow.
        self.assertAlmostEqual(gai_pos - gai_zero, 0.008 * 5 * cl.ecologits_gpu_j_per_tok(70.0, 70.0, 8), places=9)

    def test_peer_formulas_match_the_real_packages(self):
        native = json.loads((cl.ROOT / "data" / "estimator_comparison.json").read_text(encoding="utf-8"))["wall"]["rows"]
        rows = {r["id"]: r for r in cl.evaluate_wall_suite()["rows"]}
        self.assertEqual({r["spec"]["id"] for r in native}, set(rows))
        for r in native:
            ours = rows[r["spec"]["id"]]["predictions"]
            for package, method in (("EcoLogits", "ecologits_joss2025"), ("green-ai", "green_ai_prompt_ext")):
                self.assertAlmostEqual(ours[method] / r["predictions"][package], 1.0, delta=0.002)

    def test_every_tool_is_scored_without_a_stated_precision(self):
        board = {r["method_id"]: r for r in cl.evaluate_wall_suite()["leaderboard"]}
        self.assertEqual(cl.tc.QUANT_BITS, cl.PEER_DEFAULT_BITS)
        for given, not_given in (("gramly_default", "gramly_default_precision"),
                                 ("ecologits_joss2025", "ecologits_default_precision"),
                                 ("green_ai_prompt_ext", "green_ai_default_precision")):
            self.assertGreater(board[not_given]["typical_error_x"], board[given]["typical_error_x"])
            self.assertEqual(board[not_given]["within_2x"], 0)

    def test_no_em_dashes_and_self_contained_html(self):
        md = cl.OUT_REPORT.read_text(encoding="utf-8")
        html = cl.OUT_HTML.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2014", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn('rel="stylesheet"', html)
        self.assertIn("Standing Observed vs Predicted", md)
        self.assertIn("We need more meters", html)

    def test_standing_table_and_roadmap_present(self):
        board = json.loads(cl.OUT_JSON.read_text(encoding="utf-8"))
        standing = board["standing_observed_vs_predicted"]
        self.assertEqual(standing["default_serving_regime"], "single_node")
        self.assertEqual(standing["n_mlperf"], 18)
        self.assertEqual(standing["maxq_6_in_band"], 0)
        self.assertEqual(len(standing["roadmap"]["milestones"]), 3)


if __name__ == "__main__":
    unittest.main()
