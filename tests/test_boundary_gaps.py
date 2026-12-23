"""Tests for the structured Boundary & Exclusion Gap Table (data/boundary_gaps.json)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import mcp_server
import report

ROOT = Path(__file__).resolve().parent.parent
GAPS_PATH = ROOT / "data" / "boundary_gaps.json"
INDEX_HTML = ROOT / "docs" / "calculator.html"
METHODOLOGY = ROOT / "METHODOLOGY.md"

REQUIRED_IDS = {
    "cooling_water",
    "marginal_grid",
    "td_losses",
    "network_transmission",
    "end_user_devices",
    "end_of_life",
    "model_training",
    "embeddings",
    "fine_tuning",
    "batch_api",
    "multimodal_tokens",
    "tool_use_overhead",
    "retries_truncation",
}
VALID_BIAS_CODES = {"undercount", "overcount", "either", "separate_impact"}
VALID_CATEGORIES = {"boundary", "workload"}


class BoundaryGapsTests(unittest.TestCase):
    def test_dataset_schema_and_coverage(self) -> None:
        raw = GAPS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        payload = json.loads(raw)
        gaps = payload["gaps"]
        ids = {g["id"] for g in gaps}
        self.assertEqual(len(ids), len(gaps), "Duplicate gap IDs")
        self.assertTrue(REQUIRED_IDS.issubset(ids), f"Missing IDs: {REQUIRED_IDS - ids}")
        for g in gaps:
            self.assertIn(g["category"], VALID_CATEGORIES)
            self.assertIn(g["bias_code"], VALID_BIAS_CODES)
            for field in ("item", "status", "magnitude", "bias_label", "rationale", "action"):
                self.assertTrue(isinstance(g[field], str) and g[field].strip(), f"Empty {field} in {g['id']}")
            self.assertTrue(isinstance(g["sources"], list) and len(g["sources"]) >= 1)

    def test_docs_and_methodology_include_all_gaps(self) -> None:
        gaps = json.loads(GAPS_PATH.read_text(encoding="utf-8"))["gaps"]
        html = INDEX_HTML.read_text(encoding="utf-8")
        meth = METHODOLOGY.read_text(encoding="utf-8")
        self.assertIn("<!-- >>> BEGIN GENERATED BOUNDARY_GAPS >>> -->", html)
        self.assertIn("### Boundary and exclusion gap table", meth)
        for g in gaps:
            self.assertIn(g["item"], meth, f"Missing {g['item']} in METHODOLOGY.md")
            # HTML escapes '&' as '&amp;'
            escaped_item = g["item"].replace("&", "&amp;")
            self.assertIn(escaped_item, html, f"Missing {g['item']} in docs/calculator.html")

    def test_report_includes_boundary_gaps(self) -> None:
        gaps = json.loads(GAPS_PATH.read_text(encoding="utf-8"))["gaps"]
        self.assertEqual(len(report.BOUNDARY_GAPS), len(gaps))
        self.assertEqual([g["id"] for g in report.BOUNDARY_GAPS], [g["id"] for g in gaps])

    def test_mcp_limits_resource_surfaces_gap_table(self) -> None:
        res = mcp_server.read_resource("gramly://methodology/limits")
        text = res["contents"][0]["text"]
        self.assertIn("Boundary & exclusion gap table", text)
        self.assertIn("Cooling water (WUE)", text)
        self.assertIn("Batch-API discounts", text)
        self.assertIn("Overcounts (+)", text)
        self.assertIn("Undercounts (-)", text)


if __name__ == "__main__":
    unittest.main()
