"""Offline tests for Endpoint Carbon Labels, RFP comparisons, and procurement exports."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import label  # noqa: E402
import report  # noqa: E402
import usage_import as ui  # noqa: E402


class EndpointLabelTests(unittest.TestCase):
    def test_meter_energy_includes_pue_once(self):
        args = ("minimax/minimax-m2.5", "Amazon Bedrock")
        base = label.endpoint_label(*args, pue=1.0)
        raised = label.endpoint_label(*args, pue=1.5)
        self.assertEqual(base.grid_g_per_kwh, raised.grid_g_per_kwh)
        self.assertEqual(base.per_coding_session["it_wh_mid"], raised.per_coding_session["it_wh_mid"])
        self.assertAlmostEqual(raised.per_coding_session["meter_kwh_mid"],
                               base.per_coding_session["meter_kwh_mid"] * 1.5, delta=0.000002)
        pb = raised.power_breakdown
        self.assertAlmostEqual(pb["utility_wh"], raised.per_coding_session["meter_kwh_mid"] * 1000, delta=.00051)
        self.assertAlmostEqual(pb["co2e_g"]["utility"], raised.per_coding_session["usage_g_mid"], places=4)

    def test_open_weight_label_structure_and_invariants(self):
        lbl = label.endpoint_label(
            "minimax/minimax-m2.5",
            "Amazon Bedrock",
            zones=["aws:eu-north-1"],
            offline=True,
        )
        self.assertTrue(lbl.is_modelled)
        self.assertFalse(lbl.size_assumed)
        self.assertEqual(lbl.zones, ["SE-SE3"])
        self.assertEqual(lbl.disclosure["tier"], "A")
        self.assertGreater(lbl.cost_usd_per_coding_session or 0.0, 0.0)
        self.assertIsNotNone(lbl.pareto_swebench)
        self.assertGreater(lbl.pareto_swebench["g_per_solved_pjm"], 0.0)

        for key in ("per_coding_session", "per_1m_uncached", "per_1m_cached_90pct"):
            band = getattr(lbl, key)
            self.assertLessEqual(band["usage_g_low"], band["usage_g_mid"])
            self.assertLessEqual(band["usage_g_mid"], band["usage_g_high"])
            self.assertLessEqual(band["total_g_low"], band["total_g_mid"])
            self.assertLessEqual(band["total_g_mid"], band["total_g_high"])
            self.assertGreater(band["meter_kwh_mid"], 0.0)

        for dim, score in lbl.data_quality.items():
            self.assertIn(score, {1, 2, 3, 4, 5}, dim)
        self.assertEqual(len(lbl.provenance_hash), 16)
        self.assertEqual(len(lbl.disclosed_vs_modelled), 6)

        # Deterministic provenance hash on repeat call
        lbl2 = label.endpoint_label(
            "minimax/minimax-m2.5",
            "Amazon Bedrock",
            zones=["aws:eu-north-1"],
            offline=True,
        )
        self.assertEqual(lbl.provenance_hash, lbl2.provenance_hash)

    def test_closed_model_requires_opt_in_or_explicit_size(self):
        with self.assertRaises(ValueError):
            label.endpoint_label("anthropic/claude-sonnet-4.6", "Anthropic", offline=True)

        assumed = label.endpoint_label(
            "anthropic/claude-sonnet-4.6",
            "Anthropic",
            allow_closed_size_assumptions=True,
            offline=True,
        )
        self.assertTrue(assumed.size_assumed)
        self.assertIsNotNone(assumed.closed_size_tier)
        self.assertLess(
            assumed.per_coding_session["total_g_low"],
            assumed.per_coding_session["total_g_high"],
        )
        svg = label.render_label_svg(assumed)
        self.assertIn("SIZE ASSUMED", svg)

        explicit = label.endpoint_label(
            "anthropic/claude-sonnet-4.6",
            "Anthropic",
            total_b=120.0,
            active_b=30.0,
            offline=True,
        )
        self.assertFalse(explicit.size_assumed)
        self.assertIn("user override", explicit.disclosed_vs_modelled[3]["value"])

    def test_svg_markdown_and_text_renderers_are_valid_and_emdash_free(self):
        lbl = label.endpoint_label("openai/gpt-oss-120b", "DeepInfra", offline=True)
        svg = label.render_label_svg(lbl)
        md = label.render_label_markdown(lbl)
        txt = label.render_label_text(lbl, quiet=False)
        qtxt = label.render_label_text(lbl, quiet=True)

        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("MODELLED SCENARIO", svg)
        self.assertIn("ISO 30134-2 BOUNDARY:", svg)
        self.assertIn(lbl.provenance_hash, svg)
        self.assertTrue(lbl.energy_method)
        self.assertIn("it_boundary", lbl.meter_boundary)
        self.assertIsNotNone(lbl.power_breakdown)
        pb = lbl.power_breakdown
        assert pb is not None
        self.assertAlmostEqual(
            pb["facility_wh"] + pb["fleet_idle_wh"] + pb["cluster_fabric_wh"]
            + pb["rack_host_wh"] + pb["vrm_pdn_wh"] + pb["active_silicon_wh"],
            pb["utility_wh"],
            places=4,
        )

        for out in (svg, md, txt, qtxt):
            self.assertNotIn("\u2014", out)
        self.assertEqual(len(qtxt.splitlines()), 1)
        self.assertIn("Tier D", md)
        self.assertIn("ISO 30134-2", md)

    def test_rfp_comparison_detects_clean_separation_and_exports_csv(self):
        comp = label.compare_endpoints(
            "openai/gpt-oss-120b",
            [
                "Nebius:FI",
                "Amazon Bedrock:aws:eu-north-1",
                "DeepInfra",
                "Amazon Bedrock:aws:us-east-1",
            ],
            offline=True,
        )
        self.assertEqual(len(comp["rows"]), 4)
        self.assertEqual(comp["rows"][0]["comparison_status"], "lowest_midpoint")
        self.assertGreaterEqual(comp["decidable_pairs_vs_lowest"], 1)
        statuses = {r["comparison_status"] for r in comp["rows"]}
        self.assertIn("separated_higher", statuses)

        md = label.render_rfp_markdown(comp)
        self.assertNotIn("\u2014", md)
        self.assertIn("Decision check:", md)

        csv_text = label.render_rfp_csv(comp)
        rows = list(csv.DictReader(csv_text.splitlines()))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["rank"], "1")

    def test_cli_modes_and_file_output(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = label.main(["openai/gpt-oss-120b", "--provider", "DeepInfra", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["model"], "openai/gpt-oss-120b")
        self.assertTrue(parsed["is_modelled"])

        with tempfile.TemporaryDirectory() as td:
            svg_out = Path(td) / "ep.svg"
            rc = label.main([
                "openai/gpt-oss-120b", "--provider", "Nebius", "--zone", "FI",
                "--svg", "-q", "-o", str(svg_out),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(svg_out.is_file())
            ET.fromstring(svg_out.read_text(encoding="utf-8"))

            csv_out = Path(td) / "rfp.csv"
            rc = label.main([
                "openai/gpt-oss-120b", "--rfp", "Nebius:FI,Amazon Bedrock:aws:us-east-1",
                "--csv", "-q", "-o", str(csv_out),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(list(csv.DictReader(csv_out.read_text(encoding="utf-8").splitlines()))), 2)

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = label.main(["anthropic/claude-sonnet-4.6", "--provider", "Anthropic"])
        self.assertEqual(rc, 1)
        self.assertIn("--assume-closed-size", err_buf.getvalue())

    def test_docs_label_html_is_offline_and_emdash_free(self):
        html_text = (ROOT / "docs" / "lab" / "label.html").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", html_text)
        self.assertNotIn("https://cdn", html_text)
        self.assertIn('<script src="../estimator.js"></script>', html_text)


class ProcurementExportTests(unittest.TestCase):
    def test_report_cli_procurement_export_on_synthetic_fixtures(self):
        fixture_claude = ROOT / "fixtures" / "usage" / "claude"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            buf = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                rc = report.main([
                    "--claude-dir", str(fixture_claude),
                    "--no-codex", "--no-gemini", "--no-antigravity", "--no-pi", "--no-opencode",
                    "--no-cache", "--yes", "--json", "--quiet",
                    "--procurement", "--org", "Acme Platform",
                    "--out", str(out_dir),
                ])
            self.assertEqual(rc, 0, err.getvalue())
            payload = json.loads(buf.getvalue())
            self.assertIn("procurement", payload)
            proc = payload["procurement"]
            self.assertTrue(proc["is_modelled"])
            self.assertEqual(proc["organization"], "Acme Platform")
            self.assertIn("NOT a formal", proc["certification_status"])
            self.assertGreater(proc["totals"]["calls"], 0)
            self.assertTrue(proc["by_provider"])
            t, out = payload["total"], proc["totals"]
            self.assertGreater(t["prompt"], 0)
            self.assertGreater(t["write"], 0)
            self.assertEqual(out["prompt_tokens"], t["prompt"])
            self.assertEqual(out["cache_write_tokens"], t["write"])
            self.assertEqual(out["uncached_tokens"], t["prompt"] - t["cached"] - t["write"])
            self.assertEqual(out["cache_hit_rate_pct"], round(100 * t["cached"] / t["prompt"], 1))
            self.assertEqual(sum(m["prompt_tokens"] for m in proc["by_model"]), t["prompt"])
            self.assertEqual([lv["saved_pct"] for lv in proc["reduction_levers"]],
                             [lv["saved_pct"] for lv in (payload["advice"] + payload["advice_other"])[:5]])

            json_file = out_dir / "procurement_summary.json"
            csv_file = out_dir / "procurement_providers.csv"
            self.assertTrue(json_file.is_file())
            self.assertTrue(csv_file.is_file())
            disk_proc = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_proc["organization"], "Acme Platform")
            csv_rows = list(csv.DictReader(csv_file.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(csv_rows), len(proc["by_provider"]))
            self.assertEqual(csv_rows[0]["organization"], "Acme Platform")

    def test_each_provider_keeps_its_own_calls(self):
        """One small and one large call to the same model must not be averaged across providers."""
        def call(cid, provider, out, usd):
            return ui.Call(call_id=cid, agent="openrouter", model_raw="deepseek/deepseek-chat",
                           model="deepseek/deepseek-chat", provider=provider, created_at="2026-02-01T12:00:00+00:00",
                           tokens_prompt=1000, tokens_cached=0, tokens_out=out, logged_cost_usd=usd)
        calls = [call("a", "DeepSeek", 100, 0.01), call("b", "Nebius", 10000, 0.99)]
        est = {c.call_id: report.estimate_call(c) for c in calls}
        rep = report.build_report(calls, est, [], sources=[], skipped={}, notes=[], names=None, share=False,
                                  method="test")
        proc = report.build_procurement_export(rep)
        rows = {r["provider"]: r for r in proc["by_provider"]}
        self.assertGreater(est["b"]["mid"], 5 * est["a"]["mid"])
        for c in calls:
            row, e = rows[c.provider], est[c.call_id]
            self.assertEqual(row["calls"], 1)
            self.assertAlmostEqual(row["estimated_spend_usd"], c.logged_cost_usd, places=3)
            for key, field in (("lo", "low"), ("mid", "mid"), ("hi", "high")):
                self.assertAlmostEqual(row[f"usage_co2e_kg_{field}"], e[key] / 1000, places=5)
        self.assertAlmostEqual(sum(r["usage_co2e_kg_mid"] for r in rows.values()),
                               proc["totals"]["usage_co2e_kg_mid"], places=5)


if __name__ == "__main__":
    unittest.main()
