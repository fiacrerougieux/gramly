"""Regression tests for the cross-entry-point findings of the December 2026 repository review.

Each test is one of the review's controlled examples: the same call or records through two entry
points, an estimate cache that must miss when a deciding input changes, the CLI's JSON provenance,
and local inputs that must be refused before anything is billed.
"""
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import advisor
import grid
import report
import token_carbon as tc
import usage_import as ui

MISTRAL = "mistralai/mistral-small-3.1-24b-instruct"


def _openrouter_records(**extra):
    """Two OpenRouter calls a minute apart with no session ID and no cached-token count."""
    base = {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "DeepInfra",
            "tokens_prompt": 30_000, "tokens_completion": 400, "generation_time": 9000, **extra}
    return [{**base, "id": "gen-a", "created_at": "2026-12-01T10:00:00Z"},
            {**base, "id": "gen-b", "created_at": "2026-12-01T10:01:00Z"}]


class RegionalEvidenceReachesTheAdvisor(unittest.TestCase):
    """A Mistral call marked Europe: the advisor must resolve the EU mix, as footprint() does."""

    GEN = {"model": MISTRAL, "provider_name": "Mistral", "data_region": "europe",
           "created_at": "2026-12-01T12:00:00+00:00", "native_tokens_prompt": 2000,
           "native_tokens_completion": 500}
    EU = sorted(tc._expand(["@EU"]))

    def test_advisor_and_footprint_resolve_the_same_zone_and_carbon(self):
        fp = tc.footprint(dict(self.GEN), offline=True)
        with grid.offline_mode(True):
            rep = advisor.analyze_logs([dict(self.GEN)], task="coding")
        self.assertEqual(sorted({g["zone"] for g in fp.zones}), self.EU)
        self.assertAlmostEqual(rep.total_energy_wh, fp.energy_wh, places=9)
        self.assertAlmostEqual(rep.total_g_mid, fp.usage_g_mid, places=9)

    def test_endpoint_tag_is_carried_by_the_advisor_record(self):
        n = advisor.normalize_record({**self.GEN, "endpoint_tag": "mistral/eu"})
        self.assertEqual((n.endpoint_tag, n.data_region), ("mistral/eu", "europe"))

    def test_usage_report_carries_the_region_to_footprint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "or.json"
            path.write_text(json.dumps([{**self.GEN, "id": "gen-eu"}]))
            calls, _ = ui.parse_openrouter(path)
        self.assertEqual(calls[0].data_region, "europe")
        est = report.estimate_call(calls[0], offline=True)
        self.assertEqual(sorted(est["zones"]), self.EU)


class MissingObservationsStayMissing(unittest.TestCase):
    """No session ID and no cache count must not become an app-wide session and an observed zero."""

    def _import(self, recs):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "or.json"
            path.write_text(json.dumps(recs))
            calls, _ = ui.parse_openrouter(path)
        return calls

    def test_import_keeps_session_and_cache_count_unknown(self):
        calls = self._import(_openrouter_records(app_name="my-app"))
        self.assertEqual([c.session_hash for c in calls], ["", ""])
        self.assertEqual([c.cache_observed for c in calls], [False, False])

    def test_report_and_standalone_advisor_give_the_same_advice(self):
        recs = _openrouter_records(app_name="my-app")
        with grid.offline_mode(True):
            alone = advisor.analyze_logs([dict(r) for r in recs], task="coding")
            via_report, _ = report.advisor_levers(self._import(recs))
        alone_keys = sorted(f"advisor:{lv.lever}" for lv in alone.levers
                            if lv.kind == "physical" and lv.saved_g_mid > 0)
        self.assertNotIn("advisor:prompt_caching", alone_keys)
        self.assertEqual(sorted(lv["key"] for lv in via_report), alone_keys)

    def test_observed_values_still_pass_through(self):
        calls = self._import(_openrouter_records(session_id="s1", native_tokens_cached=0))
        self.assertEqual(len({c.session_hash for c in calls}), 1)
        self.assertNotEqual(calls[0].session_hash, "")
        self.assertEqual([c.cache_observed for c in calls], [True, True])

    def test_calls_without_session_are_not_one_session_in_the_report(self):
        calls = self._import(_openrouter_records())
        ests = {c.call_id: report.estimate_call(c, offline=True) for c in calls}
        rep = report.build_report(calls, ests, [], sources=[], skipped={}, names=None, share=False,
                                  notes=[], method="m")
        self.assertEqual(rep["sessions"], [])
        self.assertGreater(rep["total"]["mid"], 0)


class EstimateCacheKey(unittest.TestCase):
    def test_list_price_file_is_part_of_the_method_key(self):
        before = report.method_key()
        with tempfile.TemporaryDirectory() as d:
            alt = Path(d) / "list_prices.json"
            prices = json.loads(report.PRICES_FILE.read_text(encoding="utf-8"))
            prices["_meta"]["as_of"] = "1999-01-01"
            alt.write_text(json.dumps(prices))
            with mock.patch.object(report, "PRICES_FILE", alt):
                self.assertNotEqual(report.method_key(), before)
        self.assertEqual(report.method_key(), before)


class CliJsonProvenance(unittest.TestCase):
    def test_per_estimate_provenance_is_not_overwritten(self):
        gen = {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
               "native_tokens_prompt": 100, "native_tokens_completion": 50}
        fp = tc.footprint(gen, offline=True)
        resp = {"choices": [{"message": {"content": "hi"}}]}
        fake = mock.Mock()
        fake.return_value.chat.return_value = (resp, fp)
        out = io.StringIO()
        with mock.patch.object(tc, "CarbonOpenRouter", fake), contextlib.redirect_stdout(out):
            tc.main(["hello", "--json"])
        doc = json.loads(out.getvalue())
        self.assertEqual(doc["provenance"], json.loads(json.dumps(asdict(fp)["provenance"])))
        self.assertGreater(len(doc["provenance"]), 3)
        self.assertIn("inputs", doc["run_provenance"])


class LocalInputsBeforeBilling(unittest.TestCase):
    def _client(self, **kw):
        with mock.patch.object(tc, "secret", return_value="test-key"):
            return tc.CarbonOpenRouter(**kw)

    def test_invalid_pue_is_refused_before_any_request(self):
        with mock.patch.object(tc, "_http") as http:
            with self.assertRaises(ValueError):
                self._client(pue=0.5).chat("meta-llama/llama-3.1-8b-instruct", [{"role": "user", "content": "x"}])
            self.assertEqual(http.call_count, 0)

    def test_zero_active_size_is_refused_before_any_request(self):
        c = self._client()
        with mock.patch.object(tc, "_http") as http:
            for kw in ({"active_b": 0}, {"total_b": 0}, {"batch": 0}, {"speculative": "warp"}):
                with self.subTest(**kw), self.assertRaises(ValueError):
                    c.chat("meta-llama/llama-3.1-8b-instruct", [{"role": "user", "content": "x"}], **kw)
            self.assertEqual(http.call_count, 0)

    def test_explicit_zero_active_size_is_not_replaced_by_a_default(self):
        gen = {"model": "meta-llama/llama-3.1-8b-instruct", "provider_name": "DeepInfra",
               "native_tokens_prompt": 100, "native_tokens_completion": 50}
        with self.assertRaises(ValueError):
            tc.footprint(gen, active_b=0, offline=True)
        with self.assertRaises(ValueError):
            tc.footprint(gen, total_b=10, active_b=0, offline=True)


if __name__ == "__main__":
    unittest.main()
