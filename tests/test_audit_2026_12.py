"""Regression tests for the adversarial audit of 12 December 2026 (software defects it reproduced)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import report
import router
import token_carbon as tc
import usage_import as ui

CLAUDE_FILE = (Path(__file__).resolve().parents[1] / "fixtures" / "usage" / "claude" / "projects"
               / "-home-dev-alpha" / "s-alpha-1.jsonl")
GEN = {"model": "openai/gpt-oss-120b", "provider_name": "DeepInfra", "created_at": "2026-11-04T12:00:00+00:00",
       "native_tokens_prompt": 500, "native_tokens_completion": 500}


def _call(**kw) -> ui.Call:
    base = dict(call_id="t:1", agent="claude-code", model_raw="x", model="anthropic/claude-opus-5.5",
                provider="Anthropic", created_at="2026-11-02T09:00:00+00:00", tokens_prompt=40000,
                tokens_cached=30000, tokens_cache_write=4000, tokens_out=350, session_hash="s", project_hash="p")
    base.update(kw)
    return ui.Call(**base)


class CrossFileDuplicates(unittest.TestCase):
    """A call logged in two files belongs to both: selecting or dropping one file must not lose it."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        d = Path(self._td.name)
        self.a, self.b = d / "a" / "s.jsonl", d / "b" / "s.jsonl"
        for p in (self.a, self.b):
            p.parent.mkdir()
            shutil.copy(CLAUDE_FILE, p)
        self.store = ui.UsageStore(d / "c.sqlite")

    def tearDown(self):
        self.store.close()
        self._td.cleanup()

    def test_second_copy_alone_still_returns_its_calls(self):
        both = ui.import_files(self.store, {"claude-code": [self.a, self.b]})
        self.assertGreater(len(both.calls), 0)
        self.assertEqual(both.cross_file_duplicates, len(both.calls))
        only_b = ui.import_files(self.store, {"claude-code": [self.b]})
        self.assertEqual(sorted(c.call_id for c in only_b.calls), sorted(c.call_id for c in both.calls))

    def test_rereading_one_copy_keeps_the_other(self):
        both = ui.import_files(self.store, {"claude-code": [self.a, self.b]})
        self.a.write_text("")  # first copy emptied (rotated): its calls must survive in the second
        ui.import_files(self.store, {"claude-code": [self.a]})
        only_b = ui.import_files(self.store, {"claude-code": [self.b]})
        self.assertEqual(len(only_b.calls), len(both.calls))
        self.assertEqual(ui.import_files(self.store, {"claude-code": [self.a]}).calls, [])

    def test_selecting_both_does_not_double_count(self):
        n = len(ui.import_files(self.store, {"claude-code": [self.a]}).calls)
        self.assertEqual(len(ui.import_files(self.store, {"claude-code": [self.a, self.b]}).calls), n)


class ImportSettings(unittest.TestCase):
    def test_changing_provider_rereads_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            store = ui.UsageStore(Path(d) / "c.sqlite")
            files = {"claude-code": [CLAUDE_FILE]}
            first = ui.import_files(store, files, claude_provider="Anthropic")
            again = ui.import_files(store, files, claude_provider="Anthropic")
            self.assertEqual(again.files_cached, 1)
            moved = ui.import_files(store, files, claude_provider="Google")
            self.assertEqual((moved.files_read, moved.files_cached), (1, 0))
            self.assertTrue(first.calls)
            self.assertEqual({c.provider for c in moved.calls}, {"Google"})
            store.close()


class EstimateCache(unittest.TestCase):
    def test_changed_tokens_with_same_id_are_re_estimated(self):
        store = ui.UsageStore(None)
        small, big = _call(tokens_out=350), _call(tokens_out=3500)
        e1 = report.estimate_all(store, [small], method="m")["t:1"]
        e2 = report.estimate_all(store, [big], method="m")["t:1"]
        self.assertEqual(e2, report.estimate_call(big))
        self.assertGreater(e2["mid"], 2 * e1["mid"])
        # The unchanged call is still served from the cache.
        with mock.patch.object(report, "estimate_call", side_effect=AssertionError("re-estimated")):
            self.assertEqual(report.estimate_all(store, [big], method="m")["t:1"], e2)
        store.close()

    def test_hash_ignores_only_the_source_file(self):
        self.assertEqual(ui.call_hash(_call(file_key="a")), ui.call_hash(_call(file_key="b")))
        self.assertNotEqual(ui.call_hash(_call()), ui.call_hash(_call(provider="Google")))


class PhysicalInputs(unittest.TestCase):
    def test_pue_below_one_is_rejected(self):
        for bad in (-1.0, 0.0, 0.5, 0.999, float("nan"), float("inf")):
            with self.subTest(pue=bad), self.assertRaises(ValueError):
                tc.footprint(dict(GEN), pue=bad, offline=True)
        f = tc.footprint(dict(GEN), pue=1.2, offline=True)
        self.assertGreater(f.usage_g_mid, 0.0)

    def test_parameter_counts_and_tokens_are_checked(self):
        cases = [dict(total_b=-5.0, active_b=1.0), dict(total_b=10.0, active_b=20.0),
                 dict(total_b=float("nan"), active_b=1.0)]
        for kw in cases:
            with self.subTest(**kw), self.assertRaises(ValueError):
                tc.footprint(dict(GEN), offline=True, **kw)
        with self.assertRaises(ValueError):
            tc.footprint({**GEN, "native_tokens_completion": -10}, offline=True)
        with self.assertRaises(ValueError):
            tc.footprint(dict(GEN), batch=0, offline=True)


class RouterUsesCallDate(unittest.TestCase):
    def test_zone_lookups_get_the_decision_time(self):
        seen = []
        real = tc.provider_zones

        def spy(*a, **kw):
            seen.append(a[3] if len(a) > 3 else kw.get("at_iso"))
            return real(*a, **kw)

        ep = {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8"}
        with mock.patch.object(tc, "provider_zones", side_effect=spy), mock.patch("grid.intensity", return_value=None):
            router.score_endpoint(ep, "2025-03-01T00:00:00Z", model="meta-llama/llama-3.1-8b-instruct")
            side = {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "model": "meta-llama/llama-3.1-8b-instruct"}
            router._reestimate_side(side, {"timestamp_utc": "2025-04-01T00:00:00Z"}, (100, 10, 0),
                                    provider="Together", tag="together/fp8")
        self.assertEqual(seen, ["2025-03-01T00:00:00Z", "2025-04-01T00:00:00Z"])



class MissingZonesWidenTheRange(unittest.TestCase):
    def test_a_zone_without_data_cannot_narrow_the_band(self):
        known = tc.footprint(dict(GEN), zones=["FR"], offline=True)
        gap = tc.footprint(dict(GEN), zones=["FR", "XX-NO-DATA"], offline=True)
        span = [a["intensity"] for a in tc.ANNUAL_INTENSITY.values()]
        self.assertLess(gap.usage_g_low, known.usage_g_low)
        self.assertGreater(gap.usage_g_high, known.usage_g_high)
        self.assertEqual(gap.data_quality["grid"], 5)
        self.assertTrue(any("range widened" in n for n in gap.notes))
        self.assertTrue(min(span) < max(span))


class TimestampsAreChecked(unittest.TestCase):
    def test_garbled_created_at_is_rejected(self):
        with self.assertRaises(ValueError):
            tc.footprint({**GEN, "created_at": "yesterday"}, offline=True)
        tc.footprint({**GEN, "created_at": "2026-11-04T12:00:00Z"}, offline=True)
        tc.footprint({**GEN, "created_at": "2026-11-04 12:00:00"}, offline=True)


class OpenRouterMetadataReachesTheReport(unittest.TestCase):
    def test_quantisation_and_hardware_change_the_estimate(self):
        base = dict(model="deepseek/deepseek-v3.1", provider="DeepInfra", agent="openrouter", tokens_cache_write=0)
        plain = report.estimate_call(_call(**base))
        fp4 = report.estimate_call(_call(quantization="fp4", **base))
        b200 = report.estimate_call(_call(hardware="b200", **base))
        self.assertNotEqual(fp4["wh_mid"], plain["wh_mid"])
        self.assertNotEqual(b200["wh_mid"], plain["wh_mid"])

    def test_unknown_hardware_names_are_dropped_not_fatal(self):
        self.assertEqual(ui._known_hardware("B200 "), "b200")
        self.assertIsNone(ui._known_hardware("some-new-chip"))
        self.assertIsNone(ui._known_hardware(None))


class LiveEstimatesExpire(unittest.TestCase):
    def test_online_tag_rolls_over_weekly(self):
        week = report.ONLINE_MAX_AGE_DAYS * 86400
        t0 = 1_800_000_000 - (1_800_000_000 % week)
        self.assertEqual(report.online_suffix(t0), report.online_suffix(t0 + week - 1))
        self.assertNotEqual(report.online_suffix(t0), report.online_suffix(t0 + week))


class RouterScoreWording(unittest.TestCase):
    def test_abstention_says_the_score_is_not_a_probability(self):
        doc = router.__doc__ + (router.confidence_tie_set.__doc__ or "")
        self.assertIn("not calibrated probabilities", doc)


if __name__ == "__main__":
    unittest.main()
