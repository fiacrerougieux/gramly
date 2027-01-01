"""Offline routing refusals, quality fallback, and ledger CLI round trips."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import advisor
import grid
import router as r
from tests.test_settlement import SMALL, LARGE

EP = dict(provider_name="DeepInfra", tag="deepinfra/fp8", status=0)
TINY = dict(EP, tag="small", max_prompt_tokens=1)


class Routing(unittest.TestCase):
    def setUp(self):
        self.enterContext(grid.offline_mode(pinned=True))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ledger = self.root / "decisions.jsonl"

    def cli(self, *args):
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(r.main(list(map(str, args))), 0)
        return out.getvalue(), err.getvalue()

    def test_public_and_authenticated_fetches(self):
        data = dict(data=dict(endpoints=[EP]))
        with (
            patch(
                "urllib.request.urlopen",
                side_effect=lambda *a, **kw: io.BytesIO(json.dumps(data).encode()),
            ) as get,
            patch.object(r.tc, "secret", return_value="synthetic"),
        ):
            self.assertEqual(r.fetch_endpoints(SMALL + ":free"), [EP])
            self.assertIn(":free/endpoints", get.call_args.args[0].full_url)
            self.assertEqual(r.fetch_openrouter_benchmarks()["data"], data)
            self.assertEqual(
                get.call_args.args[0].get_header("Authorization"), "Bearer synthetic"
            )

    def test_invalid_stats_and_missing_grid(self):
        self.assertIsNone(r._parse_price("missing"))
        for stat in ({"median": "x"}, {}, []):
            self.assertIsNone(r._parse_stat_p50(stat))
        self.assertEqual(r._parse_stat_p50("2.0"), 2)
        for p in (None, "   "):
            self.assertFalse(r._matches_incumbent(EP, p))
        with patch.object(r.tc, "candidate_zones", return_value=([], "unknown")):
            self.assertEqual(r.rank_endpoints([EP]), [])
        for kwargs in [dict(strategy="bad"), dict(rank_by="bad")]:
            with self.assertRaises(ValueError):
                r.rank_endpoints([EP], **kwargs)
        with self.assertRaises(ValueError):
            r._sort_key_for("unknown", "mid")
        self.assertFalse(r.compare_policies([]))
        self.assertIsNone(r.confidence_tie_set([])["best_tag"])
        self.assertIn("No matching", r.format_table([]))

    def test_pairs_and_quality_fallbacks(self):
        a = r.rank_endpoints([EP], model=SMALL)[0]
        b = replace(a, tag="other", throughput_p50_tps=18)
        self.assertEqual(r._unshared_load_sigma_pair(a, a), 0)
        self.assertGreater(
            r._unshared_load_sigma_pair(replace(a, throughput_p50_tps=10), b), 0
        )
        for triple, expect in [
            ((0, 1, 1), 0.5),
            ((1, 1, 0), 0.5),
            ((1, 2, 0), 1),
            ((2, 1, 0), 0),
        ]:
            with patch.object(r, "_paired_log_sigma", return_value=triple):
                self.assertEqual(r.paired_prob_lower(a, b), expect)
        with self.assertRaises(ValueError):
            r.rank_models_by_quality([], task="invalid")
        with patch.object(advisor, "QUALITY_BENCHMARKS", {}):
            none = r.rank_models_by_quality(
                ["bogus", SMALL, LARGE],
                quality_scores={LARGE: 0.8},
                endpoints_by_model={},
            )
            self.assertEqual(len(none["skipped"]), 3)
            self.assertIn("skipped", r.format_quality_table(none))
        for floor, flag in [(0.5, "slo_fallback"), (0.95, "quality_fallback")]:
            res = r.rank_models_by_quality(
                [SMALL, LARGE],
                quality_scores={SMALL: 0.8, LARGE: 0.8},
                endpoints_by_model={SMALL: [EP], LARGE: [TINY]},
                strategy="low",
                min_quality=floor,
                min_tps=10,
                min_uptime=0.9,
                baseline_model="missing",
            )
            self.assertTrue(res[flag])
            text = r.format_quality_table(res)
            self.assertIn("Skipped", text)
            self.assertIn("Quality fallback" if floor > 0.8 else "no saving", text)

    def test_a_route_is_only_called_the_winner_when_the_data_can_tell(self):
        def verdict(second_quality, tag="scaleway/fr-par"):
            endpoint = dict(EP, provider_name="Scaleway", tag=tag)
            return r.format_quality_table(r.rank_models_by_quality(
                [SMALL, LARGE], quality_scores={SMALL: 0.8, LARGE: second_quality}, min_quality=0.1,
                endpoints_by_model={SMALL: [endpoint], LARGE: [endpoint]}))
        self.assertIn("Winner: ", verdict(0.2))
        with patch.object(r, "_comparison_limits", return_value=["unsupported load"]):
            text = verdict(0.2)
        self.assertIn("Best guess: ", text)
        self.assertIn("cannot separate it from 1 other route:", text)
        self.assertIn("Quality score from: user_eval.", text)

    def test_one_host_with_unknown_energy_says_so(self):
        listings = [r.EndpointScore("x", tag, None, intensity_low=1, intensity_mid=1, intensity_high=1) for tag in ("a", "b")]
        self.assertIn("2 listings on the same grid. We can't estimate their energy", r.format_table(listings))

    def test_a_winner_must_beat_every_endpoint_of_the_other_models(self):
        slow, twin = dict(EP, provider_name="Scaleway", tag="scaleway/fr-par"), dict(EP, provider_name="Scaleway", tag="scaleway/twin")
        def result(small, large):
            return r.rank_models_by_quality([SMALL, LARGE], quality_scores={SMALL: 0.8, LARGE: 0.2}, min_quality=0.1,
                                            endpoints_by_model={SMALL: small, LARGE: large})
        real = r.confidence_tie_set

        def close_to_twin(scores, **kw):        # only the rival's second endpoint is too close
            tie = real(scores, **kw)
            if any(LARGE in s.tag and "twin" in s.tag for s in scores):
                tie["tie_tags"] = [tie["best_tag"], next(s.tag for s in scores if "twin" in s.tag)]
            return tie
        self.assertEqual(result([slow], [slow, twin])["verdict"]["label"], "Winner")
        with patch.object(r, "confidence_tie_set", close_to_twin):
            verdict = result([slow], [slow, twin])["verdict"]
        self.assertEqual((verdict["label"], verdict["cannot_separate"]), ("Best guess", [f"{LARGE} via scaleway/twin"]))
        self.assertEqual(result([slow, twin], [slow])["verdict"]["providers_too_close"], [])     # one host's two listings
        with patch.object(r, "same_listing", return_value=False):
            own = result([slow, twin], [slow])
        self.assertEqual((own["verdict"]["label"], len(own["verdict"]["providers_too_close"])), ("Winner", 1))
        self.assertIn("other provider of this model: scaleway/", r.format_quality_table(own))

    def test_no_pick_when_only_the_grids_are_known(self):
        clean = r.EndpointScore("A", "a", None, intensity_low=10, intensity_mid=10, intensity_high=10)
        dirty = r.EndpointScore("B", "b", None, intensity_low=900, intensity_mid=900, intensity_high=900)
        tie = r.confidence_tie_set([clean, dirty])
        self.assertTrue(tie["abstain"])
        self.assertIn("energy unknown", tie["comparison_limits"]["b"][0])

    def test_cli_validation(self):
        with redirect_stderr(io.StringIO()):
            for args in (
                [],
                [SMALL, "--dispatch", "x"],
                ["--models", SMALL, "--dispatch", "x"],
            ):
                with self.assertRaises(SystemExit):
                    r.main(args)
        self.ledger.write_text("\n")
        with self.assertRaisesRegex(ValueError, "No decisions"):
            r.attach_execution(self.ledger, {"request_id": "x", "success": True})
        self.assertIn("No decisions", self.cli("settle", self.ledger, "--offline")[0])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            r.main(["record-execution", str(self.ledger)])

    @patch.object(r, "fetch_endpoints", return_value=[EP, TINY])
    def test_cli_ranking_record_and_settlement(self, _fetch):
        log = ["--log-decision", self.ledger]
        many = ["--models", SMALL, "--quality-map", SMALL + "=0.9"]
        out, err = self.cli(*many, *log, "--json")
        self.assertIn("Logged", err)
        self.assertEqual(json.loads(out)["routes"][0]["model"], SMALL)
        again = r.rank_models_by_quality([SMALL, SMALL + ":free"], quality_scores={SMALL: 0.9}, endpoints_by_model={SMALL: [EP]})
        self.assertEqual((len(again["routes"]), len(again["skipped"])), (1, 1))
        self.assertIn(SMALL, self.cli(*many)[0])
        out, err = self.cli(SMALL, *log)
        self.assertIn("Excluded", err)
        self.assertIn("Logged", err)
        self.assertEqual(json.loads(self.cli(SMALL, "--json")[0])[0]["tag"], EP["tag"])
        self.assertIn(
            "baselines", json.loads(self.cli(SMALL, "--json", "--compare-baselines")[0])
        )
        with patch.object(r, "fetch_endpoints", return_value=[EP, dict(EP, provider_name="Together", tag="together/fp8")]):
            out, err = self.cli(SMALL, "--json")
        self.assertEqual(len(json.loads(out)), 2)
        for endpoints, abstain, said in (([EP], False, "only one endpoint"), ([EP, dict(EP, tag="b")], False, "clear winner"),
                                         ([EP, dict(EP, tag="b")], True, "no clear winner")):
            with (self.subTest(said), patch.object(r, "fetch_endpoints", return_value=endpoints),
                  patch.object(r, "confidence_tie_set", lambda s, **_: {"abstain": abstain})):
                ledger = self.root / f"verdict-{said}.jsonl"
                self.cli(SMALL, "--log-decision", ledger, "--json")
                self.assertIn(f'"verdict: {said}', ledger.read_text())
        self.assertIn("No clear winner", err)
        response = self.root / "response.json"
        response.write_text(
            json.dumps({"id": "synthetic", "choices": [{"finish_reason": "stop"}]})
        )
        out, _ = self.cli(
            "record-execution", self.ledger, "--from-response", response, "--success"
        )
        self.assertIn("Recorded", out)
        with patch.object(
            r,
            "dispatch_decision",
            return_value=(
                {"choices": [{"message": {"content": "reply"}}]},
                {"request_id": "dispatch", "success": True},
            ),
        ):
            self.assertIn("reply", self.cli(SMALL, *log, "--dispatch", "prompt")[1])
        args = ["settle", self.ledger, "--offline"]
        self.assertEqual(json.loads(self.cli(*args, "--json")[0])["n_executed"], 2)
        self.assertIn("2 executed", self.cli(*args, "-q")[0])

    def test_windows_lock_released_on_exception(self):
        api = Mock()
        with (
            patch.dict(sys.modules, {"msvcrt": api}),
            patch.object(sys, "platform", "win32"),
        ):
            with self.assertRaises(ValueError), r._ledger_lock(self.ledger):
                raise ValueError("cancelled")
        self.assertEqual(
            [c.args[1:] for c in api.locking.call_args_list],
            [(api.LK_LOCK, 1), (api.LK_UNLCK, 1)],
        )

    def test_bad_accounting_evidence(self):
        with patch.object(grid, "resolve_zone", side_effect=KeyError):
            self.assertEqual(
                r._settle_side_intensity(
                    {"zones": ["missing"], "intensity_mid": 4}, None, live_grid=False
                ),
                (4, 0, 1),
            )
        self.assertFalse(r._cache_reported({"cached_tokens": "?"}))
        for v in ("?", -1):
            self.assertIsNone(
                r._observed_usage({"prompt_tokens": 1, "completion_tokens": v})
            )
        self.assertEqual(r._iso_week("invalid"), "unknown")
        meter = dict(
            metered_energy_wh=5, metered_scope="it", metered_attribution="request"
        )
        self.assertEqual(r._meter_reading(meter, None)["reason"], "no_pue")
        self.assertEqual(
            r._meter_reading(dict(meter, metered_energy_wh="x"), 1)["reason"],
            "not_a_number",
        )
        for share in ("?", -1, 2):
            ex = dict(meter, metered_attribution="shared_window", metered_share=share)
            self.assertEqual(
                r._meter_reading(ex, 1)["reason"], "shared_window_unallocated"
            )

    def test_retried_task_earliest_attempt_and_unsettleable_record(self):
        a, b = [
            r.rank_endpoints([EP], model=m, include_embodied=True)[0]
            for m in [SMALL, LARGE]
        ]
        with self.assertRaises(ValueError):
            r.log_decision(self.ledger, a, metric="bad")
        for day in (2, 1):
            rec = r.log_decision(
                self.ledger,
                a,
                baseline_dict=r._endpoint_snapshot(b),
                at_iso=f"2026-12-0{day}T00:00:00Z",
                task_id="task",
                include_embodied=True,
                execution=dict(
                    request_id=str(day),
                    success=True,
                    model="unknown/unknown",
                    prompt_tokens=5,
                    completion_tokens=1,
                ),
            )
        with self.ledger.open("a") as f:
            f.write(json.dumps(dict(rec, metric="per_resolved", execution={})) + "\n")
        result = r.settle_decisions(self.ledger, live_grid=False)
        self.assertEqual(result["n_unsettleable"], 1)
        self.assertTrue(result["tasks"][0]["first_ts"].startswith("2026-12-01"))
        self.assertIn("forecast energy kept", str(result["decisions"]))
        self.assertIn("Embodied difference", r.format_settlement(result))
