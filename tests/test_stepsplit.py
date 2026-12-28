"""External validation case: per-request split of measured batch energy (StepSplit, offline)."""
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import validate_stepsplit as vs  # noqa: E402

# Share-error ceilings for the production dense GPU formula at batch 8, set just above the values at
# introduction (0.418 static, 0.371 continuous). A change that splits batch energy worse fails here;
# an improvement passes and the ceiling can then be lowered.
CEILING_B8 = {"static": 0.43, "continuous": 0.38}

# Upstream's published token-baseline row (stepsplit/README.md @ 70cf904), to three decimals.
UPSTREAM_TOKEN_BASELINE = {"static": 0.559, "continuous": 0.516}


class StepSplitData(unittest.TestCase):
    def test_vendored_files_are_pinned_and_complete(self):
        d = vs.load()
        self.assertEqual(d["_meta"]["commit"], vs.COMMIT)
        self.assertEqual(d["_meta"]["license"], "MIT")
        self.assertEqual(len(d["_meta"]["upstream_sha256"]), 33)
        self.assertEqual(len(d["identical_batches"]), 180)
        self.assertTrue(all(e > 0 for *_, e in d["identical_batches"]))
        self.assertEqual(len(d["groups"]), 32)
        for regime in vs.REGIMES:
            self.assertEqual(sum(g["regime"] == regime for g in d["groups"]), 16)
        for g in d["groups"]:
            self.assertEqual(len(g["requests"]), vs.N)
            self.assertEqual(len(g["subset_busy_energy_j"]), 2 ** vs.N - 1)
            self.assertTrue(all(e > 0 for e in g["subset_busy_energy_j"]))


class ShapleyReference(unittest.TestCase):
    def test_additive_game_returns_each_players_own_value(self):
        own = [1.0, 2.0, 3.0]
        sub = [sum(own[k] for k in range(3) if m >> k & 1) for m in range(1, 8)]
        for a, b in zip(vs.shapley(sub, n=3), own):
            self.assertAlmostEqual(a, b)

    def test_shares_sum_to_the_measured_group_energy(self):
        for g in vs.load()["groups"]:
            phi = vs.shapley(g["subset_busy_energy_j"])
            self.assertTrue(math.isclose(sum(phi), g["subset_busy_energy_j"][-1], rel_tol=1e-9))


class SkippedRequests(unittest.TestCase):
    def test_without_shared_work_a_request_saves_its_whole_share(self):
        sub = [sum((1.0, 2.0, 3.0)[k] for k in range(3) if m >> k & 1) for m in range(1, 8)]
        for k in (1, 2, 3):
            self.assertAlmostEqual(vs.skipped_saving(sub, k, n=3), 1.0)

    def test_shared_work_stays_until_the_last_request_goes(self):
        # 6 J whoever is there, plus 1 J each: a full group of three uses 9 J, so each share is 3 J.
        sub = [6.0 + m.bit_count() for m in range(1, 8)]
        self.assertAlmostEqual(vs.skipped_saving(sub, 1, n=3), 1 / 3)
        self.assertAlmostEqual(vs.skipped_saving(sub, 2, n=3), 2 / 6)
        self.assertAlmostEqual(vs.skipped_saving(sub, 3, n=3), 1.0)

    def test_halving_uses_only_prompt_lengths_run_at_every_size(self):
        rows = [[p, 256, m, 6.0 + m] for p in (128, 512) for m in (1, 2, 4)] + [[8192, 256, 1, 50.0], [128, 64, 4, 1.0]]
        got = vs.halving_saving({"identical_batches": rows})
        self.assertEqual({m: len(v) for m, v in got.items()}, {2: 2, 4: 2})
        self.assertAlmostEqual(got[2][0], 1 / 4)
        self.assertAlmostEqual(got[4][0], 2 / 5)

    def test_measured_saving_is_below_the_share_and_grows_with_requests_skipped(self):
        res = vs.score()
        for regime, want in {"static": 0.54, "continuous": 0.60}.items():
            r = res["regimes"][regime]
            self.assertAlmostEqual(r["skip_one"]["mean"], want, places=2)
            self.assertEqual(r["skip_one"]["mean"], r["skip_k"][1])
            ks = [r["skip_k"][k] for k in range(1, vs.N + 1)]
            self.assertEqual(ks, sorted(ks))
            self.assertAlmostEqual(ks[-1], 1.0)

    def test_methodology_quotes_the_report_and_the_report_is_current(self):
        self.assertEqual(vs.main(["--check"]), 0)
        r = vs.score()["regimes"]
        lo, hi = min(x["skip_one"]["range"][0] for x in r.values()), max(x["skip_one"]["range"][1] for x in r.values())
        text = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
        self.assertIn(f"saved {r['static']['skip_one']['mean']:.0%} to {r['continuous']['skip_one']['mean']:.0%} of its share", text)
        self.assertIn(f"{lo:.0%} to {hi:.0%} across groups", text)


class AllocationScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = vs.score()

    def rule(self, regime, key):
        return self.res["regimes"][regime]["rules"][key]

    def test_token_baseline_reproduces_upstream_row(self):
        for regime, want in UPSTREAM_TOKEN_BASELINE.items():
            self.assertEqual(round(self.rule(regime, "token_baseline")["share_error"], 3), want)

    def test_local_batch8_split_within_ceiling_and_beats_token_rule(self):
        for regime, ceiling in CEILING_B8.items():
            local = self.rule(regime, "local_b8")["share_error"]
            self.assertLessEqual(local, ceiling, regime)
            self.assertLess(local, self.rule(regime, "token_baseline")["share_error"], regime)

    def test_output_is_json_serialisable_and_names_the_commit(self):
        self.assertEqual(json.loads(json.dumps(self.res))["commit"], vs.COMMIT)


if __name__ == "__main__":
    unittest.main()
