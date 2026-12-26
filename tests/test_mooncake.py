"""External check: prefix-cache reuse on the pinned Mooncake traces, replayed offline."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import replay_mooncake as rm  # noqa: E402
import stay_or_switch as sos  # noqa: E402

# reports/Comparable repositories and validation experiments.md, section 3.
PUBLISHED = {
    "conversation": {"requests": 12031, (None, "shared"): 37.34, (None, "split"): 27.59,
                     (60, "shared"): 10.53, (60, "split"): 7.47},
    "toolagent": {"requests": 23608, (None, "shared"): 57.03, (None, "split"): 50.92,
                  (60, "shared"): 39.49, (60, "split"): 37.21},
}


class MooncakeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = rm.run(lifetimes=(None, 60))

    def test_vendored_traces_match_pinned_upstream_bytes(self):
        for name in rm.TRACES:
            self.assertTrue(rm.load_trace(name))  # raises on a hash mismatch

    def test_replay_recovers_published_table(self):
        for name, want in PUBLISHED.items():
            t = self.res["traces"][name]
            self.assertEqual(t["requests"], want["requests"])
            by_life = {r["lifetime_s"]: r for r in t["by_lifetime"]}
            for key, pct in want.items():
                if key == "requests":
                    continue
                life, pol = key
                self.assertEqual(round(by_life[life][pol], 2), pct, (name, key))

    def test_reuse_falls_when_cache_is_split_or_expires(self):
        for t in self.res["traces"].values():
            by_life = {r["lifetime_s"]: r for r in t["by_lifetime"]}
            for r in by_life.values():
                self.assertGreater(r["shared"], r["split"])
            self.assertGreater(by_life[None]["shared"], by_life[60]["shared"])

    def test_toy_trace_semantics(self):
        reqs = [
            {"timestamp": 0, "input_length": 1100, "hash_ids": [1, 2, 3]},      # 2 full blocks + partial
            {"timestamp": 1000, "input_length": 1536, "hash_ids": [1, 2, 9]},   # reuses 1, 2
            {"timestamp": 90000, "input_length": 1024, "hash_ids": [1, 2]},     # 89 s later
        ]
        total = 1100 + 1536 + 1024
        self.assertEqual(rm.replay(reqs, 1, None)["reused_tokens"], 2 * 512 + 2 * 512)
        self.assertEqual(rm.replay(reqs, 1, 60)["reused_tokens"], 2 * 512)   # third has expired
        self.assertEqual(rm.replay(reqs, 2, None)["reused_tokens"], 2 * 512)  # 1st and 3rd share a cache
        self.assertAlmostEqual(rm.replay(reqs, 1, None)["reused_pct"], 100 * 2048 / total)


class StayOrSwitch(unittest.TestCase):
    """The router's per-request cold-switch charge against trace-measured reuse after a switch."""

    @classmethod
    def setUpClass(cls):
        cls.res = sos.run(lifetimes=(None, 10))

    def _row(self, trace, life):
        return {r["lifetime_s"]: r for r in self.res["traces"][trace]["by_lifetime"]}[life]

    def test_offline_and_reproducible_counts(self):
        self.assertEqual(self.res["n_models"], 17)
        self.assertEqual(self.res["snapshot_checked"], "2026-12-05")
        for trace in ("conversation", "toolagent"):
            self.assertEqual(self._row(trace, None)["pairs"], 97)
            self.assertEqual(self._row(trace, None)["contested"], 69)
        self.assertEqual(self._row("toolagent", None)["router_stay_contested"], 15)
        self.assertEqual(self._row("toolagent", 10)["router_stay_contested"], 10)
        self.assertEqual(self._row("toolagent", 10)["trace_stay_contested"], 1)
        self.assertEqual(self._row("conversation", 10)["router_stay_contested"], 0)

    def test_router_assumption_keeps_more_sessions_than_trace_reuse(self):
        for trace in ("conversation", "toolagent"):
            for life in (None, 10):
                r = self._row(trace, life)
                self.assertGreaterEqual(r["router_stay_contested"], r["trace_stay_contested"], (trace, life))

    def test_ties_on_carbon_stay(self):
        class S:
            def __init__(self, tag, g):
                self.tag, self.carbon_g_high, self.carbon_g_mid, self.carbon_g_low = tag, g, g, g
        self.assertEqual(sos._choose(S("inc", 1.0), [S("a", 1.0), S("b", 2.0)], "high"), ("inc", True))
        self.assertEqual(sos._choose(S("inc", 1.0), [S("a", 0.9)], "high"), ("a", False))


if __name__ == "__main__":
    unittest.main()
