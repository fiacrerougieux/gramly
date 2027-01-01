"""Same model on two GPUs: ranking, shared error, and what it would change for the router."""
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import router  # noqa: E402
from scripts import routing_study  # noqa: E402
from scripts import validate_pairs as vp  # noqa: E402


def reading(gpu, load, measured, estimate, model="m"):
    return vp.Reading(model, ("chat",), gpu, load, measured, estimate)


class Pairs(unittest.TestCase):
    def test_only_compares_one_model_on_two_gpus(self):
        rows = [reading("a", 16, 2, 2), reading("a", 32, 1, 2), reading("b", 16, 1, 1), reading("b", 16, 1, 1, model="n")]
        self.assertEqual(len(vp.pairs(rows, True)), 1)
        self.assertEqual(len(vp.pairs(rows, False)), 1)

    def test_equal_estimates_are_not_a_ranking(self):
        self.assertEqual(vp.pairs([reading("a", 1, 2, 3), reading("b", 1, 1, 3)], True), [])

    def test_a_reversed_reading_counts_as_wrong(self):
        right, wrong = (vp.pairs([reading("a", 1, m, 2), reading("b", 1, 1.5, 1)], True)[0].right for m in (2, 1))
        self.assertEqual((right, wrong), (True, False))

    def test_shared_error_is_one_when_both_sides_miss_alike_and_negative_when_opposite(self):
        def pair(x, y):
            return vp.Pair("m", 1, 1, (x, y))
        self.assertAlmostEqual(vp.shared([pair(1, 1), pair(-1, -1)]), 1)
        self.assertAlmostEqual(vp.shared([pair(1, -1), pair(-1, 1)]), -1)

    def test_ranking_is_better_at_the_same_load_in_every_set(self):
        t = vp.tests()
        for name in ("dense", "moe", "ix"):
            same, other = t[f"{name}_same"], t[f"{name}_other"]
            self.assertGreater(same["right"] / same["n"], 0.75)
            self.assertLess(other["right"] / other["n"], 0.65)
            self.assertGreater(same["shared"], other["shared"])


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = routing_study.inputs()[0]
        cls.real = vp.choices(cls.groups)

    def test_three_models_list_one_host_only(self):
        one = {m for m in self.groups if m not in self.real}
        self.assertEqual(one, {m for m, s in self.groups.items() if router.confidence_tie_set(s)["one_host"]})
        self.assertEqual(len(one), 3)
        page = (ROOT / "docs/research.html").read_text(encoding="utf-8")
        self.assertIn("For three of them only one host was listed", page)

    def test_cancelling_all_energy_error_gives_no_pick_without_locations(self):
        self.assertEqual(vp.replay(self.real, 1.0, False), (0, 0))

    def test_known_locations_and_more_sharing_never_reduce_the_picks(self):
        counts = [vp.replay(self.real, share, True) for share in (0, 0.5, 1)]
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1][0], counts[-1][1])

    def test_score_matches_the_router_when_nothing_is_shared(self):
        a, b = self.real["google/gemma-3-12b-it"][:2]
        a, b = (replace(s, intensity_low=100, intensity_mid=100, intensity_high=100, pue_low=1.1, pue=1.1, pue_high=1.1,
                        **{f"carbon_g_{q}": getattr(s, f"it_wh_{q}") * 0.11 for q in ("low", "mid", "high")}) for s in (a, b))
        self.assertTrue(math.isclose(vp.score(a, b, 0, False), router.paired_prob_lower(a, b), rel_tol=1e-9))


class OneHost(unittest.TestCase):
    def test_table_says_there_is_nothing_to_choose(self):
        scores = routing_study.inputs()[0]["meta-llama/llama-4-scout"]
        text = router.format_table(scores)
        self.assertIn("Only one host serves this model here (DeepInfra, 3 listings", text)
        self.assertNotIn("Abstention:", text)

    def test_one_host_in_two_places_is_still_a_choice(self):
        scores = routing_study.inputs()[0]["meta-llama/llama-4-scout"]
        moved = replace(scores[1], intensity_mid=scores[1].intensity_mid * 2)
        self.assertFalse(router.confidence_tie_set([scores[0], moved])["one_host"])


class Report(unittest.TestCase):
    def test_checked_in_report_is_current(self):
        self.assertEqual(vp.main(["--check"]), 0)
