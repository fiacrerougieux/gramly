"""Ranking check: what one wrong grade, one criterion or another formula does to the disclosure ranks."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import validate_rankings as vr  # noqa: E402

COMPANIES = json.loads(vr.INDEX.read_text(encoding="utf-8"))["companies"]


def small(grades, keys=("location", "pue")):
    return vr.Group([chr(65 + i) for i in range(len(grades))], list(keys), grades)


class Ranks(unittest.TestCase):
    def test_ranks_match_the_published_index(self):
        for role, _ in vr.ROLES:
            g = vr.group(COMPANIES, role)
            ranks = dict(zip(g.names, vr.place(vr.points(g.grades, g.weights))))
            self.assertEqual(ranks, {c["name"]: c["rank"] for c in COMPANIES if c["role"] == role})

    def test_hosts_are_not_scored_on_maker_criteria(self):
        keys = vr.group(COMPANIES, "host").keys
        self.assertNotIn("model_size", keys)
        self.assertNotIn("training", keys)

    def test_ties_share_a_rank_and_a_lead(self):
        ranks = vr.place([5, 9, 9, 1])
        self.assertEqual(ranks, [3, 1, 1, 4])
        self.assertEqual(vr.leaders(["a", "b", "c", "d"], ranks), ("b", "c"))


class Slips(unittest.TestCase):
    def test_every_step_that_stays_on_the_scale_is_tried(self):
        found = vr.slips(small([[3, 0], [1, 1]]))
        # 3 and 0 can move one way only, 1 can move both ways.
        self.assertEqual(sum(s.name == "A" for s in found), 2)
        self.assertEqual(sum(s.name == "B" for s in found), 4)

    def test_an_averaged_grade_stops_at_the_ends_of_the_scale(self):
        g = small([[2.78, 0], [3, 0]])
        up = next(s for s in vr.slips(g) if s.name == "A" and s.key == "location" and s.after < s.before)
        self.assertEqual(up.leaders, ("A", "B"))

    def test_a_heavy_grade_can_change_the_lead_and_a_light_one_cannot(self):
        found = vr.slips(small([[2, 0], [1, 1]]))
        changed = {(s.name, s.key) for s in found if s.leaders != ("A",)}
        self.assertEqual(changed, {("A", "location"), ("B", "location")})

    def test_original_grades_are_left_alone(self):
        g = small([[2, 0], [1, 1]])
        vr.slips(g)
        self.assertEqual(g.grades, [[2, 0], [1, 1]])


class Criteria(unittest.TestCase):
    def test_shares_add_to_one_and_a_constant_criterion_has_none(self):
        shares = vr.spread_shares(small([[3, 1], [1, 1], [0, 1]]))
        self.assertAlmostEqual(sum(shares.values()), 1)
        self.assertEqual(shares["pue"], 0)
        for role, _ in vr.ROLES:
            self.assertAlmostEqual(sum(vr.spread_shares(vr.group(COMPANIES, role)).values()), 1)

    def test_dropping_a_criterion_ranks_on_the_rest(self):
        self.assertEqual(vr.without(small([[3, 0], [0, 3]]), "location"), [2, 1])

    def test_geometric_mean_rewards_even_disclosure(self):
        g = small([[3, 0], [2, 2]], ("location", "per_request_energy"))
        self.assertEqual(vr.geometric(g), [2, 1])
        # Equal points, but the even one leads.
        g = small([[2, 0], [1, 1]], ("location", "per_request_energy"))
        self.assertEqual(vr.place(vr.points(g.grades, g.weights)), [1, 1])
        self.assertEqual(vr.geometric(g), [2, 1])


class Page(unittest.TestCase):
    def test_note_follows_the_grades(self):
        def company(name, role, location):
            grades = {k: 0 for k in vr.CRITERIA_WEIGHTS} | {"location": location}
            na = ("model_size", "training") if role == "host" else ()
            return {"name": name, "role": role, "scored": grades,
                    "grades": {k: {"g": "na" if k in na else v} for k, v in grades.items()}}
        firm = [company("Far", "host", 3), company("Behind", "host", 0),
                company("Near", "maker", 1), company("Close", "maker", 0)]
        note = vr.page_note(firm)
        self.assertIn("Among hosts, Far always came first.", note)
        self.assertRegex(note, r"Among makers, \d+ of \d+ such changes alter who comes first")

    def test_rankings_page_carries_the_note(self):
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        self.assertIn(vr.page_note(COMPANIES), page)
        self.assertNotIn("@MISREAD@", page)


class Report(unittest.TestCase):
    def test_checked_in_report_is_current(self):
        self.assertEqual(vr.main(["--check"]), 0)

    def test_check_fails_on_a_stale_or_missing_report_and_write_fixes_it(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vr, "REPORT", Path(tmp) / "r.md"):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(vr.main(["--check"]), 1)
            self.assertIn("stale", err.getvalue())
            self.assertEqual(vr.main(["--write"]), 0)
            self.assertEqual(vr.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
