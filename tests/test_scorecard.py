"""Offline tests for the disclosure scorecard and its monthly watch. Run: python3 -m unittest test_scorecard -v"""
import datetime as dt
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from scripts import scorecard as sc
from scripts import watch_disclosure as wd

HERE = Path(__file__).resolve().parents[1]
DISC = json.loads((HERE / "data" / "disclosure.json").read_text())
SCORE = json.loads((HERE / "data" / "scorecard.json").read_text())


class DisclosureDataTests(unittest.TestCase):
    def test_every_grade_is_sourced_and_dated(self):
        for name, e in DISC["providers"].items():
            self.assertIn(e["role"], ("maker", "host"), name)
            for crit in sc.CRITERIA:
                with self.subTest(provider=name, criterion=crit):
                    g = e["grades"][crit]
                    self.assertTrue(g["g"] == "na" or g["g"] in (0, 1, 2, 3))
                    checked = dt.date.fromisoformat(g["checked"])
                    self.assertLessEqual(checked, dt.date.fromisoformat(DISC["_meta"]["as_of"]))
                    if g["g"] == 0:
                        self.assertTrue(g.get("note"), "explain why a check earned no points")
                    if "Not confirmed:" in g.get("note", ""):
                        self.assertIn("recheck_failed", g)
                    if g.get("recheck_failed"):
                        failed = dt.date.fromisoformat(g["recheck_failed"])
                        self.assertLess(checked, failed)
                        self.assertLessEqual(failed, dt.date.fromisoformat(DISC["_meta"]["as_of"]))
                        self.assertTrue(g.get("note"))
                    if g["g"] not in (0, "na"):
                        self.assertTrue(g.get("src", "").startswith("http"), "a non-zero grade needs a source")
                        self.assertTrue(g.get("quote"), "a non-zero grade needs the sentence that earns it")

    def test_pages_checked_for_zero_grades_are_traceable_and_watched(self):
        watched = wd.watched_urls(DISC)
        rows = {r["name"]: r["grades"] for r in SCORE["rows"]}
        for name, company in DISC["providers"].items():
            reviewed = set()
            for review in company.get("reviews", []):
                for url in review["sources"].values():
                    self.assertIn(name, watched[url])
                for key in review["criteria"]:
                    item = rows[name][key]
                    self.assertNotIn(key, reviewed)
                    reviewed.add(key)
                    self.assertEqual(item["g"], 0)
                    self.assertFalse(item.get("src") or item.get("quote"))
                    self.assertEqual(item["reviewed"], review["sources"])
                    self.assertEqual(item.get("unreadable"), review.get("unreadable"))
                    if "unreadable" in review:
                        self.assertTrue(item["recheck_failed"])
                        self.assertIn(name, watched[item["unreadable"]])
            self.assertEqual(reviewed, {k for k, g in rows[name].items() if g.get("reviewed")})

    def test_reject_ambiguous_or_incomplete_review_before_copying_links(self):
        page = "https://example.org/review"
        valid = {"criteria": ["pue"], "sources": {"Report": page}}
        for changed in ({"criteria": []}, {"sources": {}}, {"sources": {"": page}},
                        {"sources": {"Report": "file:///local"}}, {"sources": {"Report": None}},
                        {"criteria": ["pue", "pue"]}, {"criteria": ["pue", "location"]},
                        {"criteria": ["missing"]}, {"unreadable": page},
                        {"unreadable": "https://example.org/unavailable"}):
            with self.subTest(changed):
                grades = {"pue": {"g": 0}, "location": {"g": 2}}
                with self.assertRaises(ValueError):
                    sc._attach_review("Test", grades, {**valid, **changed})
                self.assertNotIn("reviewed", grades["pue"])
        sc._attach_review("Test", grades, valid)
        with self.assertRaises(ValueError):
            sc._attach_review("Test", grades, valid)

    def test_makers_name_a_main_model_and_source_their_others(self):
        model_criteria = {"model_size", "per_request_energy", "training"}
        for name, e in DISC["providers"].items():
            if e["role"] == "host":
                self.assertNotIn("main_model", e)
                self.assertNotIn("other_models", e)
                continue
            names = [e["main_model"]["name"], *(m["name"] for m in e["other_models"])]
            self.assertEqual(len(names), len(set(names)), name)
            self.assertTrue(e["main_model"]["basis"], name)
            for m in e["other_models"]:
                with self.subTest(maker=name, model=m["name"]):
                    self.assertLessEqual(m["released"], DISC["_meta"]["as_of"][:7])
                    self.assertEqual(set(m["grades"]), model_criteria)
                    for g in m["grades"].values():
                        self.assertIn(g["g"], (0, 1, 2, 3))
                        dt.date.fromisoformat(g["checked"])
                        self.assertTrue(g.get("note") if g["g"] == 0 else g["src"].startswith("http") and g["quote"])

    def test_no_grade_rests_on_openrouter(self):
        for name, e in DISC["providers"].items():
            for crit, g in wd.all_grades(e):
                self.assertNotIn("openrouter.ai", g.get("src", ""), f"{name} {crit}")

    def test_hosts_do_not_grade_model_size(self):
        for name, e in DISC["providers"].items():
            if e["role"] == "host":
                self.assertEqual(e["grades"]["model_size"]["g"], "na", name)

    def test_training_is_maker_only_and_noted(self):
        for name, e in DISC["providers"].items():
            g = e["grades"]["training"]
            if e["role"] == "host":
                self.assertEqual(g["g"], "na", name)
            else:
                self.assertIsInstance(g["g"], int, name)
                self.assertTrue(g.get("note"), f"{name}: a training grade needs a note on what was checked")

    def test_zone_keys_resolve(self):
        import token_carbon as tc
        for name, e in DISC["providers"].items():
            key = e.get("zones_key", name)
            if e["grades"]["location"]["g"] not in (0, "na"):
                self.assertIn(key, tc.PROVIDER_ZONES, f"{name}: zones_key {key!r} not in provider_zones.json")

    def test_outputs_are_current(self):
        self.assertEqual(sc.main(["--check"]), 0)


class ScorecardMathTests(unittest.TestCase):
    def test_weighting_and_maker_cap_with_partial_rubrics(self):
        grades = {"location": 2, "hardware": 1, "model_size": 0, "per_request_energy": 2}
        self.assertEqual(sc.grade_totals("maker", grades), (18, 42, False))
        self.assertEqual(sc.grade_totals("maker", {**grades, "per_request_energy": 3}), (22, 42, True))
        self.assertEqual(sc.grade_totals("maker", {**grades, "model_size": 2}), (26, 42, True))
        self.assertEqual(sc.grade_totals("host", {**grades, "model_size": "na"}), (18, 30, True))

    def test_malformed_or_inapplicable_grades_are_not_silently_counted(self):
        for role, key, grade in (("host", "training", 1), ("maker", "model_size", "na"),
                                 ("maker", "pue", True), ("maker", "pue", 4), ("host", "location", None),
                                 ("reseller", "pue", 1)):
            with self.subTest(role=role, key=key, grade=grade), self.assertRaises(ValueError):
                sc.grade_totals(role, {key: grade})

    def test_disclosure_never_widens_the_location_spread(self):
        """Name-only uses the worldwide mix; disclosing a location can only narrow the grid range."""
        for r in SCORE["rows"]:
            with self.subTest(provider=r["name"]):
                b = r["bars"]
                self.assertLessEqual(len(b["full"]["zones"]), len(b["name_only"]["zones"]))
                self.assertEqual(len(b["full"]["zones"]), 1)
                self.assertEqual(b["full"]["pue"][0], b["full"]["pue"][2])

    def test_no_disclosure_equals_name_only(self):
        for r in SCORE["rows"]:
            g = {c: r["grades"][c].get("g") for c in ("location", "pue", "hardware")}
            if all(v in (0, None) for v in g.values()):
                self.assertEqual(r["bars"]["today"], r["bars"]["name_only"], r["name"])

    def test_counts(self):
        for r in SCORE["rows"]:
            self.assertLessEqual(r["published"], r["applicable"])
            self.assertLessEqual(r["points"], r["max_points"])


class WatchTests(unittest.TestCase):
    DISC = {"providers": {"Acme": {"grades": {"pue": {"g": 1, "src": "https://acme.test/sus", "checked": "2026-12-01"}},
                                   "watch": ["https://acme.test/news"]}}}

    @staticmethod
    def fetcher(pages):
        def f(url):
            body = pages.get(url)
            return (200, "text/html", body.encode()) if body is not None else (404, "", b"")
        return f

    def test_baseline_then_relevant_change(self):
        v1 = {"https://acme.test/sus": "<p>Our fleet PUE was 1.20 in 2025.</p><nav>Menu energy</nav>",
              "https://acme.test/news": "<p>Hello world, welcome to our news page.</p>"}
        state, ev = wd.check_pages(self.DISC, {}, self.fetcher(v1))
        self.assertEqual({e["kind"] for e in ev}, {"new"})
        v2 = dict(v1, **{"https://acme.test/sus": "<p>Our fleet PUE was 1.20 in 2025.</p>"
                                                    "<p>Each prompt used 0.3 Wh of energy on average.</p>"})
        _, ev2 = wd.check_pages(self.DISC, {"pages": state}, self.fetcher(v2))
        changed = [e for e in ev2 if e["kind"] == "changed"]
        self.assertEqual(len(changed), 1)
        self.assertIn("0.3 Wh", changed[0]["added"][0])

    def test_irrelevant_change_and_navigation_are_ignored(self):
        v1 = {"https://acme.test/sus": "<p>Our fleet PUE was 1.20 in 2025.</p>",
              "https://acme.test/news": "<p>Hello world, welcome to our news page.</p>"}
        state, _ = wd.check_pages(self.DISC, {}, self.fetcher(v1))
        v2 = dict(v1, **{"https://acme.test/news": "<p>Totally new marketing copy about our team.</p>",
                         "https://acme.test/sus": "<nav>Energy menu</nav><p>Our fleet PUE was 1.20 in 2025.</p>"})
        _, ev = wd.check_pages(self.DISC, {"pages": state}, self.fetcher(v2))
        self.assertEqual([e for e in ev if e["kind"] == "changed"], [])

    def test_oversized_file_is_reported_and_never_part_hashed(self):
        class Reply(io.BytesIO):
            status, headers = 200, {"Content-Type": "application/pdf"}

        with mock.patch.object(wd, "MAX_BYTES", 10):
            for size, want in ((10, 200), (11, 413)):
                with mock.patch.object(wd.urllib.request, "urlopen", return_value=Reply(b"x" * size)):
                    status, _, raw = wd.fetch("https://acme.test/big.pdf")
                self.assertEqual((status, len(raw)), (want, size if want == 200 else 0))
        old = {"https://acme.test/sus": {"mode": "file", "hash": "abc"}}
        new, ev = wd.check_pages(self.DISC, {"pages": old}, lambda _: (413, "", b""))
        self.assertEqual(new, old)
        self.assertEqual({e["status"] for e in ev}, {413})

    def test_changed_pdf_is_compared_by_whole_file(self):
        def pdf(tail):
            return lambda _: (200, "application/pdf", b"%PDF-" + b"0" * 9_000_000 + tail)
        state, _ = wd.check_pages(self.DISC, {}, pdf(b"old"))
        _, ev = wd.check_pages(self.DISC, {"pages": state}, pdf(b"new"))
        self.assertEqual({e["kind"] for e in ev}, {"changed"})

    def test_unreachable_keeps_last_state(self):
        v1 = {"https://acme.test/sus": "<p>Our fleet PUE was 1.20 in 2025.</p>",
              "https://acme.test/news": "<p>News.</p>"}
        state, _ = wd.check_pages(self.DISC, {}, self.fetcher(v1))
        new, ev = wd.check_pages(self.DISC, {"pages": state}, self.fetcher({}))
        self.assertEqual(new["https://acme.test/sus"], state["https://acme.test/sus"])
        self.assertTrue(all(e["kind"] == "unreachable" for e in ev))

    def test_other_models_are_watched_and_go_stale(self):
        old = {"g": 2, "src": "https://acme.test/old-card", "checked": "2026-01-01"}
        disc = {"providers": {"Acme": {"grades": {}, "other_models": [{"name": "Acme 1", "grades": {"model_size": old}}]}}}
        self.assertEqual(wd.watched_urls(disc), {"https://acme.test/old-card": ["Acme"]})
        self.assertEqual(wd.check_stale(disc, dt.date(2026, 12, 1), 180)[0]["criterion"], "Acme 1: model_size")

    def test_openrouter_change(self):
        rows = json.dumps({"data": [{"name": "Acme", "datacenters": ["US", "SG"]}]})
        f = lambda url: (200, "application/json", rows.encode())  # noqa: E731
        cur, ev = wd.check_openrouter(self.DISC, {"openrouter": {"Acme": ["US"]}}, f)
        self.assertEqual(cur["Acme"], ["SG", "US"])
        self.assertEqual(ev[0]["kind"], "openrouter")

    def test_openrouter_tracks_provider_keys_without_losing_missing_baselines(self):
        disc = {"providers": {"Acme (Cloud)": {"zones_key": "Acme"}, "Other": {}}}
        state = {"openrouter": {"Acme (Cloud)": ["US"], "Other": ["SG"]}}
        rows = [{"name": "ACME", "datacenters": ["AU"]}, {"name": "Other"}]
        cur, ev = wd.check_openrouter(disc, state, lambda _: (200, "", json.dumps({"data": rows})))
        self.assertEqual(cur, {"Acme (Cloud)": ["AU"], "Other": ["SG"]})
        self.assertEqual(ev, [{"kind": "openrouter", "providers": ["Acme (Cloud)"],
                               "before": ["US"], "after": ["AU"]}])
        for data in [None, [], {}, {"data": []}, {"data": [1]},
                     {"data": [{"name": "Acme", "datacenters": "US"}]}]:
            with self.subTest(data=data):
                cur, ev = wd.check_openrouter(disc, state, lambda _: (200, "", json.dumps(data)))
                self.assertEqual(cur, state["openrouter"])
                self.assertEqual(ev[0]["kind"], "unreachable")

    def test_failed_recheck_needs_review_even_before_staleness_limit(self):
        grade = {"g": 0, "checked": "2026-12-20", "recheck_failed": "2026-12-24"}
        disc = {"providers": {"Acme": {"grades": {"pue": grade}}}}
        today = dt.date(2026, 12, 25)
        events = wd.check_stale(disc, today, 180)
        self.assertEqual([e["kind"] for e in events], ["incomplete"])
        report = wd.render(events, today)
        self.assertIn("last checked 2026-12-20, unreadable on 2026-12-24", report)
        self.assertNotIn("No disclosure-relevant changes", report)
        grade.pop("recheck_failed")
        self.assertEqual(wd.check_stale(disc, today, 180), [])

    def test_stale(self):
        ev = wd.check_stale(self.DISC, dt.date(2027, 12, 1), 180)
        self.assertEqual(ev[0]["criterion"], "pue")


if __name__ == "__main__":
    unittest.main()
