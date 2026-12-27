"""Usage-weighted maker scores and the weekly check for models we have not graded."""
from __future__ import annotations

import contextlib
import copy
import datetime as dt
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import disclosure
from scripts import build_disclosure_index as bdi
from scripts import refresh_model_usage as usage

ROOT = Path(__file__).resolve().parents[1]


def model(name: str, size: int, slug: str | None = None) -> dict:
    grades = {"model_size": {"g": size}, "per_request_energy": {"g": 0}, "training": {"g": 0}}
    return {"name": name, "grades": grades, **({"openrouter": slug} if slug else {})}


def maker(used: list[tuple[str, int]], main_size: int = 0) -> dict:
    grades = {c: {"g": 0} for c in disclosure.CRITERIA_WEIGHTS} | {"model_size": {"g": main_size}}
    return {"role": "maker", "grades": grades, "main_model": {"name": "Big", "openrouter": "z-ai/big"},
            "other_models": [model("Small", 3, "z-ai/small")],
            "usage": {"models": [{"name": n, "tokens": t} for n, t in used]}}


def raw(rows: list[tuple[str, str, int]]) -> dict:
    return {"meta": {"start_date": "2026-11-27", "end_date": "2026-12-26", "as_of": "2026-12-27"},
            "data": [{"date": d, "model_permaslug": s, "total_tokens": str(t)} for d, s, t in rows]}


def daily(slug: str, tokens: int, days: int = 6) -> list[tuple[str, str, int]]:
    return [(f"2026-12-{day:02d}", slug, tokens) for day in range(1, days + 1)]


class WeightedGrades(unittest.TestCase):
    def test_size_is_averaged_by_tokens_and_energy_is_not(self):
        company = maker([("Small", 300), ("Big", 100)])
        company["grades"]["per_request_energy"]["g"] = 2
        grades = disclosure.company_grades(company)
        self.assertEqual(grades["model_size"], 2.25)
        self.assertEqual(grades["per_request_energy"], 2)
        points, possible, estimable = disclosure.grade_totals("maker", grades)
        self.assertEqual((points, possible, estimable), (17, 54, True))
        self.assertIs(type(points), int)

    def test_an_average_below_two_keeps_the_tier_cap(self):
        grades = disclosure.company_grades(maker([("Small", 10), ("Big", 90)]))
        self.assertEqual(grades["model_size"], 0.3)
        self.assertEqual(disclosure.grade_totals("maker", grades), (1.2, 54, False))

    def test_ungraded_models_are_left_out_not_counted_as_zero(self):
        company = maker([("Small", 60), ("z-ai/new", 40)])
        self.assertEqual(disclosure.company_grades(company)["model_size"], 3)
        self.assertEqual(bdi._ungraded(company), [{"name": "z-ai/new", "share": 0.4}])

    def test_main_model_stands_in_when_too_little_is_graded(self):
        for used in ([], [("Small", 40), ("z-ai/new", 60)]):
            company = maker(used, main_size=1)
            self.assertEqual(disclosure.usage_mix(company), [])
            self.assertEqual(disclosure.company_grades(company)["model_size"], 1)

    def test_fractions_are_only_accepted_for_averaged_maker_grades(self):
        good = {c: 0 for c in disclosure.CRITERIA_WEIGHTS}
        disclosure.grade_totals("maker", good | {"model_size": 1.5})
        for role, change in (("maker", {"location": 1.5}), ("maker", {"model_size": 3.5}),
                             ("host", {"location": 1.5, "model_size": "na", "training": "na"})):
            with self.assertRaises(ValueError):
                disclosure.grade_totals(role, good | change)

    def test_grade_level_never_calls_partial_evidence_none(self):
        self.assertEqual([disclosure.grade_level(g) for g in (0, 0.3, 1, 2.78, 3)], [0, 1, 1, 2, 3])

    def test_equal_averages_share_a_rank(self):
        ranks = bdi.rank_ranges([[0.29, 1], [0.29, 1], [0, 1]], [4, 1])
        self.assertEqual([r[0] for r in ranks], [1, 1, 3])

    def test_history_separates_a_change_in_use_from_a_change_in_grade(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        moved = copy.deepcopy(index)
        google = next(c for c in moved["companies"] if c["name"] == "Google (Gemini)")
        google["scored"]["model_size"] = 1.5
        diff = bdi.diff_snapshots(bdi.snapshot_from_index(index), bdi.snapshot_from_index(moved))
        text = "\n".join(bdi.format_diff_markdown(diff))
        self.assertIn("averaged over the models in use: model_size 1.5", text)
        self.assertNotIn("model_size 0 ->", text)


class RefreshUsage(unittest.TestCase):
    def providers(self) -> dict:
        return {"Z.AI": {k: v for k, v in maker([]).items() if k != "usage"}}

    def test_variants_and_dated_releases_count_as_one_model(self):
        rows = raw(daily("z-ai/small-20261001:free", 10) + daily("z-ai/small", 20) + daily("z-ai/big", 1))
        mix = usage.model_mix(rows["data"], self.providers())["Z.AI"]
        self.assertEqual(mix["models"], [{"name": "Small", "tokens": 180}])
        self.assertEqual((mix["days"], mix["covered"]), (6, 0.968))

    def test_a_discount_for_sharing_data_is_not_another_model(self):
        for slug in ("meta/muse-spark-1.3-contributor-20260902", "meta/muse-spark-1.3-20260902:batch"):
            self.assertEqual(usage.base_slug(slug), "meta/muse-spark-1.3")

    def test_mix_stops_at_five_models(self):
        rows = [r for i in range(9) for r in daily(f"z-ai/m{i}", 10)]
        mix = usage.model_mix(raw(rows)["data"], self.providers())["Z.AI"]
        self.assertEqual(len(mix["models"]), usage.MOST_MODELS)

    def test_rare_makers_other_and_decision_models_are_ignored(self):
        providers = self.providers() | {"Perplexity": maker([])}
        rows = raw(daily("z-ai/small", 10, days=usage.MIN_DAYS - 1) + daily("other", 99)
                   + daily("unknown/model", 5) + daily("perplexity/pplx-decider-v1.3", 50))
        self.assertEqual(usage.model_mix(rows["data"], providers), {})

    def test_a_maker_that_leaves_the_rankings_loses_its_old_mix(self):
        disc = {"_meta": {}, "providers": {"Z.AI": maker([("Small", 5)])}}
        usage.apply_mix(disc, raw(daily("other", 9)))
        self.assertNotIn("usage", disc["providers"]["Z.AI"])
        self.assertIn("CC BY 4.0", disc["_meta"]["usage"]["license"])
        self.assertEqual(disc["_meta"]["usage"]["end"], "2026-12-26")

    def test_report_names_popular_and_new_models_that_need_a_grade(self):
        disc = {"_meta": {}, "providers": {"Z.AI": maker([("Small", 60), ("z-ai/new", 40)])}}
        def item(slug, day, out=("text",)):
            when = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp()
            return {"id": slug, "name": f"Z.AI: {slug[5:]}", "created": when,
                    "architecture": {"output_modalities": list(out)}}
        catalogue = [item("z-ai/fresh", "2026-12-20"), item("z-ai/fresh:free", "2026-12-20"),
                     item("z-ai/old", "2026-10-01"), item("z-ai/small", "2026-12-20"),
                     item("z-ai/image", "2026-12-20", ("image", "text")), item("nobody/x", "2026-12-20")]
        fresh = usage.new_models(catalogue, disc, dt.date(2026, 12, 28))
        self.assertEqual(fresh, [("2026-12-20", "Z.AI", "fresh")])
        report = usage.render(disc, fresh, [])
        self.assertIn("- **Z.AI**: z-ai/new, 40% of the models counted", report)
        self.assertIn("- 2026-12-20 **Z.AI**: fresh", report)
        self.assertEqual(usage.render(disc | {"providers": {}}, [], []).count("None."), 2)

    def run_main(self, key, ranks, catalogue):
        with tempfile.TemporaryDirectory() as tmp:
            path, report = Path(tmp) / "d.json", Path(tmp) / "r.md"
            path.write_text(usage.DISCLOSURE.read_text(encoding="utf-8"), encoding="utf-8")
            with (mock.patch.object(usage, "DISCLOSURE", path),
                  mock.patch.object(usage.tc, "secret", return_value=key),
                  mock.patch.object(usage, "fetch_rankings_daily", side_effect=ranks),
                  mock.patch.object(usage, "fetch_catalogue", side_effect=catalogue)):
                code = usage.main(["--update", "--report", str(report)])
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    usage.main([])
            return code, report.read_text(encoding="utf-8"), json.loads(path.read_text(encoding="utf-8")), out.getvalue()

    def test_a_missing_or_refused_key_fails_and_keeps_the_last_usage(self):
        before = json.loads(usage.DISCLOSURE.read_text(encoding="utf-8"))
        refused = urllib.error.HTTPError("u", 401, "no", {}, None)
        for key, ranks, reason in ((None, None, "OPENROUTER_API_KEY is not set"), ("k", refused, "HTTPError 401")):
            code, report, after, _ = self.run_main(key, ranks, [[], []])
            self.assertEqual(code, 1)
            self.assertIn(reason, report)
            self.assertEqual(after, before)

    def test_update_slides_the_window_and_changes_no_grade(self):
        before = json.loads(usage.DISCLOSURE.read_text(encoding="utf-8"))
        code, _, after, printed = self.run_main("k", [raw(daily("z-ai/glm-5.3", 9))] * 2, [[], []])
        self.assertEqual(code, 0)
        self.assertIn("# Models to grade", printed)
        self.assertEqual([m["name"] for m in after["providers"]["Z.AI"]["usage"]["models"]], ["GLM-5.3"])
        for name, company in after["providers"].items():
            self.assertEqual(company["grades"], before["providers"][name]["grades"])

    def test_an_unreachable_model_list_is_reported(self):
        code, report, _, _ = self.run_main("k", [raw(daily("z-ai/glm-5.3", 9))] * 2, urllib.error.URLError("down"))
        self.assertEqual(code, 1)
        self.assertIn("New models were not checked", report)

    def test_catalogue_reads_the_public_list(self):
        reply = mock.MagicMock()
        reply.__enter__.return_value.read.return_value = b'{"data": [{"id": "a/b"}]}'
        with mock.patch.object(usage.urllib.request, "urlopen", return_value=reply) as opened:
            self.assertEqual(usage.fetch_catalogue(), [{"id": "a/b"}])
        self.assertNotIn("Authorization", opened.call_args.args[0].headers)


class RecordedUsage(unittest.TestCase):
    def test_every_recorded_mix_is_scored_or_reported(self):
        disc = json.loads(usage.DISCLOSURE.read_text(encoding="utf-8"))
        self.assertTrue(set(usage.MAKERS.values()) <= set(disc["providers"]))
        slugs = [s for c in disc["providers"].values() if "main_model" in c for s in usage.graded_slugs(c)]
        self.assertEqual(len(slugs), len(set(slugs)))
        for name, company in disc["providers"].items():
            if "usage" in company:
                self.assertAlmostEqual(sum(m["weight"] for m in disclosure.usage_mix(company)), 1, msg=name)


if __name__ == "__main__":
    unittest.main()
