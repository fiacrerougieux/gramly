"""Offline verification tests for the AI Inference Disclosure Index and changelog."""
from __future__ import annotations

import copy
import csv
import io
import json
import re
import sys
import tempfile
import unittest
from html import escape, unescape
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_disclosure_index as bdi  # noqa: E402
from scripts import host_facts, scorecard  # noqa: E402
import token_carbon as tc  # noqa: E402


class DisclosureIndexTests(unittest.TestCase):
    def test_provider_grid_ranges_match_pinned_zones_and_full_coverage_weights(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        with tc.grid.offline_mode(pinned=True):
            for row in index["providers"]:
                name = row["name"]
                with self.subTest(provider=name):
                    # Index values describe the grid alone, before any on-site gas blend.
                    zones = list(dict.fromkeys(tc.grid.resolve_zone(z) for z in tc.candidate_zones(name)[0]))
                    self.assertEqual(row["resolved_zones"], zones)
                    values = [tc.grid_intensity(z)["carbonIntensity"] for z in zones]
                    mid, weighted = tc.weighted_zone_mean(zones, values, tc.zone_weights(zones, name))
                    if tc.PROVIDER_ZONES[name].get("annual_span"):  # Sensitivity only, keep the prior midpoint.
                        values.extend(v["intensity"] for v in tc.ANNUAL_INTENSITY.values())
                    self.assertEqual(row["grid_intensity_g_per_kwh"],
                                     {"min": min(values), "mid": round(mid, 1), "max": max(values)})
                    self.assertEqual(row["grid_midpoint_weighted"], weighted)
        providers = {p["name"]: p for p in index["providers"]}
        # Azure's two published European weights cannot describe its global offering.
        self.assertEqual(providers["Azure"]["grid_intensity_g_per_kwh"],
                         providers["Fireworks"]["grid_intensity_g_per_kwh"])

    def test_identical_inputs_give_identical_history_and_index_snapshots(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        raw = bdi.compact_snapshot(json.loads(scorecard.DISCLOSURE.read_text(encoding="utf-8")),
                                   json.loads((ROOT / "data/provider_zones.json").read_text(encoding="utf-8")),
                                   date=index["_meta"]["as_of"], commit="working-tree", note="")
        built = bdi.snapshot_from_index(index)
        diff = bdi.diff_snapshots(raw, built)
        self.assertEqual([c["company"] for c in diff["company_changes"]], [])
        self.assertEqual(diff["provider_changes"], [])
        self.assertFalse(diff["has_changes"])
        self.assertEqual(raw, built)
        self.assertEqual(raw["companies"]["Google (Gemini)"]["tier"], "C")  # estimability cap
        self.assertTrue(raw["providers"]["Anthropic"]["has_zone_dates"])

    def test_history_uses_recorded_criteria_and_current_weights(self):
        history = bdi._load_history()
        for snap in history["snapshots"]:
            for name, c in snap["companies"].items():
                with self.subTest(snapshot=snap["commit"], company=name):
                    grades = {k: v for k, v in c["grades"].items() if v != "na"}
                    self.assertEqual(c["points"], sum(scorecard.CRITERIA_WEIGHTS[k] * v for k, v in grades.items()))
                    self.assertEqual(c["max_points"], sum(3 * scorecard.CRITERIA_WEIGHTS[k] for k in grades))
        first = history["snapshots"][0]["companies"]
        self.assertNotIn("training", first["OpenAI"]["grades"])
        self.assertEqual(first["OpenAI"]["max_points"], 51)
        self.assertEqual(first["Azure"]["max_points"], 39)

    def test_diff_distinguishes_new_fields_from_real_changes(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        before = bdi.snapshot_from_index(index)
        legacy = copy.deepcopy(index)
        del legacy["_meta"]["has_group_weights"]
        for p in legacy["providers"]:
            del p["has_zone_dates"]
        self.assertFalse(bdi.diff_snapshots(bdi.snapshot_from_index(legacy), before)["has_changes"])

        after = copy.deepcopy(before)
        after["companies"]["OpenAI"]["main_model"] = "Replacement"
        after["companies"]["Azure"]["max_points"] += 1
        after["providers"]["Anthropic"]["has_zone_dates"] = False
        after["providers"]["Azure"]["pue_class"] = "other"
        after["has_group_weights"] = False
        diff = bdi.diff_snapshots(before, after)
        self.assertEqual([c["company"] for c in diff["company_changes"]], ["Azure", "OpenAI"])
        self.assertEqual([p["provider"] for p in diff["provider_changes"]], ["Anthropic", "Azure"])
        md = "\n".join(bdi.format_diff_markdown(diff))
        for text in ("-> Replacement", "/40", "site launch dates: True -> False", "PUE class:", "removed operating-capacity"):
            self.assertIn(text, md)

    def test_stale_scorecard_stops_build_before_a_history_write(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "scorecard.json"
            bad.write_text("{}")
            out = Path(td) / "history.json"
            with mock.patch.object(scorecard, "OUT_JSON", bad), mock.patch.object(bdi, "OUT_HISTORY", out), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertEqual(bdi.main(["--record-snapshot"]), 1)
                self.assertIn("Stale scorecard", err.getvalue())
                self.assertFalse(out.exists())

    def test_check_never_records_or_reseeds_history(self):
        for flag in ("--record-snapshot", "--seed-git-history"):
            with self.subTest(flag), mock.patch("sys.stderr"), self.assertRaises(SystemExit) as raised:
                bdi.main(["--check", flag])
            self.assertEqual(raised.exception.code, 2)

    def test_check_cli_passes_offline(self):
        self.assertEqual(bdi.main(["--check"]), 0)

    def test_schema_validation_passes_and_rejects_bad_input(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        schema = json.loads(bdi.OUT_SCHEMA.read_text(encoding="utf-8"))
        self.assertEqual(bdi.validate_against_schema(index, schema), [])

        bad = copy.deepcopy(index)
        bad["companies"][0]["tier"] = "Z"
        bad["providers"][0]["confidence"] = "guessed"
        bad["_meta"]["input_hashes"]["data/disclosure.json"] = "not-a-sha256"
        grades = bad["companies"][0]["grades"]
        grades["location"] = {"g": 3, "checked": "2026-12-24"}
        grades["pue"] = {"g": 0, "checked": "2026-12-24", "reviewed": {"site": "file:///tmp/a"}}
        grades["accounting"] = {"g": 0, "checked": "2026-12-24", "recheck_failed": "2026-12-25"}
        grades["extra"] = {"g": 0, "checked": "2026-12-24", "reviewed": {}}
        bad["models"][0]["grades"]["training"] = {"g": True, "checked": "yesterday"}
        errs = bdi.validate_against_schema(bad, schema)
        for field in ("tier", "confidence", "data/disclosure.json", "location", "quote", "src",
                      "pue.reviewed.site", "unreadable", "number of properties", "extra.reviewed",
                      "training.g", "training.checked"):
            self.assertTrue(any(field in e for e in errs), field)
        with self.assertRaisesRegex(ValueError, "Unsupported schema reference"):
            bdi.validate_against_schema({}, {"$ref": "https://example.org/schema"})

    def test_counts_hashes_and_csv_exports_align(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        summary = index["summary"]
        self.assertEqual(summary["company_count"], len(index["companies"]))
        self.assertEqual(summary["provider_count"], len(index["providers"]))
        self.assertEqual(summary["zone_count"], len(index["zones"]))
        self.assertEqual(summary["hardware_count"], len(index["hardware"]))
        self.assertEqual(summary["company_count"], 55)
        self.assertEqual(summary["provider_count"], 87)
        self.assertEqual(summary["zone_count"], 54)
        self.assertEqual(summary["s_tier_count"], 0)

        for rel, digest in index["_meta"]["input_hashes"].items():
            self.assertEqual(digest, bdi._sha256_file(ROOT / rel), rel)

        co_rows = list(csv.DictReader(bdi.OUT_COMPANIES_CSV.read_text(encoding="utf-8").splitlines()))
        pr_rows = list(csv.DictReader(bdi.OUT_PROVIDERS_CSV.read_text(encoding="utf-8").splitlines()))
        self.assertEqual(len(co_rows), summary["company_count"])
        self.assertEqual(len(pr_rows), summary["provider_count"])

        # Every company's tier matches the impact-weighted S/A/B/C/D/F rubric + estimability cap
        for co in index["companies"]:
            expected_tier, _ = bdi.tier_for_share(
                co["points"] / co["max_points"],
                estimable=co["own_models_estimable"],
            )
            self.assertEqual(co["tier"], expected_tier, co["name"])
            bt = co["boundary_transparency"]
            self.assertIn(bt["pue_category"], {"PUE_1", "PUE_2", "PUE_3", "undisclosed"})
            self.assertGreaterEqual(bt["boundary_score"], 0)
            self.assertLessEqual(bt["boundary_score"], 3)
            self.assertTrue(bt["rfp_question"])
        google = next(c for c in index["companies"] if c["name"] == "Google (Gemini)")
        deepseek = next(c for c in index["companies"] if c["name"] == "DeepSeek")
        mistral = next(c for c in index["companies"] if c["name"] == "Mistral")
        self.assertEqual(google["tier"], "C")  # capped: most models in use have no published size
        self.assertEqual(deepseek["tier"], "B")
        self.assertEqual(mistral["tier"], "A")
        meta = next(c for c in index["companies"] if c["name"] == "Meta (Llama)")
        nova = next(c for c in index["companies"] if c["name"] == "Amazon Nova")
        nscale = next(c for c in index["companies"] if c["name"] == "Nscale")
        chutes = next(c for c in index["companies"] if c["name"] == "Chutes")
        self.assertEqual(meta["tier"], "D")
        self.assertEqual(nova["tier"], "A")
        self.assertTrue(nova["own_models_estimable"])
        self.assertEqual(nscale["tier"], "D")
        self.assertEqual(chutes["tier"], "F")
        self.assertEqual(google["boundary_transparency"]["per_request_boundary"], "point_a_incl_idle")
        self.assertEqual(google["boundary_transparency"]["boundary_score"], 2)
        # Without a prompt length the figure earns grade 1, but the boundary is still published.
        openai = next(c for c in index["companies"] if c["name"] == "OpenAI")
        self.assertEqual(openai["boundary_transparency"]["per_request_boundary"], "published_method")
        for company in (google, openai):
            self.assertEqual(company["grades"]["per_request_energy"]["g"], 1)
            self.assertNotIn("per-token meter boundary", company["boundary_transparency"]["rfp_question"])
        for hw in index["hardware"]:
            self.assertIn(hw["rack_profile"], {"air_node", "liquid_orv3", "tpu_pod"})

    def test_rank_ranges_follow_the_weights(self):
        # Eight times the weight survives halving one and doubling the other. Twice does not.
        self.assertEqual(bdi.rank_ranges([[3, 0], [0, 3]], [8, 1]), [(1, 1, 1), (2, 2, 2)])
        self.assertEqual(bdi.rank_ranges([[3, 0], [0, 3]], [2, 1]), [(1, 1, 2), (2, 1, 2)])
        # Rows with the same grades always tie, and a row that is never beaten never moves.
        self.assertEqual(bdi.rank_ranges([[3, 3], [1, 0], [1, 0]], [4, 1]),
                         [(1, 1, 1), (2, 2, 2), (2, 2, 2)])

    def test_every_company_rank_sits_inside_its_range(self):
        index = bdi.build_index()
        page = bdi.render_rankings(index)
        for role in ("host", "maker"):
            group = [c for c in index["companies"] if c["role"] == role]
            for co in group:
                ahead = sum(o["points"] > co["points"] for o in group)
                self.assertEqual(co["rank"], ahead + 1, co["name"])
                self.assertLessEqual(co["rank_low"], co["rank"], co["name"])
                self.assertGreaterEqual(co["rank_high"], co["rank"], co["name"])
        google = next(c for c in index["companies"] if c["name"] == "Google (Gemini)")
        self.assertIn(f'{google["rank_low"]}–{google["rank_high"]}</small>', page)

    def test_diff_engine_and_cli_detect_changes(self):
        old_idx = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        new_idx = copy.deepcopy(old_idx)
        # Simulate a company improving PUE grade and a provider adding a zone + PUE
        co = next(c for c in new_idx["companies"] if c["name"] == "OpenAI")
        co["grades"]["pue"]["g"] = 2
        co["points"] += 2
        co["tier"], _ = bdi.tier_for_share(
            co["points"] / co["max_points"],
            estimable=co["own_models_estimable"],
        )

        pr = next(p for p in new_idx["providers"] if p["name"] == "DeepInfra")
        pr["zones_raw"].append("SE-SE3")
        pr["pue_published"] = 1.22

        diff = bdi.diff_snapshots(bdi.snapshot_from_index(old_idx), bdi.snapshot_from_index(new_idx))
        self.assertTrue(diff["has_changes"])
        self.assertTrue(any(c["company"] == "OpenAI" for c in diff["company_changes"]))
        self.assertTrue(any(p["provider"] == "DeepInfra" for p in diff["provider_changes"]))

        md = "\n".join(bdi.format_diff_markdown(diff))
        self.assertIn("OpenAI", md)
        self.assertIn("DeepInfra", md)
        self.assertIn("SE-SE3", md)

        with tempfile.TemporaryDirectory() as td:
            p_old = Path(td) / "old.json"
            p_new = Path(td) / "new.json"
            p_old.write_text(json.dumps(old_idx), encoding="utf-8")
            p_new.write_text(json.dumps(new_idx), encoding="utf-8")
            buf = io.StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = buf
                rc = bdi.main(["--diff", str(p_old), str(p_new)])
            finally:
                sys.stdout = old_stdout
            self.assertEqual(rc, 0)
            self.assertIn("OpenAI", buf.getvalue())
            self.assertIn("DeepInfra", buf.getvalue())

    def test_no_em_dashes_and_self_contained_html(self):
        md = bdi.OUT_CHANGELOG.read_text(encoding="utf-8")
        html = bdi.OUT_HTML.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2014", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn('rel="stylesheet"', html)
        self.assertIn("provider-data-correction.yml", md)
        self.assertIn("provider-data-correction.yml", html)

    def test_api_delivery_and_allocation_are_distinct(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        page = bdi.render_rankings(index)
        for name, grade, kind in (("GreenPT", 1, "modelled_request"), ("Neuralwatt", 3, "allocated_gpu_reading")):
            company = next(c for c in index["companies"] if c["name"] == name)
            energy = company["grades"]["per_request_energy"]
            self.assertEqual((energy["g"], energy["evidence_kind"]), (grade, kind))
            api = energy["api_evidence"]
            card = page.split(f'id="company-{name.lower()}"')[1].split('</details>')[0]
            self.assertIn(api["field"], card)
            self.assertIn(api["fallback"], card)
            self.assertIn(api["source"], card)

    def test_any_public_evidence_and_api_energy_are_separate(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        page = bdi.render_rankings(index)
        for role in ("host", "maker"):
            rows = [c for c in index["companies"] if c["role"] == role]
            counts = index["summary"]["coverage_by_role"][role]
            public = sum(c["published_criteria"] for c in rows)
            total = sum(c["applicable_criteria"] for c in rows)
            frontier = sum(c["scored"]["per_request_energy"] == 3 for c in rows)
            self.assertEqual(counts, dict(published_fields=public, applicable_fields=total,
                                          companies=len(rows), api_energy=frontier))
            section = page.split(f'id="{role}s">')[1].split("</section>")[0]
            self.assertIn(f"Evidence on {public}/{total} fields", section)
            self.assertIn(f"API energy {frontier}/{len(rows)}", section)
        grades = {"per_request_energy": 2, "hardware": 0, "training": "na"}
        data = [{"role": "host", "scored": grades}]
        self.assertEqual(bdi.coverage_by_role(data)["host"],
                         dict(published_fields=1, applicable_fields=2, api_energy=0, companies=1))
        grades["per_request_energy"] = 3
        self.assertEqual(bdi.coverage_by_role(data)["host"]["api_energy"], 1)

    def test_latest_recorded_change_matches_the_current_grade(self):
        for name, company in json.loads((ROOT / "data/disclosure.json").read_text(encoding="utf-8"))["providers"].items():
            latest = {h["criterion"]: h["to"] for h in company["history"] if h["criterion"] in company["grades"]}
            for key, to in latest.items():
                self.assertEqual(company["grades"][key]["g"], to, (name, key))

    def test_rankings_follow_weighted_scores_and_ties(self):
        index = json.loads(bdi.OUT_JSON.read_text())
        page = bdi.render_rankings(index)
        models = {(m["maker"], m["name"]): m for m in index["models"]}
        facts = host_facts.load()["hosts"]
        self.assertEqual(page, (ROOT / "docs/index.html").read_text())
        self.assertNotIn('src="estimator.js"', page)
        self.assertNotIn("Tier ", page)
        for key in index["_meta"]["criteria"]:
            self.assertIn(f'<symbol id="{key}"', page)
            self.assertEqual(page.count(f'data-key="{key}"'), 1)
        for role in ("host", "maker"):
            group = [c for c in index["companies"] if c["role"] == role]
            section = page.split(f'id="{role}s">')[1].split("</section>")[0]
            rows = section.split('<details class="company"')[1:]
            self.assertEqual(len(rows), len(group))
            for row, company in zip(rows, sorted(group, key=lambda c: (-c["points"], c["name"].casefold()))):
                rank = 1 + sum(c["points"] > company["points"] for c in group)
                logo = bdi.COMPANY_LOGOS[company["name"]]
                self.assertTrue((ROOT / "docs/logos" / f"{logo}.svg").is_file())
                url = bdi.versioned(f"logos/{logo}.svg")
                self.assertIn(f'<span>{rank}<small', row)
                self.assertIn(f'</small></span><strong><img src="./{url}"', row)
                label = company["name"]
                if role == "maker":
                    mix = company["mix"]
                    model = mix[0]["name"] if mix else company["main_model"]["name"]
                    more = f" + {len(mix) - 1} more" if len(mix) > 1 else ""
                    label = f'<span>{label}<small>{model}{more}</small></span>'
                else:
                    label = f'<span>{label}<small>{host_facts.TYPES[facts[label]["type"]]}</small></span>'
                self.assertIn(f'alt="">{label}</strong>', row)
                self.assertIn(f'>{company["points"] / company["max_points"]:.0%}</b>', row)
                failed = sum("recheck_failed" in item for item in company["grades"].values())
                self.assertEqual('class="pending"' in row, bool(failed))
                self.assertEqual('class="retained"' in row, bool(failed))
                self.assertIn("Tell us if we got it wrong", row)
                grades = [str(company["scored"][k]) for k in bdi.CRITERION_NAMES]
                self.assertEqual(re.findall(r'data-grade="([^"]+)"', row), grades)
                earned = 0
                for key, item in company["grades"].items():
                    if item["g"] == "na":
                        self.assertNotIn(f'data-criterion="{key}"', row)
                        continue
                    review = row.split(f'data-criterion="{key}"')[1].split('</details>')[0]
                    weight = index["_meta"]["weights"][key]
                    points = company["scored"][key] * weight
                    earned += points
                    self.assertIn(f'<span>×{weight}</span><b>{round(points, 1):g}</b>', review)
                    if company["mix"] and key in bdi.USAGE_CRITERIA:
                        # Every model behind an average shows its share of use, its grade and its own source.
                        self.assertEqual(review.count("<li>"), len(company["mix"]))
                        for m in company["mix"]:
                            own = models[company["name"], m["name"]]["grades"][key]
                            self.assertIn(f'<b>{m["name"]}</b> {m["weight"]:.0%} of use · {own["g"]}/3', review)
                            if own["g"]:
                                self.assertIn(escape(own["src"]), review)
                        continue
                    self.assertIn(f'datetime="{item["checked"]}"', review)
                    self.assertEqual("Recheck incomplete" in review, "recheck_failed" in item)
                    if "recheck_failed" in item:
                        self.assertIn(f'datetime="{item["recheck_failed"]}"', review)
                    if item.get("note"):
                        self.assertIn(item["note"], unescape(review))
                    if item["g"]:
                        self.assertIn(f'href="{escape(item["src"])}"', review)
                        if "source_label" in item:
                            self.assertIn(escape(item["source_label"]), review)
                        self.assertIn(f'<blockquote>{item["quote"]}</blockquote>', unescape(review))
                        if item.get("date"):
                            self.assertIn(f'datetime="{item["date"]}"', review)
                    else:
                        self.assertNotIn("<blockquote>", review)
                        for label, url in item.get("reviewed", {}).items():
                            self.assertIn(f'href="{escape(url)}">{escape(label)}</a>', review)
                        if "unreadable" in item:
                            self.assertIn("Unavailable during recheck", review)
                            self.assertIn(f'href="{escape(item["unreadable"])}"', review)
                self.assertEqual(round(earned, 1), company["points"])
        targets = re.findall(r' id="(company-[^"]+)"', page)
        self.assertEqual(len(targets), len(set(targets)))
        self.assertEqual(set(targets), set(re.findall(r'href="#(company-[^"]+)"', page)))

    def test_review_escapes_source_text_and_rejects_unsafe_links(self):
        item = {"g": 1, "checked": "2026-01-01", "quote": "<b>Q&A</b>", "note": "<script>unsafe</script>",
                "src": "https://www.acme.test/page?a=1&b=2", "date": "2025-11"}
        review = bdi._review("sample", "location", item, ["nothing", "country"])
        self.assertIn('&lt;b&gt;Q&amp;A&lt;/b&gt;', review)
        self.assertIn('href="https://www.acme.test/page?a=1&amp;b=2">acme.test</a>', review)
        self.assertNotIn("<script>", review)
        self.assertIn('datetime="2025-11">Nov 2025</time>', review)
        with self.assertRaisesRegex(ValueError, "source URL"):
            bdi._review("sample", "location", dict(item, src="javascript:invalid"), ["nothing", "country"])

    def test_model_rows_share_company_grades_and_keep_their_own(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        makers = {c["name"]: c for c in index["companies"] if c["role"] == "maker"}
        mains = {m["maker"]: m for m in index["models"] if m["main"]}
        self.assertEqual(set(mains), set(makers))
        self.assertEqual(index["summary"]["model_count"], len(index["models"]))
        for maker, m in mains.items():
            if makers[maker]["mix"]:
                continue  # Scored on the average of the models in use, not on the main model.
            for k in ("points", "max_points", "tier", "share_pct"):
                self.assertEqual(m[k], makers[maker][k], maker)
        llama = next(m for m in index["models"] if m["name"] == "Llama 4 Maverick")
        # Size 3 (weight 4) and training 1 are the only differences from Meta's main model.
        self.assertEqual(llama["points"] - mains["Meta (Llama)"]["points"], 13)
        page = bdi.render_rankings(index)
        others = page.split('id="other-models">')[1].split("</details>")[0]
        for m in index["models"]:
            self.assertEqual(f'<th scope="row">{m["name"]}</th>' in others, not m["main"], m["name"])

    def test_every_provider_logo_exists_and_matches_a_provider(self):
        providers = {p["name"]: p for p in json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))["providers"]}
        ungraded = {n for n, p in providers.items() if not p["disclosure_company"]}
        self.assertLessEqual(set(bdi.PROVIDER_LOGOS), ungraded)
        used = {*bdi.COMPANY_LOGOS.values(), *bdi.PROVIDER_LOGOS.values()}
        self.assertEqual(used, {p.stem for p in (ROOT / "docs/logos").glob("*.svg")})

    def test_docs_and_readme_counts_and_versions_stay_in_sync(self):
        import token_carbon

        idx = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        summary = idx["summary"]
        as_of = idx["_meta"]["as_of"]
        co_n = summary["company_count"]
        pr_n = summary["provider_count"]
        zn_n = summary["zone_count"]
        ver = token_carbon.__version__

        eg = json.loads((ROOT / "data" / "energy_gallery.json").read_text(encoding="utf-8"))
        gal_n = len(eg["models"])

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"version = {{{ver}}}", readme)

        llms = (ROOT / "docs" / "llms.txt").read_text(encoding="utf-8")
        self.assertIn(f"covering {co_n} companies, {pr_n} inference providers, and {zn_n} lifecycle grid zones", llms)
        self.assertEqual(len(set(m["id"] for m in eg["models"])), gal_n)

        methodology = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
        self.assertIn(f"(Version {ver})", methodology)
        self.assertIn(f"version = {{{ver}}}", methodology)

        index_html = (ROOT / "docs" / "calculator.html").read_text(encoding="utf-8")
        self.assertIn(f">{pr_n} mapped<", index_html)
        for code, label, _ in bdi.TIERS:
            self.assertIn(f'<b>{code}</b><span>{label}</span>', index_html)

        changelog = (ROOT / "reports" / "Disclosure changelog.md").read_text(encoding="utf-8")
        self.assertIn("| **D** | >= 15% |", changelog)
        self.assertIn("| **F** | < 15% |", changelog)

        gallery_html = (ROOT / "docs" / "lab" / "gallery.html").read_text(encoding="utf-8")
        self.assertIn(f"Companies in each tier ({as_of}, {co_n} companies):", gallery_html)


if __name__ == "__main__":
    unittest.main()
