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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_disclosure_index as bdi  # noqa: E402


class DisclosureIndexTests(unittest.TestCase):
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
        errs = bdi.validate_against_schema(bad, schema)
        self.assertGreaterEqual(len(errs), 3)

    def test_counts_hashes_and_csv_exports_align(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        summary = index["summary"]
        self.assertEqual(summary["company_count"], len(index["companies"]))
        self.assertEqual(summary["provider_count"], len(index["providers"]))
        self.assertEqual(summary["zone_count"], len(index["zones"]))
        self.assertEqual(summary["hardware_count"], len(index["hardware"]))
        self.assertEqual(summary["company_count"], 45)
        self.assertEqual(summary["provider_count"], 78)
        self.assertEqual(summary["zone_count"], 51)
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
        self.assertEqual(google["tier"], "C")  # capped: flagship model size & per-request energy undisclosed
        self.assertEqual(deepseek["tier"], "B")
        self.assertEqual(mistral["tier"], "B")
        meta = next(c for c in index["companies"] if c["name"] == "Meta (Llama)")
        nova = next(c for c in index["companies"] if c["name"] == "Amazon Nova")
        nscale = next(c for c in index["companies"] if c["name"] == "Nscale")
        chutes = next(c for c in index["companies"] if c["name"] == "Chutes")
        self.assertEqual(meta["tier"], "D")
        self.assertEqual(nova["tier"], "C")
        self.assertFalse(nova["own_models_estimable"])
        self.assertEqual(nscale["tier"], "C")
        self.assertEqual(chutes["tier"], "F")
        self.assertEqual(google["boundary_transparency"]["per_request_boundary"], "point_a_incl_idle")
        self.assertEqual(google["boundary_transparency"]["boundary_score"], 2)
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

    def test_rankings_follow_weighted_scores_and_ties(self):
        index = json.loads(bdi.OUT_JSON.read_text())
        page = bdi.render_rankings(index)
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
                    label = f'<span>{company["main_model"]["name"]}<small>{label}</small></span>'
                self.assertIn(f'alt="">{label}</strong>', row)
                self.assertIn(f'<b>{company["points"] / company["max_points"]:.0%}</b>', row)
                self.assertIn("Tell us if we got it wrong", row)
                grades = [str(company["grades"][k]["g"]) for k in bdi.CRITERION_NAMES]
                self.assertEqual(re.findall(r'data-grade="([^"]+)"', row), grades)

    def test_model_rows_share_company_grades_and_keep_their_own(self):
        index = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))
        makers = {c["name"]: c for c in index["companies"] if c["role"] == "maker"}
        mains = {m["maker"]: m for m in index["models"] if m["main"]}
        self.assertEqual(set(mains), set(makers))
        self.assertEqual(index["summary"]["model_count"], len(index["models"]))
        for maker, m in mains.items():
            for k in ("points", "max_points", "tier", "share_pct"):
                self.assertEqual(m[k], makers[maker][k], maker)
        llama = next(m for m in index["models"] if m["name"] == "Llama 4 Maverick")
        # Size 3 (weight 4) and training 1 are the only differences from Meta's main model.
        self.assertEqual(llama["points"] - mains["Meta (Llama)"]["points"], 13)
        page = bdi.render_rankings(index)
        others = page.split('<details class="others">')[1].split("</details>")[0]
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
            self.assertIn(f'["{code}","{label}"', index_html)

        changelog = (ROOT / "reports" / "Disclosure changelog.md").read_text(encoding="utf-8")
        self.assertIn("| **D** | >= 15% |", changelog)
        self.assertIn("| **F** | < 15% |", changelog)

        gallery_html = (ROOT / "docs" / "lab" / "gallery.html").read_text(encoding="utf-8")
        self.assertIn(f"Companies in each tier ({as_of}, {co_n} companies):", gallery_html)


if __name__ == "__main__":
    unittest.main()
