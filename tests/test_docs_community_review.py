"""Review of 02ceed0, documentation and community: data notices, the offline library example, the
report's stated basis, contributor files and the fresh-checkout release check."""
import contextlib
import fnmatch
import gzip
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_check  # noqa: E402
import report  # noqa: E402
import token_carbon as tc  # noqa: E402
import usage_import as ui  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
METHODOLOGY = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
LICENSES = (ROOT / "DATA_LICENSES.md").read_text(encoding="utf-8")
CONTRIBUTING = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")


def _call(**kw) -> ui.Call:
    base = dict(call_id="t:1", agent="openrouter", model_raw="x", model="deepseek/deepseek-v3.1",
                provider="DeepInfra", created_at="2026-11-02T09:00:00+00:00", tokens_prompt=4000,
                tokens_cached=0, tokens_cache_write=0, tokens_out=300, session_hash="s", project_hash="p")
    base.update(kw)
    return ui.Call(**base)


class DataNoticesAgree(unittest.TestCase):
    def test_mlenergy_licence_names_the_dataset_everywhere(self):
        meta = json.loads((ROOT / "data" / "mlenergy_v3.json").read_text())["_meta"]
        self.assertTrue(meta["license"].startswith("Apache-2.0"))
        self.assertIn("huggingface.co/datasets/ml-energy/benchmark-v3", meta["license"])
        gen = (ROOT / "scripts" / "refresh_mlenergy.py").read_text()
        self.assertIn(meta["license"], gen, "the refresher writes the notice the data file carries")
        row = next(line for line in LICENSES.splitlines() if line.startswith("| `data/mlenergy_v3.json`"))
        self.assertIn("Apache-2.0", row)
        self.assertNotIn("No detected", row)
        self.assertIn("benchmark-v3", row)
        self.assertIn("ML.ENERGY Benchmark v3 dataset (Apache-2.0)", METHODOLOGY)
        self.assertIn("METHODOLOGY.md", README)
        self.assertNotIn("\u2014", METHODOLOGY)

    def test_routing_sources_distinguish_assumptions(self):
        providers = json.loads((ROOT / "data/provider_zones.json").read_text())["providers"]
        for name in ("Cloudflare", "Cohere", "Novita", "Friendli", "BaseTen",
                     "Google AI Studio", "Claude Platform on AWS", "Parasail"):
            with self.subTest(name):
                row = providers[name]
                self.assertTrue(row["sources"])
                self.assertTrue(all(url.startswith("https://") for url in row["sources"]))
                self.assertRegex(row["routing_reviewed"], r"^\d{4}-\d{2}-\d{2}$")
                self.assertIn(row["confidence"], {"inferred", "unknown"})
        self.assertIn("primary cloud", providers["Claude Platform on AWS"]["basis"])

    def test_claude_platform_uses_the_weighted_global_mix_unless_pinned(self):
        name = "Claude Platform on AWS"
        zones, _ = tc.provider_zones(name)
        self.assertEqual(set(zones), set(tc.GROUP_WEIGHTS["GLOBAL"]))
        self.assertEqual(tc.zone_weights(zones, name), tc.GROUP_WEIGHTS["GLOBAL"])
        self.assertEqual(tc.provider_zones(name, data_region="us")[0], zones)
        pinned = tc.verified_direct_zones(name, "US")
        self.assertTrue(all(z.startswith("US-") for z in pinned))

    def test_swebench_row_matches_the_file(self):
        path = ROOT / "data" / "swebench_pareto_sample.json.gz"
        meta = json.loads(gzip.open(path).read())["_meta"]
        row = next(line for line in LICENSES.splitlines() if "swebench_pareto_sample" in line)
        self.assertIn("`data/swebench_pareto_sample.json.gz`", row)
        self.assertIn(f"N = {meta['n_sample']}", row)
        self.assertNotIn("N = 100", row)

    def test_every_vendored_data_file_has_a_licence_row(self):
        for p in sorted((ROOT / "data").iterdir()):
            if p.name.startswith("."):
                continue
            with self.subTest(p.name):
                name = f"data/{p.name}" + ("/" if p.is_dir() else "")
                # A row names the file, or a pattern such as data/disclosure_index_*.csv.
                named = re.findall(r"`(data/[^`]+)`", "\n".join(re.findall(r"^\| (.*?) \|", LICENSES, re.M)))
                self.assertTrue(any(fnmatch.fnmatch(name, n) or p.is_dir() and n.startswith(name) for n in named), name)

    def test_the_apache_licence_ships_with_the_data_it_covers(self):
        text = (ROOT / "LICENSES" / "Apache-2.0.txt").read_text(encoding="utf-8")
        self.assertIn("Version 2.0, January 2004", text)
        for packager in ("pyproject.toml", "scripts/build_npm.py"):
            self.assertIn('"LICENSES/Apache-2.0.txt"', (ROOT / packager).read_text(encoding="utf-8"), packager)


class OfflineLibraryExample(unittest.TestCase):
    def test_readme_example_runs_and_prints_what_it_says(self):
        m = re.search(r"To estimate a request offline.*?```python\n(.*?)```", README, re.S)
        self.assertIsNotNone(m)
        code = m.group(1)
        expected = "\n".join(re.findall(r"^# (.+)$", code, re.M))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "README example", "exec"), {})
        self.assertEqual(buf.getvalue().strip(), expected)

    def test_documented_fields_and_exceptions_exist(self):
        para = README[README.index("Grams are gCO2e for the one request"):]
        para = para[:para.index("\n")]
        fields = set(tc.Footprint.__dataclass_fields__)
        for name in re.findall(r"`([a-z_]+)`", para):
            if name in ("total_b", "active_b", "created_at"):
                continue
            with self.subTest(name):
                self.assertIn(name, fields)
        gen = {"model": "anthropic/claude-sonnet-4.5", "provider_name": "Anthropic",
               "native_tokens_prompt": 10, "native_tokens_completion": 10}
        with self.assertRaises(ValueError):
            tc.footprint(gen, offline=True)
        with self.assertRaises(ValueError):
            tc.footprint({**gen, "model": "deepseek/deepseek-r1"}, total_b=10, active_b=20, offline=True)


class ReportStatesItsBasis(unittest.TestCase):
    def test_online_method_key_is_recognised(self):
        offline = report.method_key() + "-x"
        self.assertFalse(report.is_online_method(offline))
        self.assertTrue(report.is_online_method(offline + report.online_suffix(1.8e9)))
        self.assertFalse(report.is_online_method(offline + "-online"))

    def _basis(self, method: str) -> list[str]:
        c = _call()
        est = {c.call_id: report.estimate_call(c)}
        rep = report.build_report([c], est, [], sources=[], skipped={}, names=None, share=False, notes=[],
                                  method=method)
        self.assertEqual(rep["version"]["annual_grid_fetched"], tc._ANNUAL_DB["_meta"]["fetched"])
        return rep["basis"]

    def test_offline_basis_says_annual_with_the_data_date(self):
        b = self._basis("m-x")[0]
        self.assertIn("for the year", b)
        self.assertIn(f"fetched {tc._ANNUAL_DB['_meta']['fetched']}", b)

    def test_online_basis_says_hourly(self):
        b = self._basis("m-x" + report.online_suffix(1.8e9))[0]
        self.assertIn("for the hour of the call", b)

    def test_consent_prompt_says_lines_pass_through_memory(self):
        src = (ROOT / "report.py").read_text()
        self.assertIn("Log lines are read whole in memory", src)
        self.assertIn("message text is discarded", src)
        self.assertNotIn("message text is not.", src)


class ContributorFiles(unittest.TestCase):
    def test_repository_map_lists_every_data_file(self):
        for p in sorted((ROOT / "data").iterdir()):
            if p.name.startswith(".") or p.name in ("report_template.html", "openrouter_snapshot_2026-12-04"):
                continue
            with self.subTest(p.name):
                self.assertIn(p.name if p.is_file() else f"data/{p.name}/", CONTRIBUTING)

    def test_bug_form_and_pr_template(self):
        form = (ROOT / ".github" / "ISSUE_TEMPLATE" / "bug-report.yml").read_text()
        for key in ("id: reproduce", "id: expected", "id: outputs", "id: version"):
            self.assertIn(key, form)
        pr = (ROOT / ".github" / "pull_request_template.md").read_text()
        for head in ("## How to reproduce or check it", "## Affected outputs", "## Data sources"):
            self.assertIn(head, pr)

    def test_local_examples_point_at_an_ignored_folder(self):
        self.assertIn("\nlocal/\n", (ROOT / ".gitignore").read_text())
        for name in ("openrouter_activity.csv", "decisions.jsonl", "response.json"):
            for m in re.finditer(r"[\w./-]*" + re.escape(name), README):
                with self.subTest(m.group(0)):
                    self.assertTrue(m.group(0).startswith("local/"))
        r = subprocess.run(["git", "check-ignore", "-q", "local/decisions.jsonl"], cwd=ROOT)
        self.assertEqual(r.returncode, 0)

    def test_page_zone_count_matches_the_data(self):
        n = len(tc._ANNUAL_DB["zones"])
        page = (ROOT / "docs" / "calculator.html").read_text()
        self.assertIn(f"<td>{n} zones (offline)</td>", page)
        self.assertIn(f"{n} zones", METHODOLOGY)

    def test_citation_release_metadata_and_web_a11y(self):
        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertEqual(release_check.citation_disclosure(cff, tc.__version__), [])
        self.assertNotIn("\u2014", cff)
        for key in ("cff-version: 1.2.0", "title:", "authors:", "license:", "repository-code:",
                    "repository-artifact:", "identifiers:", "url:"):
            self.assertIn(key, cff)
        self.assertIn("## Citation", README)
        self.assertIn("## How to cite", METHODOLOGY)
        rel = (ROOT / ".github" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("changelog:", rel)
        self.assertIn("categories:", rel)
        self.assertTrue((ROOT / "docs" / "favicon.svg").is_file())
        self.assertTrue((ROOT / "docs" / "og-card.png").is_file())
        page = (ROOT / "docs" / "calculator.html").read_text(encoding="utf-8")
        for marker in ('rel="icon"', 'property="og:title"', 'property="og:image"', 'name="twitter:card"',
                       '<main id="main-content"', 'class="skip-link"'):
            self.assertIn(marker, page)
        app_html = (ROOT / "app" / "public" / "index.html").read_text(encoding="utf-8")
        for marker in ('class="skip-link"', 'aria-label="Primary"', 'id="main-content"',
                       'aria-labelledby="settings-title"', 'aria-labelledby="explain-title"',
                       'id="chat-input" aria-label="Chat message"', 'id="key-value" aria-label="API key"'):
            self.assertIn(marker, app_html)
        app_css = (ROOT / "app" / "public" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("prefers-reduced-motion", app_css)

    def test_landing_page_static_tables_and_epistemic_framing(self):
        page = (ROOT / "docs" / "calculator.html").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", page)
        # Pre-rendered static HTML blocks exist and are populated for no-JS / curl readers
        for marker in (
            "<!-- >>> BEGIN GENERATED SC_TIER >>> -->",
            "<!-- >>> BEGIN GENERATED SC_MAKER >>> -->",
            "<!-- >>> BEGIN GENERATED SC_HOST >>> -->",
            "<!-- >>> BEGIN GENERATED PARETO_TBODY >>> -->",
            "<!-- >>> BEGIN GENERATED RANK_ROWS >>> -->",
        ):
            self.assertIn(marker, page)
        self.assertIn("AWS (Bedrock)", page)
        self.assertIn("MiniMax M2.5 (high)", page)
        self.assertIn("amazon-bedrock/eu-north-1", page)
        # Removed contradicted or overstated phrases
        for forbidden in (
            "rounded illustrations, not calculator output",
            "never reads message text",
            "The chance that A is really the lower one",
            "AI has no label yet",
            "The best-scoring open model is also one of the cleanest",
            "Route to a cleaner endpoint",
        ):
            self.assertNotIn(forbidden, page)
        # Key disclosures surfaced visibly
        self.assertIn("about 4× the measured energy", page)
        self.assertIn("1/21", page)
        self.assertIn("Python 3.11 or later", page)
        self.assertIn("estimateIT(FP_MODEL", page)
        self.assertIn("contained 1 of the 21 readings", README)

    def test_readme_counts_who_publishes_what(self):
        rows = {"Chips used": "hardware", "Where requests run": "location", "Carbon accounting": "accounting",
                "Water use or hardware manufacturing": "water_embodied", "Data centre efficiency": "pue"}
        companies = json.loads((ROOT / "data/disclosure_index.json").read_text(encoding="utf-8"))["companies"]
        hosts, makers = ([c for c in companies if c["role"] == role] for role in ("host", "maker"))
        self.assertIn(f"| Hosts (of {len(hosts)}) | Model makers (of {len(makers)}) |", README)
        kinds = {
            "Request electricity (allocated, modelled or product statistic)": {"allocated_gpu_reading", "modelled_request", "product_statistic"},
            "Energy reported only per token": {"benchmark_per_output_token", "per_million_tokens"},
            "Response emissions without electricity": {"emissions_only"},
        }
        for label, allowed in kinds.items():
            counts = [sum(c["grades"]["per_request_energy"].get("evidence_kind") in allowed for c in group)
                      for group in (hosts, makers)]
            self.assertIn(f"| {label} | {counts[0]} | {counts[1]} |", README)
        for c in companies:
            grade = c["grades"]["per_request_energy"]
            if grade["g"]:
                self.assertIn(c["name"].split(" (")[0], README.split("## Can I")[0])
                self.assertEqual(sum(grade["evidence_kind"] in values for values in kinds.values()), 1)
        for label, key in rows.items():
            with self.subTest(label):
                n, m = (sum(c["grades"][key]["g"] not in ("na", 0) for c in group) for group in (hosts, makers))
                self.assertIn(f"| {label} | {n} | {m} |", README)


class ReleaseCheck(unittest.TestCase):
    def test_current_files_disclose(self):
        page = (ROOT / "docs" / "calculator.html").read_text()
        js = (ROOT / "docs" / "estimator.js").read_text()
        self.assertEqual(release_check.calculator_disclosure(page, js), [])
        audit = (ROOT / release_check.AUDIT).read_text()
        self.assertEqual(release_check.audit_disclosure(audit, {"status": "reproduced", "output_matches": True}), [])
        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertEqual(release_check.citation_disclosure(cff, tc.__version__), [])

    def test_missing_disclosure_is_caught(self):
        self.assertIn("price date", release_check.calculator_disclosure("<th>Energy basis</th>", ""))
        self.assertIn("replay (inputs_changed)",
                      release_check.audit_disclosure("fetched 2026-12-05 annual grid averages",
                                                     {"status": "inputs_changed", "output_matches": True}))
        self.assertIn("version.annual_grid_fetched", release_check.report_disclosure({"version": {}, "basis": []}))
        self.assertIn('version "0.9.9"',
                      release_check.citation_disclosure('cff-version: 1.2.0\nversion: "0.6.0"\n', "0.9.9"))

    def test_offline_fixture_report_discloses(self):
        fx = ROOT / "fixtures" / "usage"
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, "report.py", "--yes", "--claude-dir", str(fx / "claude"),
                                "--codex-dir", str(fx / "codex"), "--no-gemini", "--no-antigravity",
                                "--no-pi", "--no-opencode",
                                "--out", tmp], cwd=ROOT, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("message text is discarded", r.stdout)
            rep = json.loads((Path(tmp) / "report.json").read_text())
        self.assertEqual(release_check.report_disclosure(rep), [])


if __name__ == "__main__":
    unittest.main()
