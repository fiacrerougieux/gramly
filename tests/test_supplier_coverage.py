"""The worksheet may offer public evidence but must never infer an allocation."""
from contextlib import redirect_stderr
from copy import deepcopy
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from scripts import build_review, supplier_coverage


FIXTURE = Path(__file__).parent / "fixtures/synthetic_supplier_coverage.json"


class Links(HTMLParser):
    """Collect (address, text) for the links in the generated source list."""

    def __init__(self, html):
        super().__init__()
        self.found = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.found.append((dict(attrs)["href"], ""))

    def handle_data(self, data):
        if self.lasttag == "a" and self.found and not self.found[-1][1]:
            self.found[-1] = (self.found[-1][0], data)


class SupplierCoverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "catalogue.json"
        self.data = supplier_coverage.load(FIXTURE)
        self.supplier = self.data["suppliers"][0]
        self.service = self.supplier["services"][0]

    def read(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return supplier_coverage.load(self.path)

    def test_distinguish_missing_fields_conflicts_and_unknowns(self):
        fields = self.service["fields"]
        self.assertEqual(len(fields), 13)
        self.assertEqual({f["status"] for f in fields.values()},
                         {"documented", "contradictory", "not_found", "could_not_open"})
        for key in list(fields):
            original = fields.pop(key)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.read()
            fields[key] = original
        for field in (None, {"status": "unknown"}, {"status": "not_found", "text": "Not included"},
                      {"status": "could_not_open", "text": "No"}, {"status": "documented", "text": "Claim"},
                      {"status": "documented", "text": "Claim", "evidence": []},
                      {"status": "documented", "text": "Claim", "evidence": ["missing"]},
                      {"status": "contradictory", "text": "Conflict", "evidence": ["TEST-A"]},
                      {"status": "contradictory", "text": "Conflict", "evidence": ["TEST-A", "TEST-A"]}):
            fields["idle"] = field
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.read()

    def test_sources_resolve_to_dated_public_locators(self):
        source = self.data["sources"]["TEST-A"]
        for key in list(source):
            original = source.pop(key)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.read()
            source[key] = original
        for change in ({"locator": " "}, {"url": "javascript:alert(1)"}, {"url": "file:///example"},
                       {"url": "https://person@example.invalid/"}, {"url": "https://"},
                       {"accessed": "2026-02-31"}, {"accessed": "2026-12-27"}):
            self.data["sources"]["TEST-A"] = {**source, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read()
        self.data["sources"]["TEST-A"] = source
        self.data["sources"]["orphan"] = source
        with self.assertRaisesRegex(ValueError, "Unused"):
            self.read()

    def test_no_ambiguous_aliases_or_calculation_inputs(self):
        for owner, key in ((self.data, "suppliers"), (self.supplier, "services")):
            items = owner[key]
            other = deepcopy(items[0])
            other["name"] = "Other"
            other["aliases"] = ["  " + items[0]["name"].upper().replace(" ", "   ") + "  "]
            items.append(other)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                self.read()
            items.pop()
        for change in ({"aliases": ["Ｔest Cloud Co", "Test Cloud Co"]}, {"aliases": "test"},
                       {"checked": "yesterday"}, {"questions": []}, {"questions": ["one\ntwo"]},
                       {"services": []}, {"kg": "100"}, {"kind": "reported"}):
            self.data["suppliers"] = [{**self.supplier, **change}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read()
        self.path.write_text('{"sources":{},"\\u0073ources":{}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            supplier_coverage.load(self.path)

    def test_same_inert_records_in_both_pages(self):
        self.assertNotIn("Synthetic Cloud", build_review.template())
        attack = "</script><script>alert(1)</script>&"
        self.supplier["questions"].append(attack)
        self.read()
        site = build_review.site_page(self.path)
        for html in (site, build_review.template(site)):
            self.assertNotIn(attack, html)
            block, = re.findall(re.escape(build_review.COVERAGE_TAG) + "(.*?)</script>", html, re.S)
            data = json.loads(block)
            self.assertEqual(data.pop("labels"), supplier_coverage.FIELDS)
            self.assertEqual(data, {key: value for key, value in self.data.items() if key != "sources"})
        self.assertEqual(build_review.template(site).count("<script>"), 1)

    def test_source_links_are_escaped_at_build_time(self):
        source = self.data["sources"]["TEST-A"]
        source["url"] = 'https://cloud.example.invalid/?a=1&b="><script>alert(1)</script>'
        source["locator"] = "</template><script>alert(1)</script>"
        self.read()
        site = build_review.site_page(self.path)
        for html in (site, build_review.template(site)):
            block, = re.findall(re.escape(build_review.SOURCES_TAG) + "(.*?)</template>", html, re.S)
            self.assertNotIn("<script", block)
            self.assertEqual(Links(block).found, [(s["url"], s["locator"]) for s in self.data["sources"].values()])
        # The worksheet copies these links. It must never set an address of its own.
        self.assertNotIn(".href = source", (build_review.DOCS / "review.js").read_text(encoding="utf-8"))
        source["url"] = "javascript:alert(1)"
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            build_review.site_page(self.path)

    def test_check_detects_stale_site_and_standalone_copy(self):
        page = self.path.with_suffix(".html")
        bundle = self.path.with_name("bundle.html")
        page.write_text(build_review.site_page(FIXTURE), encoding="utf-8")
        bundle.write_text(build_review.template(), encoding="utf-8")
        with patch.object(build_review, "SITE", page), patch.object(build_review, "OUTPUT", bundle):
            with redirect_stderr(io.StringIO()):
                self.assertEqual(build_review.main(["--check"]), 1)
            self.assertEqual(build_review.main(["--write"]), 0)
            self.assertEqual(build_review.main(["--check"]), 0)
            bundle.write_text("stale", encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(build_review.main(["--check"]), 1)
            page.write_text("missing data block", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "supplier coverage block"):
                build_review.main(["--write"])


if __name__ == "__main__":
    unittest.main()
