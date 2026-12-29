"""Host labels must stay sourced, agree with the grades and never touch a score."""
import copy
import csv
import io
import json
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

from scripts import build_notes, host_facts

ROOT = Path(__file__).resolve().parent.parent
INDEX = json.loads((ROOT / "data/disclosure_index.json").read_text(encoding="utf-8"))


class HostFactsTests(unittest.TestCase):
    def setUp(self):
        self.doc = host_facts.load()

    def resolve(self):
        return host_facts.resolve(self.doc, INDEX["companies"])

    def rejects(self, words):
        with self.assertRaisesRegex(ValueError, words):
            self.resolve()

    def test_every_label_has_a_source_or_says_not_found(self):
        facts = self.resolve()
        self.assertEqual(len(facts), sum(c["role"] == "host" for c in INDEX["companies"]))
        for name, entry in facts.items():
            for key, fact in entry["facts"].items():
                with self.subTest(host=name, fact=key):
                    found = fact["value"] != host_facts.MISSING
                    self.assertEqual(found, bool(fact.get("src")))
                    self.assertEqual(found, bool(fact.get("quote")))

    def test_bad_entries_are_refused(self):
        original = copy.deepcopy(self.doc)
        cases = (
            (lambda h: h["AWS (Bedrock)"].update(type="cloud"), "unknown type"),
            (lambda h: h["AWS (Bedrock)"]["facts"].pop("water"), "exactly"),
            (lambda h: h["AWS (Bedrock)"]["facts"]["water"].update(value="wet"), "unknown label"),
            (lambda h: h["AWS (Bedrock)"]["facts"]["water"].update(quote=""), "web source and a quote"),
            (lambda h: h["AWS (Bedrock)"]["facts"]["water"].update(src="javascript:alert(1)"), "web source and a quote"),
            (lambda h: h["Groq"]["facts"]["water"].update(src="https://example.com"), "cannot cite"),
            (lambda h: h["Groq"]["facts"].update(pue={"value": "site", "grade": "pue"}), "no source to share"),
            (lambda h: h["Neuralwatt"]["facts"].update(meter={"value": "not_found"}), "disagrees"),
            (lambda h: h.pop("Groq"), "differ"),
        )
        for change, words in cases:
            with self.subTest(words=words):
                self.doc = copy.deepcopy(original)
                change(self.doc["hosts"])
                self.rejects(words)

    def test_the_csv_is_current_and_complete(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(host_facts.main(["--check"]), 0)
        rows = list(csv.DictReader(io.StringIO(host_facts.OUT_CSV.read_text(encoding="utf-8"))))
        self.assertEqual(len(rows), len(self.doc["hosts"]) * len(host_facts.LABELS))

    def test_check_reports_a_stale_csv(self):
        with mock.patch.object(host_facts, "OUT_CSV", ROOT / "data/absent.csv"), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(host_facts.main(["--check"]), 1)
        self.assertIn("stale", err.getvalue())

    def test_notes_are_escaped(self):
        entry = copy.deepcopy(self.resolve()["Crusoe"])
        entry["facts"]["pue"]["note"] = "<script>"
        entry["facts"]["pue"]["quote"] = 'a "b" <i>'
        page = host_facts.company_html(entry, "2026-12-29", "29 Dec 2026")
        self.assertNotIn("<script>", page)
        self.assertNotIn("<i>", page)

    def test_rankings_page_shows_types_and_keeps_scores(self):
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        facts = self.resolve()
        rows = dict(re.findall(r'data-name="([^"]+)" data-type="([^"]+)"', page))
        self.assertEqual(rows, {n: e["type"] for n, e in facts.items()})
        self.assertEqual(page.count("<summary>How it runs</summary>"), len(facts))
        links = re.findall(r'<th scope="row"><a href="#(company-[^"]+)">', page)
        self.assertEqual(len(links), len(facts))
        for anchor in links:
            self.assertIn(f'id="{anchor}"', page)
        self.assertNotIn("host_facts", json.dumps(INDEX))


class Structure(HTMLParser):
    VOID = {"meta", "link", "input", "br", "img", "rect", "path"}

    def __init__(self):
        super().__init__()
        self.open, self.ids, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.ids += [attrs["id"]] if "id" in attrs else []
        self.links += [attrs["href"]] if tag == "a" else []
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if not self.open or self.open.pop() != tag:
            raise AssertionError(f"unbalanced </{tag}>")


class NotesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = {p.stem: text for p, text in build_notes.render().items()}

    def test_published_pages_are_current(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(build_notes.main(["--check"]), 0)

    def test_check_reports_a_stale_page(self):
        with mock.patch.object(build_notes, "render", return_value={ROOT / "docs/losses.html": "old"}), \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(build_notes.main(["--check"]), 1)
        self.assertIn("losses.html", err.getvalue())

    def test_pages_are_well_formed_and_links_resolve(self):
        for name, text in self.pages.items():
            with self.subTest(page=name):
                self.assertNotIn("\u2014", text)
                self.assertNotRegex(text, r"@[A-Z][A-Z0-9_]*@")
                parsed = Structure()
                parsed.feed(text)
                self.assertEqual(parsed.open, [])
                self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
                for link in parsed.links:
                    if link.startswith("./"):
                        path, _, anchor = link.partition("#")
                        target = (ROOT / "docs" / path).read_text(encoding="utf-8")
                        if anchor:
                            self.assertIn(f'id="{anchor}"', target)

    def test_loss_percentages_use_the_step_before(self):
        figure = build_notes.loss_diagram(
            "x", [("total", "Start", ""), ("lost", "Half", 50), ("help", "Half again", 25), ("total", "End", "")], 100, str)
        self.assertEqual(re.findall(r"−([\d.]+)%", figure), ["50.0", "50.0"])
        self.assertIn(">25</text>", figure)

    def test_losses_that_do_not_add_up_are_refused(self):
        power = json.loads((ROOT / "data/dc_power_hierarchy.json").read_text(encoding="utf-8"))
        air = build_notes.flatten(power["archetypes"][0]["tree"])
        build_notes.chip_figure(air, 1.25)
        with self.assertRaisesRegex(ValueError, "add up"):
            build_notes.chip_figure(air | {"chassis_fans": 99}, 1.25)

    def test_unknown_tokens_are_refused(self):
        with self.assertRaises(KeyError):
            build_notes.fill("@NOPE@", {})

    def test_answers_match_the_labels(self):
        hosts = [c for c in INDEX["companies"] if c["role"] == "host"]
        facts = host_facts.resolve(host_facts.load(), INDEX["companies"])
        counts = [row[3] for row in build_notes.ask_rows(hosts, facts)]
        self.assertEqual(counts[0], sum(e["facts"]["meter"]["value"] != "not_found" for e in facts.values()))
        self.assertEqual(counts[3], sum(e["facts"]["pue"]["value"] == "site" for e in facts.values()))
        self.assertEqual(self.pages["questions"].count("<i class=on></i>"), sum(counts))


if __name__ == "__main__":
    unittest.main()
