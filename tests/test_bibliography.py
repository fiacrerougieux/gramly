"""The bibliography lists every paper the repository cites, and its links lead somewhere."""
from __future__ import annotations

import re
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from scripts import bibliography

ROOT = Path(__file__).resolve().parent.parent
ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv[:. ]\s?)(\d{4}\.\d{4,5})(?!\d)", re.I)


# The linked file names these papers, or links another edition, instead of giving the id we list.
NAMED = {"2509.20241": "0.34 Wh", "10.21105/joss.07471": "EcoLogits", "2612.41490": "Desktop RTX 5080", "2604.07345": "Vercellino",
         "2612.11374": "WattGPU+", "2407.00079": "Mooncake", "2612.15475": "CLEER", "2305.05176": "FrugalGPT", "2406.18665": "RouteLLM",
         "2310.12963": "AutoMix", "2605.11603": "GAR", "2306.06502": "Sukprasert", "10.2139/ssrn.4636218": "certificate",
         "2211.02001": "BLOOM", "10.1038/s41586-025-09422-z": "s41586-025-09422-z"}


class Bibliography(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = bibliography.load()
        cls.papers = cls.doc["papers"]
        cls.values = bibliography.values()

    def test_every_arxiv_paper_we_cite_is_listed(self):
        try:
            files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("needs a git checkout")
        known = {p["id"] for p in self.papers} | {p["arxiv"] for p in self.papers if "arxiv" in p} | set(self.doc["_meta"]["not_listed"])
        missing = {}
        for name in files:
            path = ROOT / name
            if path.suffix not in {".md", ".html", ".in", ".py", ".json", ".csv", ".js", ".ts", ".txt"} or not path.is_file():
                continue
            for found in ARXIV.findall(path.read_text(encoding="utf-8", errors="ignore")):
                if found not in known:
                    missing[found] = name
        self.assertEqual(missing, {}, "add these papers to data/bibliography.json with a theme")

    def test_entries_are_complete_and_listed_once(self):
        themes = {t["id"] for t in self.doc["themes"]}
        self.assertEqual([k for k, n in Counter(p["id"] for p in self.papers).items() if n > 1], [])
        for p in self.papers:
            with self.subTest(paper=p["id"]):
                self.assertIn(p["theme"], themes)
                self.assertTrue(p["title"] and p["authors"])
                self.assertLessEqual(len(p["authors"]), p["author_count"])
                self.assertEqual("says" in p, "use" in p)
                self.assertFalse("found" in p and "says" in p, "a paper we use is no longer one to look at")
                self.assertTrue("found" in p or "gist" not in p)
                if "says" in p:
                    self.assertIn(p["kind"], bibliography.KINDS)
                    self.assertIn(NAMED.get(p["id"], p["id"]), (ROOT / p["see"]).read_text(encoding="utf-8"), p["see"])
        self.assertEqual(sorted(p["start"][0] for p in self.papers if "start" in p), list(range(1, 9)))

    def test_page_links_resolve_and_titles_are_escaped(self):
        page = self.values["BIB_CONTENTS"] + self.values["BIB_START"] + self.values["BIB_THEMES"]
        ids = re.findall(r' id="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        for anchor in re.findall(r'href="#([^"]+)"', page):
            self.assertIn(anchor, ids)
        self.assertEqual(page.count('<li id="p-'), self.values["BIB_NOTED"])
        self.assertEqual(self.values["BIB_NOTED"] + self.values["BIB_OTHERS"] + self.values["BIB_FOUND"], len(self.papers))
        for p in self.papers:
            self.assertIn(f'href="{bibliography.link(p)}"', page)
        self.assertIn("&lt;b&gt;", bibliography.short({"id": "1", "title": "<b>", "authors": ["A, B"], "author_count": 1, "year": 2026}))

    def test_bibtex_has_one_unique_key_a_paper(self):
        text = bibliography.bibtex(self.papers)
        keys = re.findall(r"^@\w+\{([^,]+),$", text, re.M)
        self.assertEqual(len(keys), len(self.papers))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(text.count("{"), text.count("}"))

    def test_bibtex_keeps_team_names_whole_and_escapes_symbols(self):
        team = {"id": "2601.00001", "title": "R&D costs", "authors": ["Some Team"], "author_count": 3, "year": 2026, "theme": "answer"}
        text = bibliography.bibtex([team, team])
        self.assertIn(r"title = {{R\&D costs}}", text)
        self.assertIn("author = {{Some Team} and others}", text)
        self.assertIn("{someteam2026costs,", text)
        self.assertIn("{someteam2026costsb,", text)


if __name__ == "__main__":
    unittest.main()
