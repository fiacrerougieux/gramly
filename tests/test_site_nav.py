"""The menu on every page comes from one list (scripts/site_nav.py)."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import site_nav

DOCS = site_nav.DOCS


class SiteNav(unittest.TestCase):
    def test_every_page_is_in_the_menu(self):
        """A new page must be added to GROUPS, or nobody can find it."""
        real = {p.relative_to(DOCS).with_suffix("").as_posix() for p in DOCS.rglob("*.html")
                if 'http-equiv="refresh"' not in p.read_text(encoding="utf-8")}
        self.assertEqual(real - {"pages"}, set(site_nav.PAGES))
        self.assertEqual(sum(len(g.pages) for g in site_nav.GROUPS), len(site_nav.PAGES))

    def test_only_the_open_page_lists_its_sections(self):
        menu = site_nav.menu("lab/label")
        self.assertIn('<a href="../lab/label.html" aria-current="page">Compare providers</a><ul><li><a href="#sec-gen">', menu)
        self.assertEqual(menu.count('href="#'), 1 + len(site_nav.PAGES["lab/label"].sections))
        self.assertIn('<a href="./pages.html" aria-current="page">All pages</a>', site_nav.menu("pages"))
        with self.assertRaises(KeyError):
            site_nav.menu("missing")

    def test_all_pages_describes_each_page(self):
        page = (DOCS / "pages.html").read_text(encoding="utf-8").split("<main>", 1)[1]
        for p in site_nav.PAGES.values():
            self.assertIn(f'<li><a href="./{p.path}.html">{p.label}</a><span>{p.about}</span></li>', page)

    def test_check_finds_a_stale_menu_and_write_repairs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            path.write_text("old", encoding="utf-8")
            with mock.patch.object(site_nav, "render", return_value={path: "new"}), \
                    mock.patch.object(site_nav, "ROOT", Path(tmp)), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(site_nav.main(["--check"]), 1)
                self.assertIn("page.html", err.getvalue())
                self.assertEqual(site_nav.main([]), 0)
                self.assertEqual(path.read_text(encoding="utf-8"), "new")
                self.assertEqual(site_nav.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
