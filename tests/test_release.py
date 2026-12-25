"""The Conventional Commits version bumper (scripts/release.py)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("release", HERE / "scripts" / "release.py")
release = importlib.util.module_from_spec(_spec)
sys.modules["release"] = release
_spec.loader.exec_module(release)


def _c(subject, body=""):
    return release.parse("0123456789abcdef", subject, body)


class Parsing(unittest.TestCase):
    def test_types_scopes_and_breaking(self):
        c = _c("feat(usage-report): read Cursor logs")
        self.assertEqual((c.type, c.scope, c.desc, c.breaking), ("feat", "usage-report", "read Cursor logs", False))
        self.assertTrue(_c("fix(router)!: rename the score field").breaking)
        self.assertTrue(_c("fix: x", "Details.\n\nBREAKING CHANGE: field renamed").breaking)
        self.assertFalse(_c("Usage report: per-family sizes").conventional)
        self.assertFalse(_c("feature: not a known type").conventional)

    def test_lint_message(self):
        self.assertIsNone(release.lint_message("data(provider-zones): add Memphis (TVA)\n\nbody"))
        self.assertIsNone(release.lint_message("# comment\nfix: something\n"))
        self.assertIsNone(release.lint_message('Merge branch "x"'))
        self.assertIn("not '<type>", release.lint_message("Usage report: per-family sizes"))
        self.assertIn("unknown type", release.lint_message("feature: x"))
        self.assertIn("100", release.lint_message("fix: " + "x" * 120))


class Bumping(unittest.TestCase):
    def test_highest_level_wins(self):
        self.assertEqual(release.bump_for([_c("fix: a"), _c("docs: b")], 1), "patch")
        self.assertEqual(release.bump_for([_c("fix: a"), _c("feat: b")], 1), "minor")
        self.assertEqual(release.bump_for([_c("feat!: a")], 1), "major")
        self.assertEqual(release.bump_for([_c("data: new grid year")], 1), "patch")
        self.assertIsNone(release.bump_for([_c("docs: a"), _c("ci: b"), _c("Old style subject")], 1))

    def test_breaking_is_minor_before_one(self):
        self.assertEqual(release.bump_for([_c("feat!: a")], 0), "minor")

    def test_next_version(self):
        self.assertEqual(release.next_version((0, 3, 0), "minor"), (0, 4, 0))
        self.assertEqual(release.next_version((0, 4, 2), "patch"), (0, 4, 3))
        self.assertEqual(release.next_version((1, 4, 2), "major"), (2, 0, 0))


class Writing(unittest.TestCase):
    def test_changelog_keeps_hand_notes_and_opens_a_new_unreleased(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "CHANGELOG.md"
            f.write_text("# Changelog\n\n## Unreleased\n\n- Hand-written note.\n\n## [0.3.0] - 2026-12-05\n\n- Old.\n")
            notes = release.release_notes([_c("feat(router): a"), _c("fix: b"), _c("feat!: c"), _c("Old subject")])
            with mock.patch.object(release, "CHANGELOG", f):
                release.write_changelog("0.4.0", "2026-12-13", notes)
            text = f.read_text()
        self.assertTrue(text.startswith("# Changelog\n\n## Unreleased\n\n## [0.4.0] - 2026-12-13\n\n- Hand-written note."))
        self.assertIn("### Breaking changes\n\n- c (0123456)", text)
        self.assertIn("### Features\n\n- **router:** a (0123456)\n\n", text)
        self.assertEqual(text.count("- c (0123456)"), 1)
        self.assertIn("### Fixes\n\n- b (0123456)", text)
        self.assertNotIn("Old subject", text)
        self.assertIn("## [0.3.0] - 2026-12-05\n\n- Old.", text)

    def test_version_line_is_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            f, package = Path(d) / "v.py", Path(d) / "package.json"
            f.write_text('x = 1\n__version__ = "0.3.0"\n')
            package.write_text('{\n  "name": "x",\n  "version": "0.3.0",\n  "type": "module"\n}\n')
            with mock.patch.multiple(release, VERSION_FILE=f, PACKAGE_FILE=package):
                self.assertEqual(release.current_version(), (0, 3, 0))
                release.write_version("0.4.0")
                self.assertEqual(release.current_version(), (0, 4, 0))
                self.assertIn('\n  "version": "0.4.0",\n', package.read_text())
                package.write_text("{}")
                with self.assertRaises(SystemExit):
                    release.write_version("0.5.0")

    def test_two_unreleased_headings_stop_the_release(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "CHANGELOG.md"
            f.write_text("# Changelog\n\n## Unreleased\n\n## Unreleased\n\n- Lost note.\n")
            with mock.patch.object(release, "CHANGELOG", f), self.assertRaises(SystemExit) as e:
                release.write_changelog("0.4.0", "2026-12-13", "")
            self.assertIn("found 2", str(e.exception))

    def test_citation_file_is_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "CITATION.cff"
            f.write_text('cff-version: 1.2.0\ntitle: "Gramly"\nversion: "0.6.0"\ndate-released: "2026-12-18"\n')
            with mock.patch.multiple(release, CITATION_FILE=f, README_FILE=Path(d) / "README.md",
                                     METHODOLOGY_FILE=Path(d) / "METHODOLOGY.md"):
                release.write_citation("0.7.0", "2026-12-20")
            text = f.read_text()
        self.assertIn('version: "0.7.0"\n', text)
        self.assertIn('date-released: "2026-12-20"\n', text)
        self.assertIn('title: "Gramly"\n', text)

    def test_archive_doi_names_the_current_version(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "README.md"
            line = "To cite the exact **v0.1.0** archive, use [10.5281/zenodo.1](https://doi.org/10.5281/zenodo.1). Next."
            f.write_text(line)
            with mock.patch.object(release, "README_FILE", f), mock.patch.object(release, "current_version", lambda: (0, 2, 0)):
                self.assertEqual(release.main(["--doi", "10.5281/zenodo.22"]), 0)
                self.assertEqual(f.read_text(), line.replace("0.1.0", "0.2.0").replace("zenodo.1", "zenodo.22"))
                with self.assertRaises(SystemExit):
                    release.write_doi("zenodo.22")
                f.write_text("no citation")
                with self.assertRaises(SystemExit):
                    release.write_doi("10.5281/zenodo.22")


class ReleaseOrder(unittest.TestCase):
    """--write commits and tags only after the rebuild and the tests pass."""

    def release(self, *args, fails=None):
        calls = []

        def git(*a):
            calls.append(a[0])
            return ""

        def verify(*commands):
            calls.extend(c[0] for c in commands)
            return fails not in [c[0] for c in commands]

        with mock.patch.multiple(release, git=git, verify=verify, last_tag=lambda: "v0.3.0",
                                 commits_since=lambda tag: [_c("fix: a")], current_version=lambda: (0, 3, 0),
                                 write_changelog=mock.DEFAULT, write_version=mock.DEFAULT, write_citation=mock.DEFAULT):
            return release.main(["--write", *args]), calls[1:]

    def test_order(self):
        steps = ["scripts/regenerate.py", "scripts/no_network.py", "add", "commit", "scripts/release_check.py", "tag"]
        self.assertEqual(self.release(), (0, steps))
        self.assertEqual(self.release("--no-tag"), (0, steps[:-1]))

    def test_a_failure_stops_before_the_commit_or_the_tag(self):
        self.assertEqual(self.release(fails="scripts/no_network.py"),
                         (1, ["scripts/regenerate.py", "scripts/no_network.py"]))
        rc, calls = self.release(fails="scripts/release_check.py")
        self.assertEqual((rc, "tag" in calls), (1, False))

    def test_verify_hides_provider_keys_and_stops_at_the_first_failure(self):
        show = ("-c", "import os,sys; sys.exit('X_API_KEY' in os.environ)")
        with mock.patch.dict("os.environ", {"X_API_KEY": "k"}):
            self.assertTrue(release.verify(show))
            self.assertFalse(release.verify(("-c", "raise SystemExit(1)"), ("no such file",)))


if __name__ == "__main__":
    unittest.main()
