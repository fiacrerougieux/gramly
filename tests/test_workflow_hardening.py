"""Workflow hardening (review group 5): pinned actions and packages, split permissions, bot commit lint.

Reads the workflow files as text so it needs no YAML library in CI.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release  # noqa: E402

WORKFLOWS = ROOT / ".github" / "workflows"
WATCH = WORKFLOWS / "disclosure-watch.yml"


def _jobs(text: str) -> dict[str, str]:
    """Split a workflow's text into its jobs, keyed by job id (two-space indent under 'jobs:')."""
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


class TestPinnedActions(unittest.TestCase):
    def test_every_action_is_pinned_to_a_commit(self):
        for wf in sorted(WORKFLOWS.glob("*.yml")):
            for line in wf.read_text().splitlines():
                m = re.search(r"uses:\s*([^\s#]+)", line)
                if not m or m[1].startswith("./"):
                    continue
                with self.subTest(workflow=wf.name, action=m[1]):
                    self.assertRegex(m[1], r"@[0-9a-f]{40}$", "pin to a full commit SHA")
                    self.assertRegex(line, r"#\s*v\d", "name the release the SHA stands for")

    def test_node_is_not_end_of_life(self):
        ci = (WORKFLOWS / "ci.yml").read_text()
        versions = re.findall(r'node-version:\s*"(\d+)"', ci)
        self.assertTrue(versions)
        for v in versions:
            self.assertNotIn(int(v), (16, 18, 20, 21, 23), "end-of-life Node release")
            self.assertEqual(int(v) % 2, 0, "odd Node releases never become LTS")

    def test_every_workflow_has_permissions_concurrency_and_job_timeouts(self):
        for wf in sorted(WORKFLOWS.glob("*.yml")):
            text = wf.read_text()
            with self.subTest(workflow=wf.name):
                self.assertRegex(text, r"(?m)^permissions:", "declare top-level permissions")
                self.assertRegex(text, r"(?m)^concurrency:", "declare top-level concurrency")
                jobs = _jobs(text)
                self.assertTrue(jobs)
                for name, body in jobs.items():
                    with self.subTest(workflow=wf.name, job=name):
                        self.assertRegex(body, r"(?m)^    timeout-minutes:\s*\d+$", "declare job timeout-minutes")

    def test_editing_a_description_reruns_only_its_own_check(self):
        edited = [wf.name for wf in WORKFLOWS.glob("*.yml") if re.search(r"types:.*\bedited\b", wf.read_text())]
        self.assertEqual(edited, ["pr-description.yml"])
        self.assertIn("scripts/check_disclosure.py", (WORKFLOWS / "pr-description.yml").read_text())

    def test_usage_refresh_saves_only_when_something_changed(self):
        jobs = _jobs((WORKFLOWS / "refresh-volumes.yml").read_text())
        self.assertIn("if git diff --quiet; then", jobs["refresh"])
        self.assertRegex(jobs["record"], r"if: env\.CHANGED == 'true'\n        run: \|\n          git apply")

    def test_every_checkout_disables_persisted_credentials(self):
        for wf in sorted(WORKFLOWS.glob("*.yml")):
            text = wf.read_text()
            for name, body in _jobs(text).items():
                checkouts = list(re.finditer(r"uses:\s*actions/checkout@", body))
                for m in checkouts:
                    snippet = body[m.start():m.start() + 300]
                    with self.subTest(workflow=wf.name, job=name):
                        self.assertIn("persist-credentials: false", snippet)

    def test_no_direct_event_interpolation_in_run_blocks(self):
        for wf in sorted(WORKFLOWS.glob("*.yml")):
            text = wf.read_text()
            for block in re.findall(r"(?m)^\s+run:\s*(?:\|\n((?:[ \t]+.*\n?)*)|(.+))$", text):
                script = block[0] or block[1]
                with self.subTest(workflow=wf.name):
                    self.assertNotRegex(script, r"\$\{\{\s*github\.event\.", "pass event fields via env:, not run:")


class TestDisclosureWatch(unittest.TestCase):
    def setUp(self):
        self.text = WATCH.read_text()
        self.jobs = _jobs(self.text)

    def test_default_token_has_no_permissions(self):
        self.assertRegex(self.text, r"(?m)^permissions: \{\}$")

    def test_key_and_fetching_run_read_only(self):
        watch = self.jobs["watch"]
        self.assertIn("secrets.ANTHROPIC_API_KEY", watch)
        self.assertIn("watch_disclosure.py", watch)
        self.assertRegex(watch, r"permissions:\n\s+contents: read\n")
        self.assertNotIn(": write", watch)
        self.assertIn("persist-credentials: false", watch)

    def test_write_job_holds_no_secret_and_runs_no_repo_code(self):
        pr = self.jobs["record"]
        self.assertIn("contents: write", pr)
        self.assertIn("issues: write", pr)
        self.assertNotIn("pull-requests: write", self.text)  # the repository setting blocks it
        self.assertNotIn("secrets.", pr)
        self.assertNotIn("python", pr)
        self.assertNotIn("pip ", pr)

    def test_sdk_install_is_hash_locked(self):
        self.assertNotRegex(self.text, r"pip install[^\n]*\banthropic\b")
        self.assertIn("--require-hashes -r scripts/requirements-watch.txt", self.text)
        req = (ROOT / "scripts" / "requirements-watch.txt").read_text()
        pins = re.findall(r"(?m)^([A-Za-z0-9_.-]+)==([^\s\\]+)", req)
        self.assertIn("anthropic", {n for n, _ in pins})
        blocks = re.split(r"(?m)^(?=[A-Za-z0-9_.-]+==)", req)[1:]
        self.assertEqual(len(blocks), len(pins))
        for block in blocks:
            with self.subTest(package=block.split("==")[0]):
                self.assertIn("--hash=sha256:", block)

    def test_install_step_does_not_see_the_key(self):
        steps = re.split(r"\n      - ", self.jobs["watch"])
        install = [s for s in steps if "requirements-watch.txt" in s]
        self.assertEqual(len(install), 1)
        self.assertNotIn("ANTHROPIC_API_KEY:", install[0])

    def test_page_text_cannot_notify_people(self):
        self.assertIn("sed 's/@/@", self.jobs["record"])

    def test_bot_commit_and_pr_title_pass_the_commit_lint(self):
        for key in ("TITLE",):
            m = re.search(rf'(?m)^\s+{key}:\s*"([^"]+)"', self.text)
            self.assertIsNotNone(m, key)
            with self.subTest(field=key, value=m[1]):
                self.assertIsNone(release.lint_message(m[1]))

    def test_old_bot_subject_would_fail(self):
        self.assertIsNotNone(release.lint_message("Disclosure watch: refresh page fingerprints"))


if __name__ == "__main__":
    unittest.main()
