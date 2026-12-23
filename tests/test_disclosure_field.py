from pathlib import Path
import unittest

from scripts.check_disclosure import disclosed


class DisclosureFieldTests(unittest.TestCase):
    def test_requires_one_explicit_answer(self):
        template = (Path(__file__).resolve().parents[1] / ".github/pull_request_template.md").read_text()
        self.assertFalse(disclosed(template))
        for answer in ("none", "Codex helped write tests"):
            self.assertTrue(disclosed(template.replace("AI assistance: ", "AI assistance: " + answer)))
        for body in ("", "AI assistance:\r\n## Checklist", "<!-- AI assistance: none -->",
                     "AI assistance: TBD", "AI assistance: none\nAI assistance: Codex"):
            self.assertFalse(disclosed(body))
