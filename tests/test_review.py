"""The offline worksheet must agree with both Python exports and its hosted version."""
import base64
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import report
from scripts import build_review, review_receipts
from scripts.build_disclosure_index import validate_against_schema


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "fixtures/usage/reporting"


class ScriptBlocks(HTMLParser):
    """Collect (attributes, text) for each script element, as a browser would split them."""

    def __init__(self, html):
        super().__init__()
        self.blocks = []
        self.open = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.open = True
            self.blocks.append((dict(attrs), ""))

    def handle_endtag(self, tag):
        if tag == "script":
            self.open = False

    def handle_data(self, data):
        if self.open:
            attrs, text = self.blocks[-1]
            self.blocks[-1] = (attrs, text + data)


class ReviewTests(unittest.TestCase):
    def test_packaged_template_is_current(self):
        self.assertEqual(build_review.main(["--check"]), 0)
        template = build_review.template()
        self.assertEqual(template.count("__CSP__"), 1)
        self.assertNotIn('src="', template)
        for name in ("review.css", "reconciliation.js", "review.js"):
            self.assertIn((ROOT / "docs" / name).read_text(encoding="utf-8"), template)

    def test_statement_schema(self):
        schema = json.loads((ROOT / "docs/reporting/statement.schema.json").read_text(encoding="utf-8"))
        statement = json.loads((DEMO / "statement.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_against_schema(statement, schema), [])
        for patch in (dict(coverage="partial"), dict(example="false"), dict(unit="Wh"),
                      dict(lines=[]), dict(period="2026-00"), dict(extra_field=True)):
            self.assertTrue(validate_against_schema({**statement, **patch}, schema))
        for patch in (dict(kg=35), dict(kg="-2"), dict(kg="2.1234567"), dict(kind="broader"),
                      dict(account="  "), dict(reference="\t"), dict(prompt="never store this")):
            self.assertTrue(validate_against_schema({**statement, "lines": [{**statement["lines"][0], **patch}]}, schema))

    def test_standalone_has_one_hashed_script_and_no_markup_from_data(self):
        attack = "</script><script>alert(1)</script>&\u2028\u2029"
        html = report.render_procurement_review({"supplier": attack})
        self.assertNotIn(attack, html)
        self.assertEqual(html.count("<script>"), 1)
        self.assertNotIn("__CSP__", html)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("script-src 'unsafe-inline'", html)
        blocks = ScriptBlocks(html).blocks
        script, = (text for attrs, text in blocks if not attrs)
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", html)
        data, = (text for attrs, text in blocks
                 if attrs == {"type": "application/json", "id": "procurement-data"})
        self.assertEqual(json.loads(data)["supplier"], attack)

    @unittest.skipUnless(shutil.which("node"), "Node.js required to run the worksheet logic")
    def test_browser_method_and_real_cli_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(report.main([
                    "--no-discovery", "--openrouter-csv", str(ROOT / "fixtures/usage/openrouter/activity.csv"),
                    "--no-cache", "--yes", "--quiet", "--procurement", "--out", str(out)]), 0)
            proc = json.loads((out / "procurement_summary.json").read_text(encoding="utf-8"))
            html = (out / "procurement_review.html").read_text(encoding="utf-8")
            self.assertEqual(html, report.render_procurement_review(proc))
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(review_receipts.main([
                    "--activity", str(DEMO / "activity.jsonl"), "--receipts", str(DEMO / "receipts.jsonl")]), 0)
            command = subprocess.run(["node", "tests/reconciliation.cjs"], cwd=ROOT, capture_output=True,
                                     input=json.dumps({"proc": proc, "receipts": json.loads(buf.getvalue())}),
                                     encoding="utf-8", timeout=30)
            self.assertEqual(command.returncode, 0, command.stderr)
            rows = list(csv.DictReader(io.StringIO(command.stdout)))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(None not in row and None not in row.values() for row in rows))
            self.assertEqual(rows[0]["supplier"], "'@supplier\"")
            self.assertEqual(rows[0]["invoice_ref"], "' =SUM(1,2)")
            self.assertEqual(rows[1]["service"], "'+value")
            self.assertEqual(rows[1]["kind"], "broader")
            self.assertEqual(rows[1]["reference"], """' =HYPERLINK("example",1)""")
            self.assertEqual(rows[1]["kg"], "")
            self.assertEqual(rows[-1]["covered_kg"], "60")
            self.assertEqual(rows[-1]["row"], "result")
            self.assertEqual(rows[-1]["break_even_g_per_1000"], "20")
            self.assertEqual(rows[-1]["status"], "needs_evidence")


if __name__ == "__main__":
    unittest.main()
