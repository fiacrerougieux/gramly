"""Buyer log and receipt fixtures only. No live requests, service data or raw IDs."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts import review_receipts as check

BASE = check.ROOT / "fixtures/usage/reporting"


class ReceiptLedger(unittest.TestCase):
    def setUp(self):
        self.activity, _ = check.load(BASE / "activity.jsonl", "activity")
        self.receipts, _ = check.load(BASE / "receipts.jsonl", "receipt")

    def test_retries_splits_and_idle_balance(self):
        data = check.review(self.activity, self.receipts)
        self.assertEqual((data["tasks"], data["attempts"], data["non_success"]), (1, 2, 1))
        self.assertEqual(data["incomplete_placement"], 0)
        self.assertEqual(data["electricity"][0]["energy_wh"], 60)
        unit, = data["services"]
        self.assertEqual((unit["input_tokens"], unit["output_tokens"]), (500, 100))
        self.assertIsNone(unit["cache_read_tokens"])
        self.assertEqual(unit["missing_cache"], 1)
        window, = data["windows"]
        self.assertEqual((window["assigned_wh"], window["idle_wh"], window["unassigned_wh"]), (60, 40, 0))
        for r, wh in zip(self.receipts, (25, 75), strict=True):
            r.update(idle_rule="full", energy_wh=wh, locations=[], locations_complete=False)
            r["window"]["idle_wh"] = None
            check.validate(r, "receipt")
        result = check.review(self.activity, self.receipts[:1])
        self.assertEqual((result["missing_energy"], result["incomplete_placement"]), (1, 2))
        self.assertEqual(result["windows"][0]["unassigned_wh"], 75)
        self.assertEqual(check.review(self.activity, self.receipts)["windows"][0]["assigned_wh"], 100)

    def test_corrected_measurements_are_not_added(self):
        initial = self.receipts[0]
        update = dict(initial, revision=2, correction_of=1, energy_wh=30, basis="measured",
                      idle_rule="full", scope="facility", locations=[], locations_complete=False)
        del update["window"]
        check.validate(update, "receipt")
        result = check.review(self.activity, [update, initial])
        self.assertEqual((result["receipts"], result["corrections"]), (1, 1))
        self.assertEqual(result["electricity"][0]["energy_wh"], 30)
        self.assertFalse(result["windows"])
        self.assertEqual(result["invoice_coverage"], "unknown")
        modelled = dict(update, scope="gpu", basis="modelled", revision=1, correction_of=None,
                        attempt_id="demo-2", input_tokens=300, output_tokens=100, outcome="success",
                        cache_read_tokens=60, cache_write_tokens=0)
        check.validate(modelled, "receipt")
        result = check.review(self.activity, [initial, modelled])
        self.assertEqual({row["scope"] for row in result["electricity"]}, {"gpu", "it"})

    def test_reject_bad_records_and_ambiguous_boundaries(self):
        r = self.receipts[1]
        for patch in [
            dict(ended_utc="2026-11-10T07:00:00Z"), dict(ended_utc="2026-11-31T08:00:00Z"),
            dict(input_tokens=-1), dict(input_tokens=True), dict(scope="gpu", pue=1.2),
            dict(scope="facility", pue=1), dict(scope="unknown"), dict(basis="modelled"),
            dict(cache_write_tokens=280), dict(utilisation=1.1), dict(energy_wh=None),
            dict(energy_wh=float("nan")), dict(method_version=""), dict(hardware="x" * 161),
            dict(revision=2), dict(uncertainty_wh=-1), dict(idle_rule="full"),
            dict(window={**r["window"], "idle_wh": 101}), dict(window={**r["window"], "share": .4}),
            dict(locations=[]), dict(locations=r["locations"] * 2),
            dict(locations=r["locations"][1:]),
            dict(locations=[dict(region="site", grid_zone="A", energy_wh=46)], locations_complete=False),
            dict(locations=[dict(region="site", grid_zone=None, energy_wh=45)]),
            dict(locations=[dict(region="site", grid_zone="A", energy_wh=None)]),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check.validate({**r, **patch}, "receipt")
        for patch in [dict(task_id=""), dict(prompt="private"), dict(input_tokens=2**53),
                      dict(cache_read_tokens=-1), dict(started_utc="2026-11-10T00:00:00+03:00")]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check.validate({**self.activity[0], **patch}, "activity")

    def test_conflicting_attempts_meter_overallocation_and_missing_links(self):
        a, b = self.receipts
        excessive = deepcopy(b)
        excessive["window"]["share"] = 1
        inconsistent = deepcopy(b)
        inconsistent["window"]["driver"] = "new"
        for receipts in ([a, a], [a, excessive], [a, inconsistent], [dict(a, revision=2)],
                         [dict(a, account="different")], [dict(a, endpoint="different")],
                         [dict(a, attempt_id="absent")], [dict(a, output_tokens=10)],
                         [dict(a, ended_utc="2025-01-01T00:00:00Z")]):
            with self.subTest(receipts=receipts), self.assertRaises(ValueError):
                check.review(self.activity, receipts)
        with self.assertRaisesRegex(ValueError, "Duplicate attempt"):
            check.review(self.activity * 2, self.receipts)
        exclusive = dict(a, basis="measured", evidence_ref=b["window"]["id"])
        for records in ([exclusive, exclusive], [exclusive, b]):
            with self.assertRaises(ValueError):
                check.pools(records)

    def test_cli_and_private_errors(self):
        for args, expected in (([], 0), (["--receipts", str(BASE / "receipts.jsonl")], 2)):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(check.main(["--activity", str(BASE / "activity.jsonl"), *args]), 0)
            totals = json.loads(out.getvalue())
            self.assertEqual(totals["receipts"], expected)
            self.assertEqual(len(totals["sha256"]["activity"]), 64)
            self.assertNotIn("demo-1", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "invalid.jsonl"
            for text in ('{"user":"private-text"}', '{"schema":"a","schema":"b"}', '[]', '{}', '', '{'):
                target.write_text(text, encoding="utf-8")
                with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(check.main(["--activity", str(target)]), 1)
                self.assertFalse(out.getvalue())
                self.assertNotIn("private-text", err.getvalue())
                self.assertIn("Could not reconcile", err.getvalue())
