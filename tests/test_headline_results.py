import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import headline_results as headline


class HeadlineResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(headline.DATA.read_text(encoding="utf-8"))

    def test_file_and_pages_agree(self):
        self.assertEqual(headline.main(["--check"]), 0)

    def test_run_sets_are_nested(self):
        rows = headline.power.load()
        self.assertEqual(sum(bool(r["in_frozen_18"]) for r in rows), self.data["frozen_18"]["runs"])
        self.assertLess(self.data["frozen_18"]["runs"], self.data["busy"]["runs"])

    def test_failed_replay_cannot_publish_a_headline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "headline.json"
            path.write_text("preserved", encoding="utf-8")
            for status in ("headline_changed", "report_changed", "inputs_changed", "mismatch"):
                with self.subTest(status), mock.patch.object(headline, "DATA", path), \
                        mock.patch.object(headline.routing_audit, "verify_manifest", return_value={"status": status}), \
                        mock.patch("sys.stderr") as stderr:
                    self.assertEqual(headline.main(["--write"]), 1)
                    self.assertIn(status, str(stderr.write.call_args_list))
                    self.assertEqual(path.read_text(encoding="utf-8"), "preserved")

    def test_frozen_comparison_and_paired_rule(self):
        good = ("<span>1 of 18</span> meter readings. The leader overlaps every alternative for 17 models. "
                "17 of 17 models have no pick under the 0.85 decision threshold.")
        self.assertFalse(headline.problems("page", good, self.data))
        for before, after in (("1 of 18", "1 of 21"), ("1 of 18", "3 of 18"), ("0.85", "0.80"),
                              ("for 17", "for 15")):
            with self.subTest(after):
                self.assertTrue(headline.problems("page", good.replace(before, after), self.data))

    def test_wrong_claims_are_caught(self):
        good = ("On 21 busy server runs estimates before fleet idle averaged 3.8 times the reading (95% interval 2.4 to 6.0), 1/21 in band. "
                "About 439 of 645 hours had no requests, so it was about 40 times too low. 17 of 17 models fell short.")
        self.assertEqual(headline.problems("page", good, self.data), [])
        for old, new in (("3.8", "3.9"), ("2.4 to", "2.1 to"), ("21 busy", "18 busy"), ("1/21", "2/21"), ("439", "440"),
                         ("40 times", "20 times"), ("1/21 in band", "our range contained 2 of the 21 readings"), ("17 of 17", "14 of 17"), ("fell short", "are confident picks")):
            with self.subTest(new):
                self.assertTrue(headline.problems("page", good.replace(old, new), self.data))

    def test_right_number_wrong_boundary_or_causal_claim_fails(self):
        for claim in ("Our default averaged 3.8 times the measured energy.",
                      "On 21 busy server runs they averaged about 4× the meter.",
                      "Load decides the direction of the error.",
                      "Subtracting the baseline shows only what the requests added."):
            self.assertTrue(headline.problems("page", claim, self.data))

    def test_comparison_signs_in_code_do_not_hide_a_claim(self):
        text = "if x < 0.99: estimates before fleet idle averaged 3.8 times the reading (95% interval 2.1 to 6.0) -> <b>None</b>"
        self.assertTrue(headline.problems("page", text, self.data))

    def test_changed_results_flag_every_page_that_states_them(self):
        moved = copy.deepcopy(self.data)
        moved["busy"]["interval_95"] = [1.0, 9.0]
        for name in ("README.md", "METHODOLOGY.md", "docs/research.html", "token_carbon.py"):
            with self.subTest(name):
                self.assertTrue(headline.problems(name, (headline.ROOT / name).read_text(encoding="utf-8"), moved))


if __name__ == "__main__":
    unittest.main()
