import copy
import json
import unittest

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

    def test_wrong_claims_are_caught(self):
        good = ("On 21 busy server runs defaults averaged 3.8 times the reading (95% interval 2.4 to 6.0), 1/21 in band. "
                "About 439 of 645 hours had no requests, so it was about 30 times too low. 15 of 17 models fell short.")
        self.assertEqual(headline.problems("page", good, self.data), [])
        for old, new in (("3.8", "3.9"), ("2.4 to", "2.1 to"), ("21 busy", "18 busy"), ("1/21", "2/21"), ("439", "440"),
                         ("30 times", "20 times"), ("15 of 17", "14 of 17"), ("fell short", "are confident picks")):
            with self.subTest(new):
                self.assertTrue(headline.problems("page", good.replace(old, new), self.data))

    def test_comparison_signs_in_code_do_not_hide_a_claim(self):
        text = "if x < 0.99: defaults averaged 3.8 times the reading (95% interval 2.1 to 6.0) -> <b>None</b>"
        self.assertTrue(headline.problems("page", text, self.data))

    def test_changed_results_flag_every_page_that_states_them(self):
        moved = copy.deepcopy(self.data)
        moved["busy"]["interval_95"] = [1.0, 9.0]
        for name in ("README.md", "METHODOLOGY.md", "docs/research.html", "token_carbon.py"):
            with self.subTest(name):
                self.assertTrue(headline.problems(name, (headline.ROOT / name).read_text(encoding="utf-8"), moved))


if __name__ == "__main__":
    unittest.main()
