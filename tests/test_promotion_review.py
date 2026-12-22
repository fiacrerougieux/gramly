import unittest

from scripts import promotion_review as review


class PromotionReviewTests(unittest.TestCase):
    def test_review_and_inventories_reproduce(self):
        for path, expected in review.artifacts().items():
            self.assertEqual(path.read_text(encoding="utf-8"), expected, path.name)

    def test_comparisons_use_matching_controls(self):
        results = review.batch.study()
        rows = review.comparisons(results)
        self.assertEqual(len(rows), 7)
        both = {r["sample"]: r for r in rows if r["fit"] == "both"}
        self.assertEqual(both["dense"]["hits_delta"], -4)
        self.assertGreater(both["dense"]["bias_delta"], 0)
        self.assertLess(both["pooled"]["bias_delta"], 0)
        results["dense"]["both"]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            review.comparisons(results)
