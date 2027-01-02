"""Checks for the page about number formats."""
import re
import unittest

from scripts import bits


class BitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.values = bits.rows(), bits.values()

    def test_what_the_page_says_about_each_model(self):
        qwen = [bits.measured(self.data, bits.QWEN, g) for g in bits.GROUPS]
        llama = [bits.measured(self.data, bits.LLAMA, g) for g in bits.GROUPS]
        self.assertEqual([r > 1 for r in qwen], [True, True, False, False, False, False])  # "between 16 and 32"
        self.assertLess(max(llama), 1)  # "at every load"
        self.assertAlmostEqual(qwen[0], 8.421 / 6.457, places=3)

    def test_our_estimate_always_predicts_a_saving(self):
        """If this fails the estimator has changed, and the section on our estimates needs rewriting."""
        for model in bits.GPUS:
            for group in bits.GROUPS:
                self.assertLess(bits.estimated(model, group), 1)

    def test_bars_stay_inside_the_chart_and_stripes_mean_more(self):
        for name in ("FIG_BITS_LOAD", "FIG_BITS_OURS"):
            bars = re.findall(r'<i class="(\w+)" style="--v:([\d.]+)"></i><span><span class="sr">[^<]+</span>(\d+)%', self.values[name])
            self.assertEqual(len(bars), 2 * len(bits.GROUPS))
            for style, share, percent in bars:
                self.assertTrue(0 < float(share) <= 1)
                self.assertEqual(style == "lost", int(percent) > 100)

    def test_every_listing_is_counted(self):
        listed, _ = bits.labels()
        self.assertEqual(set(listed), {"4", "8", "16", "unknown"})
        self.assertEqual(sum(listed.values()), self.values["BITS_LISTED"])

    def test_a_missing_run_is_an_error(self):
        with self.assertRaises(ValueError):
            bits.reading(self.data, bits.LLAMA, "B200", "bf16", 4, 8)


if __name__ == "__main__":
    unittest.main()
