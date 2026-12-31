"""docs/factors/v1.json must reproduce Gramly's own estimates and say how closely."""
import json
import unittest
from pathlib import Path

import token_carbon as tc
from scripts import build_factors as factors

DATA = json.loads((Path(__file__).resolve().parents[1] / "docs/factors/v1.json").read_text(encoding="utf-8"))


def published_formula(f, prompt, cached, output):
    """The formula as the file and USAGE.md state it."""
    names = {**f, "p": prompt / 1000, "c": cached / 1000, "o": output / 1000}
    return eval(DATA["formula"].removeprefix("wh = "), {"__builtins__": {}}, names)  # noqa: S307


class Factors(unittest.TestCase):
    def test_file_is_current(self):
        self.assertEqual(factors.main(["--check"]), 0)

    def test_formula_matches_gramly_on_requests_it_was_not_fitted_to(self):
        for model in ("anthropic/claude-opus-5.5", "deepseek/deepseek-r1", "openai/gpt-oss-120b", "qwen/qwen3-8b"):
            row = DATA["models"][model]
            for request in ((1_300, 0, 900), (45_000, 40_000, 300), (120_000, 20_000, 1_200)):
                with self.subTest(model=model, request=request):
                    low, mid, high = factors.estimate(model, *request)
                    self.assertLessEqual(abs(published_formula(row["wh"], *request) / mid - 1), (row["fit_error_pct"] + 2) / 100)
                    self.assertGreaterEqual(low / mid, row["range"][0] * 0.95)
                    self.assertLessEqual(high / mid, row["range"][1] * 1.05)

    def test_a_flat_figure_per_token_would_be_wrong(self):
        f = DATA["models"]["deepseek/deepseek-r1"]["wh"]
        self.assertGreater(published_formula(f, 100_000, 0, 1_000), 7 * published_formula(f, 1_000, 0, 1_000))

    def test_range_for_unknown_load_covers_every_scenario(self):
        low, high = DATA["any_load"]
        for _, _, lo, hi, _ in tc.LOAD_SCENARIOS:
            self.assertLessEqual(low, lo / tc.IDLE_OVERHEAD_MID * 1.05)
            self.assertGreaterEqual(high, hi / tc.IDLE_OVERHEAD_MID * 0.95)

    def test_aliases_and_every_row_are_usable(self):
        for target in DATA["aliases"].values():
            self.assertIn(target, tc.MODELS)
        for name, row in {**DATA["models"], **DATA["unlisted"]}.items():
            with self.subTest(name):
                self.assertTrue(all(v >= 0 for v in row["wh"].values()))
                self.assertGreater(row["wh"]["output"], 0)
                self.assertLess(row["range"][0], 1)
                self.assertGreater(row["range"][1], 1)


if __name__ == "__main__":
    unittest.main()
