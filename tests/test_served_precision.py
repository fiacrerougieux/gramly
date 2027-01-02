"""The precision we assume when nobody states one, and the host counts behind it."""
import json
from pathlib import Path
import unittest

from scripts import refresh_served_precision as served
import token_carbon as tc

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data" / "served_precision.json").read_text(encoding="utf-8"))


class AssumedPrecisionTests(unittest.TestCase):
    def test_rule_by_model(self):
        for model, expected in {
            "openai/gpt-oss-120b": ("fp4", "model_native", 4, True),
            "meta-llama/llama-3.3-70b-instruct": ("fp8", "typical_host", 8, True),
            "meta-llama/llama-3.1-8b-instruct": (None, "default_16bit", 16, False),
            "anthropic/claude-sonnet-4.5": (None, "default_16bit", 16, False),
            None: (None, "default_16bit", 16, False),
        }.items():
            with self.subTest(model=model):
                self.assertEqual(tc.assumed_precision(model), expected)

    def test_host_counts_support_the_cut_off(self):
        large, small = {"low": 0, "16": 0}, {"low": 0, "16": 0}
        for model, counts in DATA["models"].items():
            size = tc.MODELS.get(tc.resolve_model_id(model))
            if size:
                side = large if size[0] > tc.SERVED_16BIT_MAX_B else small
                side["low"] += counts.get("4", 0) + counts.get("8", 0)
                side["16"] += counts.get("16", 0)
        self.assertGreater(large["low"], 5 * large["16"])
        self.assertGreaterEqual(small["16"], small["low"])

    def test_totals_add_up(self):
        for bits, total in DATA["endpoints_by_bits"].items():
            self.assertEqual(total, sum(c.get(bits, 0) for c in DATA["models"].values()))

    def test_count_keeps_unknown_names_apart(self):
        rows = [{"quantization": "fp8"}, {"quantization": "nvfp4"}, {"quantization": "mystery"}, {}]
        self.assertEqual(served.count(rows), {"4": 1, "8": 1, "unstated": 2})
        self.assertEqual(served.build({"a/b": rows, "c/d": []}, "2027-01-02")["models"], {"a/b": served.count(rows)})

    def test_unstated_sits_at_8_bit_with_room_for_16(self):
        gen = {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "Together",
               "tokens_prompt": 1500, "tokens_completion": 500}
        unstated = tc.footprint(dict(gen), offline=True)
        wh = {q: tc.footprint(dict(gen), offline=True, quantization=q) for q in ("fp8", "bf16")}
        self.assertEqual(unstated.provenance["quant_source"], "typical_host")
        self.assertAlmostEqual(unstated.energy_wh, wh["fp8"].energy_wh)
        self.assertGreater(unstated.energy_wh_high, wh["fp8"].energy_wh_high)
        self.assertGreater(unstated.energy_wh_high, wh["bf16"].energy_wh)


if __name__ == "__main__":
    unittest.main()
