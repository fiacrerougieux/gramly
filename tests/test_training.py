"""Offline tests for the amortised-training line (data/training.json). Run: python3 -m unittest test_training -v"""
import unittest
from unittest import mock

import token_carbon as tc

T = tc.TRAINING


class TrainingDataTests(unittest.TestCase):
    def test_every_entry_is_a_catalogue_model_with_a_source(self):
        for slug, e in T["models"].items():
            with self.subTest(model=slug):
                self.assertIn(slug, tc.MODELS)
                self.assertIn(e["class"], T["_meta"]["lifetime_tokens"])
                base = T["models"][e["same_as"]] if "same_as" in e else e
                self.assertNotIn("same_as", base, "same_as must point at a full entry")
                self.assertTrue(base["src"].startswith("https://"))
                self.assertTrue(base["scope"])
                self.assertTrue(base.get("tco2e") is not None or base.get("gpu_hours"), "needs tCO2e or hours")

    def test_lifetime_bands_are_ordered(self):
        for cls, n in T["_meta"]["lifetime_tokens"].items():
            self.assertTrue(n[0] < n[1] < n[2], cls)
        d = T["_meta"]["dev_mult"]
        self.assertTrue(1.0 == d[0] < d[1] < d[2])


class TrainingViewTests(unittest.TestCase):
    def test_derived_numerator_shows_its_arithmetic(self):
        e = T["models"]["openai/gpt-oss-120b"]
        self.assertAlmostEqual(tc.training_tco2e(e), 2.1e6 * 0.7 * 1.2 * 0.39 / 1000, places=6)

    def test_gpt_oss_matches_the_report(self):
        # reports/Amortised model training per token.md: 0.0007 / 0.004 / 0.075 g per 1,000 tokens
        v = tc.training_view("openai/gpt-oss-120b", 1000)
        self.assertAlmostEqual(v["g_low"], 0.000688, delta=0.00005)
        self.assertAlmostEqual(v["g_mid"], 0.0042, delta=0.0003)
        self.assertAlmostEqual(v["g_high"], 0.075, delta=0.005)
        self.assertLess(v["g_low"], v["g_mid"])
        self.assertLess(v["g_mid"], v["g_high"])

    def test_linear_in_tokens_and_aliases(self):
        a = tc.training_view("deepseek/deepseek-chat", 500)
        b = tc.training_view("deepseek/deepseek-chat-v3", 1000)
        self.assertAlmostEqual(2 * a["g_mid"], b["g_mid"])
        self.assertIn("lower bound", tc.training_view("deepseek/deepseek-r1-0528", 1)["scope"])
        self.assertIsNotNone(tc.training_view("openai/gpt-oss-120b:free", 1))

    def test_unpublished_models_get_nothing(self):
        for m in ("qwen/qwen3-32b", "google/gemma-3-27b-it", "mistralai/mistral-large-2411", "z-ai/glm-5"):
            self.assertIsNone(tc.training_view(m, 1000), m)
        self.assertIsNone(tc.training_view("openai/gpt-oss-120b", 0))
        self.assertIn("no model-level", tc.training_line(None))


@mock.patch("grid.intensity", return_value=None)
class FootprintTests(unittest.TestCase):
    GEN = {"model": "openai/gpt-oss-120b", "provider_name": "DeepInfra",
           "native_tokens_prompt": 500, "native_tokens_completion": 500, "generation_time": 5000}

    def test_training_is_separate_and_provider_agnostic(self, _):
        fp = tc.footprint(self.GEN, zones=["US-MIDA-PJM"])
        with mock.patch.object(tc, "training_view", return_value=None):
            bare = tc.footprint(self.GEN, zones=["US-MIDA-PJM"])
        self.assertIsNotNone(fp.training)
        self.assertIsNone(bare.training)
        for f in ("usage_g_low", "usage_g_mid", "usage_g_high", "embodied_g", "g_per_out_token_mid"):
            self.assertEqual(getattr(fp, f), getattr(bare, f), f)
        other = tc.footprint({**self.GEN, "provider_name": "Groq"}, zones=["SE-SE3"])
        self.assertEqual(fp.training["g_mid"], other.training["g_mid"])
        self.assertEqual(fp.training["tokens"], 1000)


if __name__ == "__main__":
    unittest.main()
