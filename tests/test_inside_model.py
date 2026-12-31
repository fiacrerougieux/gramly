"""The Inside a model page must follow the estimator and stay near the GPU readings."""
import json
import re
import unittest

import token_carbon as tc
from scripts import build_notes, inside_model


class InsideModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {m: inside_model.profile(m) for m in inside_model.MODELS}

    def each(self):
        for model, profile in self.profiles.items():
            for i, context in enumerate(inside_model.CONTEXTS):
                for j, users in enumerate(inside_model.USERS):
                    yield model, profile, profile["contexts"][i], profile["users"][j], context, users

    def test_parts_follow_the_estimator_except_for_the_gap(self):
        for model, p, at, by, context, users in self.each():
            if model in inside_model.SPARSE or users == 1 and p["experts"]:
                continue  # the estimator has no sparse models, and one person reads exactly their own experts here, checked below
            total, active = tc.MODELS[model]
            local, window = tc.model_kv_local(model)
            def decode(length):
                # The estimator averages the context over the answer, so one token adds half a token of context.
                return tc.energy(total, active, 1, 1.0, quant_bits=inside_model.native_bits(model), cached_in_tokens=length, batch=users,
                                 routing=tc.MOE_ROUTING.get(model), kv_bytes_per_tok=tc.model_kv_bytes_per_tok(model, total, active),
                                 kv_local_bytes_per_tok=local, kv_window=window).decode_wh * 3600
            notes = at["cache"] - inside_model.notes_j(model, tc.MLENERGY_REF_CONTEXT)
            known = by["weights"] + p["maths"] + inside_model.notes_j(model, tc.MLENERGY_REF_CONTEXT)
            average = tc.KAPPA_MOE_GPU if p["experts"] else 1
            with self.subTest(model=model, context=context, users=users):
                self.assertAlmostEqual((average * known + notes) / decode(context), 1, places=3)
                self.assertAlmostEqual(by["extra"], (p["gap"] - 1) * known, places=9)
                self.assertGreater(min(by["weights"], p["maths"], at["cache"]), 0)

    def test_weights_are_the_bytes_read_and_notes_the_cache_read(self):
        # Each part on its own, so a wrong split cannot hide behind a right total.
        for model, p, at, by, _, users in self.each():
            total, active, experts, size, _ = inside_model.shape(model)
            if experts:
                count, used = experts
                spread = (total - active) * count / (count - used)
                gb = (total - spread) * size[1] + by["share"] * spread * size[0]
            else:
                gb = p["weights_gb"]
            self.assertAlmostEqual(by["weights"], tc.DENSE_A_W_J_PER_GB * gb / users, places=6, msg=f"{model} {users}")
            self.assertAlmostEqual(at["cache"], tc.KV_BETA_J_PER_GB * at["gb"], places=9)

    def test_sparse_models_read_what_their_design_says(self):
        # Megabytes stored and read for one token at 128,000 tokens, by hand from each config.json.
        n, pick = 128000, 2048
        deepseek = 40 * 128 * 512  # the last 128 tokens in every layer
        want = {
            "deepseek/deepseek-v4.1-flash": (890 * n + deepseek, 38 * 512 * 288 + (3 * n / 2 + n + 4 * 16384) * 68 + deepseek),
            "z-ai/glm-5.3-flash": (11 * n * (1024 + 64), 11 * (pick * 1024 + n * 64)),
            "minimax/minimax-m3.1-flash": (60 * n * (2048 + 256), 60 * (pick * 2048 + n * 256)),
            "moonshotai/kimi-k3.1-pro": (24 * n * (1152 + 256), 24 * (pick * 1152 + n * 256)),
        }
        self.assertEqual(set(want), set(inside_model.SPARSE))
        for model, (stored, read) in want.items():
            at = self.profiles[model]["contexts"][-1]
            self.assertAlmostEqual(at["stored"] * 1e9 / stored, 1, places=9, msg=model)
            self.assertAlmostEqual(at["gb"] * 1e9 / read, 1, places=9, msg=model)

    def test_sparse_weights_match_the_released_files(self):
        # GB of safetensors on Hugging Face, December 2026. DeepSeek's leaves out 203 GB of lookup tables.
        for model, size in (("deepseek/deepseek-v4.1-flash", 307.2), ("z-ai/glm-5.3-flash", 328.3), ("minimax/minimax-m3.1-flash", 250.1), ("moonshotai/kimi-k3.1-pro", 1561)):
            self.assertAlmostEqual(self.profiles[model]["weights_gb"] / size, 1, delta=0.05, msg=model)

    def test_sizes_in_the_words_match_the_files(self):
        # GB outside the experts, and the lookup tables, from the safetensors headers. Kimi's 104 billion are mostly there.
        for model, gb in (("deepseek/deepseek-v4.1-flash", 8.5), ("z-ai/glm-5.3-flash", 14.0), ("minimax/minimax-m3.1-flash", 13.5), ("moonshotai/kimi-k3.1-pro", 111.5)):
            self.assertAlmostEqual(self.profiles[model]["always_gb"], gb, places=6, msg=model)
        self.assertEqual(self.profiles["deepseek/deepseek-v4.1-flash"]["aside_gb"], 203)
        # A summary is heads x 128 x 128 numbers of 2 bytes in each linear layer.
        for model, heads in (("z-ai/glm-5.3-flash", 64), ("moonshotai/kimi-k3.1-pro", 96)):
            size = heads * 128 * 128 * 2 * self.profiles[model]["layers"].count("L") / 1e6
            self.assertIn(f"hold a {size:.0f} MB summary", self.profiles[model]["how"])
            self.assertAlmostEqual(self.profiles[model]["summary_gb"] * 1000, size, places=6)
            self.assertIn(f'The other {self.profiles[model]["layers"].count("L")} ', self.profiles[model]["how"])
        self.assertIn("look back 1,024 tokens", self.profiles["google/gemma-3-27b-it"]["note"])
        self.assertEqual(self.profiles["google/gemma-3-27b-it"]["window"], 1024)
        self.assertIn("shortlist of up to 16,384", self.profiles["deepseek/deepseek-v4.1-flash"]["how"])
        page = (inside_model.ROOT / "scripts/inside.html.in").read_text(encoding="utf-8")
        # The summary is bigger than the counted notes up to these lengths.
        for model, tokens in (("z-ai/glm-5.3-flash", 68000), ("moonshotai/kimi-k3.1-pro", 26000)):
            self.assertAlmostEqual(inside_model.notes_gb(model, tokens)[1] / self.profiles[model]["summary_gb"], 1, delta=0.02)
            self.assertIn(f"{tokens:,}", page)
        self.assertIn("averaged 3.8 times", page)
        self.assertIn("about 30 times too low", page)
        self.assertIn(f"a saved token costs {tc.CACHE_READ_FRACTION_BAND[1]:.0%} of a new one", page)

    def test_notes_read_never_pass_notes_stored_and_only_grow(self):
        for model, p in self.profiles.items():
            for at in p["contexts"]:
                # DeepSeek's layers share notes, so in a short conversation they read the same ones several times.
                if model != "deepseek/deepseek-v4.1-flash":
                    self.assertLessEqual(at["gb"], at["stored"] * 1.0000001, model)
            for key in ("gb", "stored"):
                sizes = [at[key] for at in p["contexts"]]
                self.assertEqual(sizes, sorted(sizes), model)

    def test_one_person_reads_only_their_own_experts(self):
        for model, p in self.profiles.items():
            if p["experts"]:
                self.assertEqual(p["users"][0]["share"], p["experts"][1] / p["experts"][0], model)

    def test_estimates_stay_near_the_gpu_readings(self):
        seen = {m for m, p in self.profiles.items() if p["read"]}
        self.assertEqual(len(seen), 5)
        for model in seen:
            p = self.profiles[model]
            self.assertEqual(p["own"], bool(p["experts"]))
            for r in p["read"]:
                with self.subTest(model=model, users=r["users"]):
                    self.assertTrue(p["band"][0] * 0.999 <= r["j"] / r["ours"] <= p["band"][1] * 1.001, r)

    def test_gaps_match_the_readings_by_a_separate_sum(self):
        # Worked out apart from gap(), whose range follows its own answer. New readings should change these on purpose.
        for model, own, low, high in (("qwen/qwen3-30b-a3b", 1.443, 1.14, 2.19), ("openai/gpt-oss-120b", 2.294, 1.98, 2.47)):
            self.assertAlmostEqual(self.profiles[model]["gap"], own, places=3)
            runs = inside_model.gaps(model)
            self.assertAlmostEqual(min(runs), low, places=2)
            self.assertAlmostEqual(max(runs), high, places=2)
        for model, p in self.profiles.items():
            for r in p["read"]:
                self.assertTrue(0.7 < r["j"] / r["ours"] < 1.5, (model, r))

    def test_strip_and_experts_are_the_weights_read(self):
        for model, p in self.profiles.items():
            for users, by in zip(inside_model.USERS, p["users"], strict=True):
                gb = p["always_gb"] + by["share"] * (p["weights_gb"] - p["always_gb"])
                self.assertAlmostEqual(by["weights"], tc.DENSE_A_W_J_PER_GB * gb / users, places=6, msg=f"{model} {users}")
        self.assertAlmostEqual(self.profiles["openai/gpt-oss-120b"]["always_gb"], 3.0, places=1)

    def test_table_puts_each_part_under_its_name(self):
        html = inside_model.table()
        heads = re.findall(r'<th scope="col">(.*?)</th>', html)
        at, share = inside_model.CONTEXTS.index(32000), inside_model.USERS.index(64)
        for p, row in zip(self.profiles.values(), re.findall(r"<tr><th scope=\"row\">.*?</tr>", html), strict=True):
            cells = dict(zip(heads[1:], map(float, re.findall(r"<td>([\d.]+)</td>", row)), strict=False))
            self.assertIn(f'<td>{"yes" if p["read"] else "no"}</td>', row)
            by = p["users"][share]
            want = {"Weights": by["weights"], "Maths and the rest": p["maths"], "Unexplained": by["extra"], "Notes": p["contexts"][at]["cache"]}
            for name, value in {**want, "Total": sum(want.values())}.items():
                self.assertAlmostEqual(cells[name], value, delta=0.00051, msg=f'{p["name"]} {name}')

    def test_facts_from_the_papers_and_configs(self):
        self.assertEqual(inside_model.COVERAGE, ((1, 6.25), (2, 11.7), (4, 21.3), (8, 29.0), (16, 44.5), (32, 54.7), (64, 69.4), (128, 86.3), (256, 93.4)))
        for model, start in (("openai/gpt-oss-120b", "WFWF"), ("google/gemma-3-27b-it", "WWWWWFW"), ("z-ai/glm-5.3-flash", "LLLSLLLS"), ("moonshotai/kimi-k3.1-pro", "LLLSLLLS"), ("deepseek/deepseek-v4.1-flash", "WWABBBBB")):
            self.assertTrue(inside_model.layers(model).startswith(start), model)
        for model, (_, _, _, note) in inside_model.MODELS.items():
            experts = inside_model.shape(model)[2]
            if experts:
                count, used = experts
                self.assertRegex(note, rf"uses {used} of the {count}\b", model)
        page = (inside_model.ROOT / "scripts/inside.html.in").read_text(encoding="utf-8")
        self.assertIn("about 0.12 J per GB of weights and 0.18 to 0.19 J per GB of notes", page)

    def test_models_without_readings_use_the_average(self):
        for model in inside_model.SPARSE:
            self.assertEqual((self.profiles[model]["gap"], self.profiles[model]["own"]), (tc.KAPPA_MOE_GPU, False))
            # The range has to cover every gap seen in the expert models we can check, not just a band around the average.
            low, high = (b * tc.KAPPA_MOE_GPU for b in self.profiles[model]["band"])
            seen = inside_model.other_gaps()
            self.assertGreaterEqual(len(seen), 6)
            for name, runs in seen.items():
                self.assertLessEqual(low, min(runs) * 1.0001, name)
                self.assertGreaterEqual(high * 1.0001, max(runs), name)

    def test_prompt_matches_the_estimator(self):
        for model, p in self.profiles.items():
            if model in inside_model.SPARSE:
                self.assertFalse(any("prompt" in at for at in p["contexts"]), model)
                continue
            total, active = tc.MODELS[model]
            for context, at in zip(inside_model.CONTEXTS, p["contexts"], strict=True):
                for key, kept in (("prompt", 0), ("cached", round(context * inside_model.CACHED))):
                    wh = tc.energy(total, active, inside_model.ANSWER, 1.0, quant_bits=inside_model.native_bits(model), uncached_in_tokens=context - kept,
                                   cached_in_tokens=kept, routing=tc.MOE_ROUTING.get(model),
                                   l_star=tc.model_context_profile(model, total, active)[0]).prefill_wh
                    self.assertAlmostEqual(sum(at[key]) / 3600 / wh, 1, places=6, msg=f"{model} {context} {key}")

    def test_layers_add_up_to_the_notes_read(self):
        for model, p in self.profiles.items():
            self.assertEqual(len(p["layers"]), inside_model.MODELS[model][2])
            if model not in inside_model.SPARSE:
                self.assertEqual("W" in p["layers"], bool(p["window"]), model)
            for at in p["contexts"]:
                for i, key in enumerate(("stored", "gb")):
                    self.assertAlmostEqual(sum(at["bars"][k][i] for k in p["layers"]) / 1e9, at[key], places=9)

    def test_layer_counts_give_the_published_cache_size(self):
        # 2 (key and value) x layers x heads x head size x 2 bytes, from each config.json.
        per_layer = {"meta-llama/llama-3.1-8b-instruct": 4096, "meta-llama/llama-3.1-70b-instruct": 4096, "google/gemma-3-27b-it": 8192,
                     "openai/gpt-oss-120b": 2048, "qwen/qwen3-30b-a3b": 2048}
        for model, size in per_layer.items():
            kinds = inside_model.layers(model)
            self.assertEqual(kinds.count("F") * size, tc.MODEL_KV_BYTES_PER_TOK[model], model)
            self.assertEqual(kinds.count("W") * size, tc.model_kv_local(model)[0], model)

    def test_expert_curve_follows_the_measurement(self):
        for users, measured in inside_model.COVERAGE:
            self.assertLess(abs(inside_model.coverage(128, 8, users) * 100 - measured), 6, users)

    def test_page_carries_the_data(self):
        page = next(text for path, text in build_notes.render().items() if path.stem == "inside")
        found = json.loads(re.search(r'id="inside-data">(.*?)</script>', page)[1])
        self.assertEqual(found, json.loads(json.dumps(inside_model.data())))
        self.assertEqual(page.count("<option "), len(inside_model.MODELS))


if __name__ == "__main__":
    unittest.main()
