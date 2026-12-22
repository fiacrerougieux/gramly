import unittest

from scripts import closed_promotion as g


class PromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = g.study()

    def test_chat_matches_phase_f(self):
        baseline = g.f.replay()
        for row in self.data["scores"]:
            if row["task"] == "lm-arena-chat" and row["group"] in ("all", "publisher"):
                ref = next(
                    r
                    for r in baseline
                    if r["publisher"] == row["name"] and r["method"] == row["method"]
                )
                self.assertEqual(row["runs"], ref["n"])
                for field in ("bias", "median"):
                    self.assertAlmostEqual(row[field], ref[field])

    def test_omissions(self):
        for task in ("lm-arena-chat", "gpqa"):
            rows = [
                r
                for r in self.data["scores"]
                if r["task"] == task and r["method"] == "E256"
            ]
            self.assertEqual(rows[0]["runs"], 125)
            omitted = {r["name"]: r for r in rows if r["group"] == "omit"}
            self.assertEqual(len(omitted), 3)
            for r in rows:
                if r["group"] == "publisher":
                    self.assertEqual(r["runs"] + omitted[r["name"]]["runs"], 125)
            if task == "lm-arena-chat":
                self.assertAlmostEqual(omitted["qwen"]["bias"], 1.317, places=3)

    def test_fallback_and_switch(self):
        for m, count in (("E256", 24), ("E512", 0)):
            result = self.data["candidates"][m]
            self.assertEqual(result["fallback"], count)
            self.assertEqual(result["covered"], 360)
            self.assertEqual(len(result["probes"]), 30)
            self.assertTrue(
                any(
                    j["ratio"] > 1.2 and j["kind"] == "switch" for j in result["probes"]
                )
            )
            self.assertFalse(result["gates"]["continuity"])

    def test_decision(self):
        for m, c in self.data["candidates"].items():
            self.assertTrue(c["gates"]["accuracy"])
            self.assertEqual(c["gates"]["bias"], m == "E256")
            self.assertFalse(c["gates"]["robustness"])
            self.assertFalse(c["gates"]["families"])
            self.assertIsNone(c["gates"]["independent"])
            self.assertEqual(c["decision"], "hold")

    def test_artifacts(self):
        for path, content in g.artifacts().items():
            self.assertEqual(path.read_text(encoding="utf-8"), content, str(path))
