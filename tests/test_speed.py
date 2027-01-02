"""Checks for the page about speed promises."""
import re
import unittest

from scripts import speed


class SpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.values = speed.rows(), speed.values()

    def test_each_pick_keeps_the_promise_and_nothing_faster_uses_less(self):
        for setup in (speed.LLAMA, speed.DEEPSEEK, speed.QWEN):
            for target in speed.TARGETS:
                pick = speed.best(self.data, setup, target)
                self.assertGreaterEqual(pick["speed"], target)
                self.assertFalse([r for r in speed.runs(self.data, setup) if r["speed"] >= target and r["j"] < pick["j"]])

    def test_a_faster_promise_never_uses_less(self):
        for setup in (speed.LLAMA, speed.DEEPSEEK, speed.QWEN):
            joules = [speed.best(self.data, setup, t)["j"] for t in speed.TARGETS]
            self.assertEqual(joules, sorted(joules, reverse=True))

    def test_one_run_for_each_group(self):
        for setup in (speed.LLAMA, speed.DEEPSEEK, speed.QWEN, speed.SMALL):
            groups = [r["group"] for r in speed.runs(self.data, setup)]
            self.assertTrue(groups)
            self.assertEqual(len(groups), len(set(groups)))

    def test_the_small_model_is_faster_and_uses_less(self):
        """The page says DeepSeek never got below its slowest run."""
        slowest = speed.runs(self.data, speed.DEEPSEEK)[-1]
        self.assertEqual(slowest["j"], min(r["j"] for r in speed.runs(self.data, speed.DEEPSEEK)))
        small = speed.best(self.data, speed.SMALL, 50)
        self.assertLess(small["j"], slowest["j"])
        self.assertGreater(small["speed"], slowest["speed"])

    def test_bars_stay_inside_the_chart(self):
        for share in re.findall(r"--v:([\d.]+)", self.values["FIG_SPEED"] + self.values["FIG_SPEED_DEMAND"]):
            self.assertTrue(0 < float(share) <= 1)
        for share in speed.demand().values():
            self.assertTrue(0 < share < 1)


if __name__ == "__main__":
    unittest.main()
