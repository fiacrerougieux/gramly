import json
import math
import subprocess
import sys
import unittest
from dataclasses import replace

from scripts import hybrid_candidate as model, validate_hybrid as audit
from scripts.serving_candidate import Case, Reference, node_watts


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(audit.audit.SNAP.read_bytes())
        cls.refs = audit.audit.references(data)
        cls.wall = list(audit.audit.wall_rows())
        cls.b300 = [Reference(Case(g, w, m), v, r) for g, w, m, v, _, r in data["b300"]]

    def test_single_cell_and_units(self):
        c = self.refs[0].case
        refs = [Reference(c, "A", 100)] * 5 + [Reference(c, "B", 400)]
        fit = model.fit(refs)
        self.assertAlmostEqual(fit.rate(c), 200)
        self.assertAlmostEqual(fit.joules_per_token(c) * 200, node_watts(c))
        self.assertEqual(model.fit(self.refs), model.fit(reversed(self.refs)))

    def test_groups(self):
        self.assertEqual(model.gpu(Case("h100_nvl", "llama2-70b", "Server")), "h100")
        for name, n in zip(
            ("GPU", "Generation", "Vendor", "Model family"), (3, 2, 14, 2)
        ):
            key = audit.GROUPS[name]
            folds = list(audit.folds(self.refs, key))
            self.assertEqual(len(folds), n)
            self.assertEqual(sum(len(test) for _, _, test in folds), 197)
            for label, train, test in folds:
                self.assertNotIn(label, map(key, train))
                self.assertEqual(set(map(key, test)), {label})

    def test_target_measurements_cannot_move_forecast_or_interval(self):
        def run(refs, wall, b300):
            return audit.evaluate(refs, wall, b300)["rows"]

        expected = run(self.refs, self.wall, self.b300)
        refs = [
            replace(r, tokens_s=1) if model.gpu(r.case) == "h100" else r
            for r in self.refs
        ]
        wall = [
            (c, 2, 1) if model.gpu(c) == "h100" else (c, w, t) for c, w, t in self.wall
        ]
        actual = run(refs, wall, [replace(r, tokens_s=1) for r in self.b300])
        for before, after in zip(expected, actual, strict=True):
            if before["gpu"].startswith("h100"):
                self.assertNotEqual(before["actual"], after["actual"])
                for field in ("hybrid", "interval"):
                    self.assertEqual(before[field], after[field])

    def test_invalid_inputs(self):
        for refs in (
            [],
            [replace(self.refs[0], vendor=" ")],
            [replace(self.refs[0], case=self.wall[0][0])],
        ):
            with self.assertRaises(ValueError):
                model.fit(refs)
        for bad in [self.b300[0], replace(self.refs[0], vendor="NVIDIA")]:
            with self.assertRaises(ValueError):
                audit.evaluate(self.refs + [bad], self.wall, self.b300)
        for v in (math.nan, math.inf, -1, 0):
            with self.assertRaises(ValueError):
                audit.measurements(self.wall[0][0], v, 1)
        with self.assertRaises(ValueError):
            audit.intervals(self.refs, self.wall[:2], self.wall[0][0])

    def test_metrics_and_outputs(self):
        self.assertEqual(
            audit.scores([0.5, 2]), dict(n=2, factor=2, bias=1, mdape=0.75, worst=2)
        )
        self.assertAlmostEqual(audit.radius([0.5] * 9 + [4]), 2)
        subprocess.run(
            [sys.executable, "scripts/validate_hybrid.py", "--check"],
            cwd=audit.ROOT,
            check=True,
        )
        d = json.loads(audit.RESULT.read_bytes())
        self.assertEqual(d["b300"]["Hybrid"]["n"], 30)
        self.assertEqual(len(d["rows"]), 18)
        for m, s in d["wall"].items():
            hits = 0
            for r in d["rows"]:
                lo, hi = r["interval"][m]
                self.assertLessEqual(lo, r["hybrid"][m])
                self.assertLessEqual(r["hybrid"][m], hi)
                hits += lo <= r["actual"][m] <= hi
            self.assertEqual(s["Hybrid"]["covered"], hits)
