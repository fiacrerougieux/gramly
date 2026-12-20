import json
import math
import subprocess
import sys
import unittest
from dataclasses import replace

from scripts import load_candidate as model, validate_load as audit
from scripts.serving_candidate import Case


class LoadTests(unittest.TestCase):
    def test_saturation_and_recovery(self):
        panel = {b: model.rate_at_limit(100, b, 64) for b in (8, 16, 64, 256)}
        self.assertEqual(panel[8], 100)
        self.assertEqual(panel[64], 450)
        self.assertLess(panel[256], 900)
        self.assertEqual(model.fit_knee([panel]), 64)
        gains = model.median_gains([panel, {8: 10, 64: 55}])
        self.assertEqual(model.transfer_rate(10, 60, gains), 50)
        for bad in (math.inf, math.nan, 0, -1):
            with self.assertRaises(ValueError):
                model.rate_at_limit(100, bad, 64)
        with self.assertRaises(ValueError):
            model.fit_knee([{16: 10}])

    def test_checkpoint_exclusion(self):
        groups = {
            (name, "task", "bf16", 1, 1, chip): {8: 10, 32: rate}
            for name, chip, rate in (
                ("a", "B200", 20),
                ("a", "H100", 30),
                ("b", "H100", 35),
            )
        }
        before = audit.sweep_test(groups)
        for key, panel in groups.items():
            if key[0] == "a":
                panel[32] = 1
        after = audit.sweep_test(groups)
        for x, y in zip(before, after, strict=True):
            if x["model"] == "a":
                self.assertNotEqual(x["actual"], y["actual"])
                self.assertEqual(x["predictions"], y["predictions"])

    def test_power_limits(self):
        case = Case("h100", "llama2-70b", "Server")
        self.assertEqual(model.cap_factor(case), 1)
        self.assertEqual(model.cap_factor(replace(case, cap_w=700)), 1)
        self.assertAlmostEqual(model.cap_factor(replace(case, cap_w=301)), 0.5)

    def test_wall_exclusion(self):
        source = audit.hybrid.audit
        refs = source.references(json.loads(source.SNAP.read_bytes()))
        wall = list(source.wall_rows())
        before = audit.wall_test(refs, wall)
        changed = [
            (c, 2, 1) if audit.gpu(c) == "h100" else (c, w, t) for c, w, t in wall
        ]
        refs = [
            replace(r, tokens_s=1) if audit.gpu(r.case) == "h100" else r for r in refs
        ]
        after = audit.wall_test(refs, changed)
        for x, y in zip(before, after, strict=True):
            if x["gpu"].startswith("h100"):
                self.assertNotEqual(x["actual"], y["actual"])
                for field in ("energy", "predictions"):
                    self.assertEqual(x[field], y[field])

    def test_report(self):
        subprocess.run(
            [sys.executable, "scripts/validate_load.py", "--check"],
            cwd=audit.ROOT,
            check=True,
        )
        d = json.loads(audit.REPORT.with_suffix(".json").read_bytes())
        self.assertEqual(len(d["sweeps"]), 153)
        self.assertTrue(all(r["limit"] > 8 for r in d["sweeps"]))
        phase1 = json.loads(audit.hybrid.RESULT.read_bytes())
        self.assertEqual(
            d["wall_energy"]["Hybrid"],
            {
                k: v
                for k, v in phase1["wall"]["energy"]["Hybrid"].items()
                if k != "covered"
            },
        )
