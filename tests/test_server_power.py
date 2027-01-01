import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import token_carbon as tc
from scripts import validate_light_load as light, validate_server_power as power


class ServerPowerTests(unittest.TestCase):
    def test_power_jumps_with_one_request_then_climbs_slowly(self):
        def mid(n, **kw):
            return tc.server_power(700, 8, n, **kw)["server_w"][1]
        idle, one_each, eight_each, full = mid(0), mid(8, steady=True), mid(64, steady=True), mid(8 * 256, steady=True)
        self.assertEqual(idle, tc.server_power(700, 8, 0)["standing_w"][1])
        self.assertEqual(one_each, eight_each)
        self.assertGreater((one_each - idle) / (full - idle), 0.6)
        self.assertEqual(full, mid(8 * 4096, steady=True))
        # Irregular arrivals leave gaps, so the same average draws less.
        self.assertLess(mid(8), one_each)
        self.assertAlmostEqual(mid(800), mid(800, steady=True))

    def test_idle_gpus_and_split_models_draw_less(self):
        def mid(**kw):
            return tc.server_power(700, 8, 20, steady=True, **kw)["server_w"][1]
        self.assertLess(mid(gpus_per_copy=2, copies=1), mid(gpus_per_copy=2))
        self.assertLess(mid(gpus_per_copy=8), mid(gpus_per_copy=4, copies=2))

    def test_measured_idle_replaces_the_guess_and_tokens_split_the_energy(self):
        r = tc.server_power(700, 8, 20, idle_w=2527, tokens_per_s=1000)
        self.assertEqual(r["standing_w"], (2527,) * 3)
        for total, standing, rest, watts in zip(r["j_per_token"], r["standing_j_per_token"], r["above_standing_j_per_token"], r["server_w"], strict=True):
            self.assertAlmostEqual(total, standing + rest)
            self.assertAlmostEqual(total, watts / 1000)
        self.assertEqual(sorted(r["server_w"]), list(r["server_w"]))
        self.assertNotIn("j_per_token", tc.server_power(700, 8, 20))

    def test_impossible_inputs_are_rejected(self):
        for args, kw in (((700, 8, 1), {"gpus_per_copy": 16}), ((700, 8, 1), {"gpus_per_copy": 0}), ((700, 8, 1), {"gpus_per_copy": 4, "copies": 3}),
                         ((700, 2, 1), {"gpus_per_copy": 4}), ((0, 8, 1), {}), ((700, 8, -1), {}), ((700, 8, 1), {"idle_w": 0}),
                         ((700, 8, 1), {"tokens_per_s": 0}), ((float("nan"), 8, 1), {}), ((700, 8, float("inf")), {}), ((700, 8, 1), {"idle_w": float("nan")}),
                         ((700, 7.5, 1), {}), ((700, 8, 1), {"copies": 1.5}), ((700, 8, 1), {"rack_profile": "unknown"}), ((700, 8, 1), {"rack_profile": "tpu_pod"})):
            with self.subTest(args=args, kw=kw), self.assertRaises(ValueError):
                tc.server_power(*args, **kw)

    def test_working_shares_match_the_readings_they_come_from(self):
        self.assertEqual(power.shares(), tc.SERVING_POWER_SHARE)

    def test_known_strengths_and_weaknesses(self):
        def error(rows, key="ratio"):
            return light.errors([r[key] for r in rows])[0]
        pair, users = power.two_gpu_server(), power.twenty_users()
        self.assertEqual((len(pair), len(users)), (10, 8))
        self.assertLess(error(pair), error(pair, "linear"))
        # Reported in the changelog: with the speed known, the older formula is closer on the eight-GPU server.
        self.assertGreater(error(users), error(users, "linear"))
        self.assertTrue(all(r["inside"] for r in pair + users))
        # A measured idle narrows the range without fixing the working part. The report has to keep saying so.
        self.assertLess(sum(r["inside"] for r in power.twenty_users(idle_w=2527)), 4)

    def test_imports_average_sessions_and_reject_changed_logs(self):
        run = {"model": "m", "kind": "closed", "conc": 1, "output": 8, "window_s": 10, "running_mean": 1, "tok_per_s": 5, "power_mean_w": 200, "shelly_aenergy_j": 3000}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            night = folder / "night.jsonl"
            night.write_text("\n".join(json.dumps(r) for r in (run, {**run, "power_mean_w": 220, "shelly_aenergy_j": None}, {**run, "kind": "noengine"})), encoding="utf-8")
            self.assertEqual(power.import_desktop([night]), [["m", "steady", 1, 8, 2, 1, 5, 210, 300]])
            log = "".join(f"Time,01-01-2025 00:00:{s:02d}.000,Watts,{900 if s < 10 else 500 if s < 20 else 100}\n" for s in range(30)) + "broken\n"
            (folder / "a.spl").write_text(log, encoding="utf-8")
            pinned = {"id": "a", "system": "S", "n_gpu": 8, "power_begin": "01-01-2025 00:00:20.000", "sha256": {"spl.txt": power.hashlib.sha256(log.encode()).hexdigest()}}
            runs = folder / "runs.json"
            with mock.patch.object(power, "RUNS", runs):
                runs.write_text(json.dumps({"rows": [pinned, {**pinned, "n_gpu": 1}]}), encoding="utf-8")
                self.assertEqual(power.import_startup(folder), [{"id": "a", "system": "S", "samples": 20, "lowest_w": 500, "last_w": 700}])
                runs.write_text(json.dumps({"rows": [{**pinned, "sha256": {"spl.txt": "0"}}]}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    power.import_startup(folder)

    def test_report_is_current_and_stale_copies_fail(self):
        self.assertEqual(power.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            path.write_text("old", encoding="utf-8")
            with mock.patch.object(power, "REPORT", path), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(power.main(["--check"]), 1)
                self.assertEqual(power.main(["--write"]), 0)
                self.assertEqual(power.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
