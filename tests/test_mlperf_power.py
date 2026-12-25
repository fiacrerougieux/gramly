"""Offline checks for the full MLPerf LLM power suite."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import validate_candidate as candidate
from scripts import validate_mlperf_power as power

START, STOP = "08-15-2023 00:00:00.000", "08-15-2023 00:00:03.000"
DETAIL = "\n".join(":::MLLOG " + json.dumps({"key": k, "value": v})
                   for k, v in (("power_begin", START), ("power_end", STOP)))
TOTAL_ONLY = "\n".join(f"Time,08-15-2023 00:00:0{i}.000,Watts,{100 + i},Volts,240" for i in range(4))
SUMMARY = "Samples per second: 10\nResult is : VALID\nTokens per second: 200"


class MlperfPower(unittest.TestCase):
    def setUp(self):
        self.rows = power.load()

    def row(self, **changes):
        return {"scenario": "Offline", "workload": "llama2-70b", "meter_check": "total_only", **changes}

    def test_report_is_current(self):
        self.assertEqual(power.main(["--check"]), 0)

    def test_frozen_rows_match_the_original_suite(self):
        ours = {(r["gpu"], r["workload"], r["scenario"]): (r["mean_w"], r["output_tokens_s"])
                for r in self.rows if r["in_frozen_18"]}
        original = {(c.gpu, c.workload, c.mode): (w, t) for c, w, t in candidate.wall_rows()}
        self.assertEqual(ours.keys(), original.keys())
        for key, (watts, rate) in original.items():
            self.assertAlmostEqual(ours[key][0] / watts, 1, places=4)
            self.assertAlmostEqual(ours[key][1] / rate, 1, places=4)

    def test_rows_are_distinct_runs(self):
        self.assertEqual(len(self.rows), 35)
        for key in (lambda r: r["id"], lambda r: r["sha256"]["spl.txt"], lambda r: r["source"]):
            self.assertEqual(len({key(r) for r in self.rows}), 35)

    def test_headline_counts_systems_and_excludes_gptj(self):
        ev = power.evaluate(self.rows)
        self.assertEqual((ev["headline"]["runs"], ev["headline"]["systems"]), (21, 6))
        self.assertNotIn("gptj", {r["workload"] for r, _ in ev["chat"]})
        self.assertLess(ev["headline"]["low"], ev["headline"]["system_mean"])
        for _, credited, beams in ev["gptj"]:
            self.assertGreater(beams[1], credited[1])

    def test_metered_vendors_never_supply_reference_speeds(self):
        snap = json.loads(candidate.SNAP.read_text(encoding="utf-8"))
        with mock.patch.object(power, "estimate", wraps=power.estimate) as spy:
            power.evaluate(self.rows)
        used = {ref.vendor for call in spy.call_args_list for ref in call.args[1]}
        self.assertIn("Dell", {r.vendor for r in candidate.references(snap)})
        self.assertFalse(used & {r["submitter"] for r in self.rows})

    def test_repeated_runs_on_one_system_do_not_narrow_the_interval(self):
        pairs = [(r, power.band(r)) for r in self.rows if r["in_frozen_18"]]
        once, twice = power.summarise(pairs), power.summarise(pairs * 2)
        self.assertAlmostEqual(once["low"], twice["low"])
        self.assertAlmostEqual(once["high"], twice["high"])

    def test_total_only_logs_need_an_explicit_label(self):
        run = power.measure(DETAIL, SUMMARY, TOTAL_ONLY, self.row())
        self.assertEqual((run["mean_w"], run["meter_samples"], run["output_tokens_s"]), (101, 3, 200))
        with self.assertRaises(ValueError):
            power.measure(DETAIL, SUMMARY, TOTAL_ONLY, self.row(meter_check="channel_sum"))
        split = TOTAL_ONLY.replace("Volts,240", "Ch1,Watts,5")
        with self.assertRaises(ValueError):
            power.measure(DETAIL, SUMMARY, split, self.row())

    def test_gptj_tokens_come_from_samples(self):
        run = power.measure(DETAIL, SUMMARY, TOTAL_ONLY, self.row(workload="gptj"))
        self.assertEqual(run["output_tokens_s"], 690)

    def test_single_stream_uses_positive_finite_mean_latency(self):
        row = self.row(workload="gptj", scenario="SingleStream")
        summary = SUMMARY + "\nMean latency (ns) : 250000000"
        run = power.measure(DETAIL, summary, TOTAL_ONLY, row)
        self.assertEqual((run["samples_s"], run["output_tokens_s"]), (4, 276))
        for bad in [SUMMARY, summary + "\nMean latency (ns) : 1", summary + "oops",
                    *[summary.replace("250000000", v) for v in ("0", "-2", "NaN", "9" * 400, "1e-320")]]:
            with self.subTest(summary=bad), self.assertRaises(ValueError):
                power.measure(DETAIL, bad, TOTAL_ONLY, row)

    def test_bad_logs_are_rejected(self):
        for detail, summary in ((DETAIL, SUMMARY.replace("VALID", "INVALID")), (DETAIL + "\n" + DETAIL, SUMMARY),
                                ("", SUMMARY), (DETAIL, SUMMARY + "\nResult is : INVALID"),
                                (DETAIL, SUMMARY.replace("200", "9" * 400)),
                                (DETAIL, SUMMARY.replace("200", "0.00000001")),
                                (DETAIL, SUMMARY + "\nSamples per second : NaN"),
                                (DETAIL, SUMMARY.replace("Tokens per second: 200", ""))):
            with self.subTest(detail=detail, summary=summary), self.assertRaises(ValueError):
                power.measure(detail, summary, TOTAL_ONLY, self.row())

    def test_changed_logs_fail_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            changed = [{**self.rows[0], "mean_w": 1.0}, *self.rows[1:]]
            with mock.patch.object(power, "recompute", return_value=changed):
                self.assertEqual(power.main(["--check", "--logs", str(Path(tmp))]), 1)


class PublishedClaim(unittest.TestCase):
    def test_headline_text_matches_the_measurements(self):
        import token_carbon as tc
        from scripts import validate_light_load as light
        root = Path(__file__).resolve().parents[1]
        s = power.evaluate(power.load())["headline"]
        self.assertEqual((s["runs"], s["systems"], s["in_band"], round(s["mean"])), (21, 6, 1, 4))
        self.assertIn(f"{s['system_mean']:.1f}x the measured energy, weighting systems equally "
                      f"(95% interval {s['low']:.1f} to {s['high']:.1f}x", tc.WALL_CHECK)
        month = light.score(light.usable(light.load()), 2500)
        self.assertAlmostEqual(month["measured"] / month["mid"], 30, delta=5)
        for name in ("docs/research.html", "docs/tools.html", "docs/calculator.html", "docs/llms.txt", "app/public/dashboard.js",
                     "data/report_template.html", "METHODOLOGY.md", "README.md"):
            text = (root / name).read_text(encoding="utf-8")
            self.assertRegex(text, r"21 (busy|runs)", name)
            self.assertRegex(text, r"30(×| times) too low", name)
            for old in ("3 to 7 times", "3–7× high", "3.05–7.14", "six whole-server tests"):
                self.assertNotIn(old, text, name)


if __name__ == "__main__":
    unittest.main()
