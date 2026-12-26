"""The energy claim checker: the arithmetic, every kind of result, and the published sample."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from studies.server_meter import check_number as cn
from studies.server_meter.reconcile import reconcile

SYNTHETIC = cn.HERE / "synthetic"
AGREES, DISAGREES, UNSETTLED = "result agrees with", "does not agree with", "could not confirm or rule out"


class Checker(unittest.TestCase):
    def setUp(self):
        self.run_ = reconcile(SYNTHETIC)   # 30 Wh, 3,000 output, 13,000 input of which 6,000 cached
        self.run_.update(start_utc="2026-01-01T00:00:00Z", end_utc="2026-01-01T00:01:00Z", feeds=[("feed-a", 1000, 1020)])

    def report(self, **changes):
        return cn.report(self.run_, {**cn.SAMPLE_CLAIM, **changes})

    def test_one_reading_gives_three_figures(self):
        got = {k: (n, round(kwh, 6)) for k, (n, kwh) in cn.per_million(self.run_).items()}
        self.assertEqual(got, {"output": (3000, 10), "processed": (10000, 3), "all": (16000, 1.875)})
        self.assertAlmostEqual(got["output"][1] * 3.6, self.run_["ac_J_per_successful_output_token"])

    def test_result_depends_on_what_the_claim_states(self):
        for value, stated, setup, want in (
            (10, "output", "yes", AGREES), (5, "output", "yes", DISAGREES), (50, None, "yes", DISAGREES),
            (10, None, "yes", UNSETTLED), (10, "output", "not stated", UNSETTLED), (10, "output", "no", UNSETTLED),
            (5, "output", "not stated", UNSETTLED), (10, None, "not stated", UNSETTLED)):
            with self.subTest(value=value, stated=stated, setup=setup):
                text = self.report(claim_kwh_per_million=value, tokens_counted=stated, setup_matches=setup)
                self.assertEqual([w for w in (AGREES, DISAGREES, UNSETTLED) if w in text], [want])
                self.assertEqual("does not say which tokens it counts" in text, stated is None)

    def test_every_count_can_match_when_there_is_little_input(self):
        self.run_.update(successful_prompt_tokens=10, successful_cached_tokens=0)
        self.assertIn("agrees with this claim, whichever", self.report(claim_kwh_per_million=10, setup_matches="yes"))
        self.assertIn("every way of counting", self.report(claim_kwh_per_million=10))

    def test_bad_claims_are_refused(self):
        for change in ({"claim_kwh_per_million": 0}, {"claim_kwh_per_million": float("nan")}, {"limit_pct": 0}, {"tokens_counted": "some"},
                       {"setup_matches": "maybe"}, {"meter_error_pct": -1}, {"independence": " "}):
            with self.subTest(change), self.assertRaises(ValueError):
                self.report(**change)
        self.run_["successful_output_tokens"] = 0
        with self.assertRaises(ValueError):
            self.report()

    def test_only_made_up_data_carries_the_sample_label(self):
        self.assertIn("made-up numbers", self.report())
        self.run_["synthetic"] = False
        self.assertNotIn("made-up numbers", self.report())

    def test_published_sample_is_current_and_matches_the_definition(self):
        text = cn.SAMPLE.read_text(encoding="utf-8")
        self.assertEqual(text, cn.sample(), "Run python3 -m studies.server_meter.check_number --write-sample")
        definition = (cn.HERE / "ENERGY_PER_TOKEN.md").read_text(encoding="utf-8")
        self.assertIn("1.12 kWh per million output tokens", definition)
        self.assertRegex(text, r"\| Output only \|.*\| 1\.12 \|")
        self.assertNotIn("\u2014", text + definition)

    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            claim = Path(d) / "claim.json"
            claim.write_text(json.dumps(cn.SAMPLE_CLAIM), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cn.main([str(SYNTHETIC), str(claim)]), 0)
                self.assertEqual(cn.main([]), 2)
        self.assertIn("# Check of an energy claim: Example AI Cloud", out.getvalue())
        self.assertIn("| feed-a | 1,000 | 1,020 | 20 |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
