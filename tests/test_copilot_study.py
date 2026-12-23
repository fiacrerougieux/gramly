import unittest
import csv
import json
from studies.copilot import view
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from studies.copilot.workload import scan, Row, distribution, analyse_file, summarize
from studies.copilot.validate import evaluate


def call(sec, p, c, o, result="Success", model="test"):
    return dict(
        result=result,
        model=model,
        timestamp=f"2026-06-01T00:00:{sec:02d}Z",
        duration_ms=1000,
        tokens=dict(
            prompt=p, cached=c, completion=o, total=None if None in (p, o) else p + o
        ),
    )


class WorkloadTests(unittest.TestCase):
    def test_missing_invalid_zero_and_gaps(self):
        data = {
            "date": "2026-06-01",
            "turns": [
                {
                    "llm_calls": [
                        call(0, 100, 75, 22),
                        call(0, 100, 30, 3),
                        call(5, None, None, None, "UserCancel"),
                        call(10, 20, 21, 9),
                        call(11, 0, 0, 3),
                        call(12, 10, 3, 7, model="other"),
                    ]
                }
            ],
        }
        counts, hist, gaps = Counter(), defaultdict(Counter), defaultdict(Counter)
        r = scan(data, counts, hist, gaps, set())
        self.assertEqual(
            (r.calls, r.observed, r.prompt, r.cached, r.output), (6, 4, 210, 108, 35)
        )
        self.assertFalse(r.complete)
        self.assertEqual(
            (counts["invalid"], counts["missing_any"], counts["zero_prompt"]), (1, 1, 1)
        )
        self.assertEqual(
            (gaps["overlap"]["calls"], gaps["changed model"]["calls"]), (1, 1)
        )
        self.assertEqual(summarize([r])["cache_share"], 108 / 210)

    def test_weighting(self):
        a = Row("2026-06-01", 1, 1, 1, 10, 0, 3)
        b = Row("2026-06-01", 1, 40, 40, 90, 90, 7)
        self.assertEqual(b.group, "40")
        self.assertEqual(summarize([a, b])["cache_share"], 0.9)
        self.assertEqual(distribution(Counter([0, 1]))["mean"], 0.5)
        self.assertEqual(distribution(Counter([1, 1, 2, 3, 5]))["p50"], 2)
        self.assertEqual(distribution(Counter())["n"], 0)

    def test_weekend(self):
        train = Row("2026-06-05", 1, 40, 40, 100, 90, 6)
        test = Row("2026-06-06", 1, 40, 40, 100, 70, 5)
        scores = evaluate([train, test])
        self.assertEqual(len(scores), 8)
        self.assertEqual(scores[2]["predicted_uncached"], 10)
        self.assertEqual(scores[3]["actual_uncached"], 30)
        self.assertAlmostEqual(scores[3]["signed_error"], -2 / 3)

    def test_snapshot_and_explorer(self):
        results = view.ROOT / "results"
        summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
        totals = summary["totals"]

        def read(name):
            with (results / name).open(encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))

        self.assertEqual(totals["sessions"], totals["distinct_session_ids"])
        for field, ok in summary["card_checks"].items():
            self.assertEqual(ok, field != "models", field)
        labels = read("labels.csv")
        self.assertEqual(len(labels), totals["models"])
        self.assertEqual(
            [r["label"] for r in labels if not r["label"].startswith("Model ")],
            ["tool-model"],
        )
        self.assertEqual(sum(int(r["calls"]) for r in labels), totals["calls"])
        for name in ("by_calls.csv", "by_day.csv", "by_gap.csv"):
            rows = read(name)
            fields = ["prompt", "cached"]
            if name != "by_gap.csv":
                fields.extend(
                    [
                        "sessions",
                        "calls",
                        "observed_calls",
                        "output",
                        "uncached",
                        "turns",
                    ]
                )
            for field in fields:
                self.assertEqual(
                    sum(int(r[field]) for r in rows), totals[field], (name, field)
                )
        median = next(
            r
            for r in read("distributions.csv")
            if r["scope"] == "complete_40_calls" and r["metric"] == "cache_share"
        )
        page = (view.DEST.parent / "calculator.html").read_text(encoding="utf-8")
        self.assertIn(f"{int(median['n']):,} Copilot sessions", page)
        self.assertIn(f"{float(median['p50']):.1%}", page)
        self.assertEqual(view.DEST.read_text(encoding="utf-8"), view.render())

    def test_checksum(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "badfile"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Digest"):
                analyse_file((path, "00"))


if __name__ == "__main__":
    unittest.main()
