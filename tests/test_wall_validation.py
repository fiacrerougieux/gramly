import json
import unittest
from scripts import validate_wall as wall

START = "07-24-2024 00:00:00.000"
STOP = "07-24-2024 00:00:03.000"
DETAIL = "\n".join(
    ":::MLLOG " + json.dumps({"key": k, "value": v})
    for k, v in (("power_begin", START), ("power_end", STOP))
)
SUMMARY = """Result is : VALID
Scheduled samples per second : 50
Completed samples per second : 10
Completed tokens per second : 200
Completed tokens per second : 200"""


def logs(times):
    return "\n".join(
        f"Time,07-24-2024 00:00:0{i}.000,Watts,{100 + i},Ch1,Watts,50,Ch2,Watts,{50 + i}"
        for i in times
    )


class TestWall(unittest.TestCase):
    def test_time_and_channel_boundary(self):
        run = wall.measure(DETAIL, SUMMARY, logs(range(4)), "Server")
        self.assertEqual((run["mean_w"], run["samples"]), (101, 3))
        self.assertEqual(run["requests_s"], 10)
        self.assertEqual(run["tokens_s"], 200)

    def test_bad_windows(self):
        for data in (
            logs([0, 2]),
            logs([0, 1]),
            logs([0, 1, 1, 2]),
            logs([]),
            logs(range(3)).replace("Watts,100", "Watts,150"),
            "Time,0",
            logs(range(3)).replace("Ch2,Watts,50", "Ch2,Watts"),
            logs(range(3)).replace("Watts,50,Ch2,Watts,50", "Watts,-5,Ch2,Watts,105"),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                wall.measure(DETAIL, SUMMARY, data, "Server")

    def test_unusable_precision_and_unknown_scenario(self):
        tiny = "\n".join(
            f"Time,07-24-2024 00:00:0{i}.000,Watts,1e-7,Ch1,Watts,5e-8,Ch2,Watts,5e-8"
            for i in range(3)
        )
        with self.assertRaisesRegex(ValueError, "rounds to zero"):
            wall.measure(DETAIL, SUMMARY, tiny, "Server")
        offline = "Result is : VALID\nTokens per second : 200\nSamples per second : 10"
        with self.assertRaisesRegex(ValueError, "scenario"):
            wall.measure(DETAIL, offline, logs(range(3)), "Sever")

    def test_incomplete_or_reversed_timing_markers(self):
        for detail in ("", *DETAIL.splitlines(), DETAIL.replace(STOP, START), DETAIL.replace(START, STOP),
                       ':::MLLOG {"key":"power_begin"}', DETAIL + "\n" + DETAIL):
            with self.subTest(detail=detail), self.assertRaises(ValueError):
                wall.measure(detail, SUMMARY, logs(range(3)), "Server")

    def test_malformed_runs(self):
        for summary in (
            SUMMARY.replace("VALID", "INVALID"),
            SUMMARY.replace("200", "0"),
            SUMMARY + "\nCompleted tokens per second : 205",
            SUMMARY + "\nResult is : INVALID",
            SUMMARY + "\nCompleted tokens per second : nan",
            SUMMARY + "\nCompleted samples per second : -1",
            SUMMARY + "\nCompleted samples per second : ",
        ):
            with self.assertRaises(ValueError):
                wall.measure(DETAIL, summary, logs(range(3)), "Server")

    def test_evidence(self):
        rows = json.loads(wall.SNAP.read_text(encoding="utf-8"))
        self.assertEqual(len({r["source"] for r in rows}), 6)
        for row in rows:
            self.assertEqual(set(row["sha256"]), set(wall.FILES))
            self.assertLess(wall.node_power(row, True), wall.node_power(row, False))
            for batch in [1, 64, 256, row["configured_batch"], 100000]:
                for tokens in (0, 500):
                    low, mid, high = wall.predict(row, tokens, batch)
                    self.assertLessEqual(low, mid)
                    self.assertLessEqual(mid, high)
                    self.assertGreaterEqual(mid, wall.midpoint_floor(row))
        self.assertEqual(wall.report(rows), wall.REPORT.read_text(encoding="utf-8"))
