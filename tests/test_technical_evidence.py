"""Regression checks for the technical evidence study. No live provider calls."""
from contextlib import redirect_stdout, redirect_stderr
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from studies.technical import ledger


class TechnicalEvidence(unittest.TestCase):
    def setUp(self):
        self.data = ledger.read(ledger.LEDGER)
        self.hosts = self.data["hosts"]
        self.galaxy, self.rtx, self.console = self.hosts["Tenstorrent"]["observations"]

    def test_snapshot(self):
        index = ledger.read(ledger.INDEX)
        ledger.validate(self.data)
        self.assertEqual(len(self.hosts), 23)
        self.assertEqual({h["production_comparison"] for h in self.hosts.values()}, {"abstain"})
        if index["_meta"]["index_version"] == self.data["index_version"]:
            ledger.validate(self.data, index)
        self.assertNotIn("Cerebras", self.hosts)

    def test_host_identity_and_version(self):
        scores = dict(location=1, hardware=0, per_request_energy=0, pue=0, accounting=0, water_embodied=0)
        host = dict(name="Host", role="host", scored=scores, points=4)
        index = dict(_meta=dict(index_version="other"), companies=[
            host, dict(host, role="maker", name="Maker"),
            dict(host, name="PUE", scored=dict(scores, pue=1)),
            dict(host, name="Neither", scored=dict(scores, location=0))])
        self.assertEqual(ledger.candidates(index), {"Host": 4})
        with self.assertRaisesRegex(ValueError, "matching disclosure"):
            ledger.validate(self.data, index)
        index["_meta"]["index_version"] = self.data["index_version"]
        with self.assertRaisesRegex(ValueError, "cohort"):
            ledger.validate(self.data, index)
        index["companies"].append(host)
        with self.assertRaisesRegex(ValueError, "duplicate host"):
            ledger.candidates(index)

    def test_unequal_sensors_and_loads(self):
        self.assertEqual([(x["boundary"], x["metric"]["sessions"], x["metric"]["value"])
                          for x in (self.galaxy, self.rtx)], [("core_rail", 92, .333), ("board", 32, .147)])
        self.assertEqual(self.rtx["subject"], "comparator")
        self.assertEqual(self.galaxy["source"], self.rtx["source"])
        self.assertEqual(self.console["service"], "platform")
        self.assertNotIn("metric", self.console)
        self.galaxy["boundary"] = "api"
        with self.assertRaisesRegex(ValueError, "physical boundary"):
            ledger.validate(self.data)

    def test_parasail_preserves_sign_change_and_distinct_denominators(self):
        output = StringIO()
        with redirect_stdout(output):
            ledger.main(["--csv"])
        rows = list(csv.DictReader(StringIO(output.getvalue())))
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({x["id"] for x in rows}), len(rows))
        p = {x["id"]: x for x in rows if x["host"] == "Parasail"}
        rates = {int(x["sessions"]): float(x["value"]) for x in p.values()
                 if x["unit"] == "output_rate_ratio"}
        self.assertEqual(rates, {16: .987, 32: 1.134})
        self.assertEqual(p["parasail-peers"]["subject"], "peer_group")
        self.assertEqual(p["parasail-peers"]["source_kind"], "router")
        self.assertAlmostEqual(float(p["parasail-trace"]["value"]), 337920/433665)
        self.assertEqual(p["parasail-reported"]["value"], "0.9")
        self.assertTrue(all(x["production_comparison"] == "abstain" for x in rows))

    def test_rejects_bad_records(self):
        for field, value in (("source", "https:///path"), ("source", "https://user@host.com"),
                             ("retrieved", "2026-02-29"), ("retrieved", "2027-01-01"),
                             ("id", self.rtx["id"]), ("confidence", "certain"), ("scope", " "),
                             ("metric", dict(unit="fraction", value=1.1)),
                             ("metric", dict(unit="tokens/J", value=float("nan"))),
                             ("metric", dict(unit="output_rate_ratio", value=.8)),
                             ("metric", dict(unit="kWh", value=2))):
            with self.subTest(field=field, value=value):
                old = self.galaxy[field]
                self.galaxy[field] = value
                with self.assertRaises(ValueError):
                    ledger.validate(self.data)
                self.galaxy[field] = old
        self.hosts["Tenstorrent"]["production_comparison"] = "winner"
        with self.assertRaises(ValueError):
            ledger.validate(self.data)

    def test_bad_input_never_exports_partial_rows(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text('{"hosts": {}, "hosts": {}}', encoding="utf-8")
            out, err = StringIO(), StringIO()
            with self.assertRaises(SystemExit) as exc, redirect_stdout(out), redirect_stderr(err):
                ledger.main([str(path), "--csv"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("duplicate JSON key", err.getvalue())
            self.assertEqual(out.getvalue(), "")
