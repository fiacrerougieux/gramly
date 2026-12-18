"""Replayable results: the published router audit rebuilds offline, and each decision records its inputs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_router_baselines as audit  # noqa: E402
import provenance  # noqa: E402
import router  # noqa: E402


class PublishedAuditReplays(unittest.TestCase):
    def test_manifest_reproduces_published_audit(self):
        res = audit.verify_manifest()
        if res["status"] == "inputs_changed":
            self.fail("Estimator inputs changed since the published router audit ("
                      + ", ".join(res["changed_inputs"]) + "). Regenerate it: "
                      "python3 scripts/audit_router_baselines.py --offline --write-report")
        self.assertEqual(res["status"], "reproduced",
                         "Same inputs, different numbers: a code change moved the published router audit. "
                         "Regenerate it: python3 scripts/audit_router_baselines.py --offline --write-report")

    def test_manifest_headline_matches_report(self):
        man = json.loads(audit.DEFAULT_MANIFEST.read_text())
        md = audit.DEFAULT_REPORT.read_text()
        h = man["headline"]
        self.assertIn(f"**{h['n_abstain']}/{h['n_models']} models", md)
        self.assertIn(f"Generated: {man['generated']}", md)
        self.assertEqual(provenance.file_sha256(ROOT / man["snapshot"]["path"]), man["snapshot"]["sha256"])


class DigestAndDrift(unittest.TestCase):
    def test_digest_ignores_float_noise_and_key_order(self):
        a = {"x": 0.1 + 0.2, "y": [1.0, {"z": 2}]}
        b = {"y": [1.0, {"z": 2}], "x": 0.3}
        self.assertEqual(provenance.digest(a), provenance.digest(b))
        self.assertNotEqual(provenance.digest(a), provenance.digest({**b, "x": 0.31}))

    def test_changed_inputs_names_the_file(self):
        now = provenance.record()
        old = json.loads(json.dumps(now))
        old["inputs"]["data/provider_hardware.json"] = "0" * 64
        self.assertEqual(provenance.changed_inputs(old, now), ["data/provider_hardware.json"])
        self.assertEqual(provenance.changed_inputs(now, now), [])
        self.assertEqual(provenance.changed_inputs(None, now), [])

    def test_every_listed_input_exists(self):
        for rel, h in provenance.input_hashes().items():
            self.assertIsNotNone(h, rel)


class LedgerProvenance(unittest.TestCase):
    def _score(self):
        ep = {"provider_name": "Test", "tag": "test/us", "status": 0, "quantization": "fp8",
              "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}}
        with router.tc.grid.offline_mode(True):
            return router.score_endpoint(ep, model="openai/gpt-oss-120b", prompt_tokens=1500, output_tokens=500)

    def test_decision_records_provenance_and_settlement_flags_drift(self):
        s = self._score()
        self.assertIsNotNone(s)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            rec = router.log_decision(path, s, at_iso="2026-12-01T00:00:00+00:00")
            self.assertEqual(rec["ledger_version"], "1.2")
            self.assertEqual(rec["provenance"]["inputs"], provenance.input_hashes())
            rep = router.settle_decisions(path, live_grid=False)
            self.assertEqual(rep["inputs_since_dispatch"]["n_changed"], 0)

            # A record logged under other input bytes, and one from before provenance existed.
            old = json.loads(path.read_text())
            old["provenance"]["inputs"]["data/provider_zones.json"] = "0" * 64
            legacy = {k: v for k, v in old.items() if k != "provenance"}
            path.write_text("\n".join(json.dumps(r) for r in (rec, old, legacy)) + "\n")
            rep = router.settle_decisions(path, live_grid=False)
            isd = rep["inputs_since_dispatch"]
            self.assertEqual((isd["n_changed"], isd["n_without_provenance"]), (1, 1))
            self.assertEqual(isd["changed_files"], ["data/provider_zones.json"])
            text = router.format_settlement(rep)
            self.assertIn("1/3 decisions were logged with different estimator inputs", text)
            self.assertIn("1 decisions predate provenance", text)


if __name__ == "__main__":
    unittest.main()
