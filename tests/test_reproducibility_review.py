"""Review of 02ceed0, testing and reproducibility: input drift, the offline boundary, one price source,
and the published validation report."""
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_router_baselines as audit  # noqa: E402
import grid  # noqa: E402
import no_network  # noqa: E402
import sync_web_constants as swc  # noqa: E402
import validate_model  # noqa: E402

FETCH = ("import urllib.request\n"
         "try:\n    urllib.request.urlopen('https://example.com/', timeout=2)\n"
         "except OSError:\n    pass\n")


class VerifierChecksOutputInputsAndCodeSeparately(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man = json.loads(audit.DEFAULT_MANIFEST.read_text())
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _write(self, man: dict) -> Path:
        p = Path(self.tmp.name) / f"manifest-{id(man)}.json"
        p.write_text(json.dumps(man))
        return p

    def test_manifest_records_the_source_files_that_ran(self):
        self.assertEqual(self.man["manifest_version"], 2)
        self.assertEqual(set(self.man["sources"]), set(audit.AUDIT_SOURCES))
        for h in self.man["sources"].values():
            self.assertRegex(h, r"^[0-9a-f]{64}$")

    def test_matching_digest_from_changed_inputs_is_not_reproduced(self):
        man = copy.deepcopy(self.man)
        man["provenance"]["inputs"]["data/provider_zones.json"] = "0" * 64
        path = self._write(man)
        res = audit.verify_manifest(path)
        self.assertTrue(res["output_matches"])
        self.assertEqual(res["status"], "inputs_changed")
        self.assertEqual(res["changed_inputs"], ["data/provider_zones.json"])
        cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_router_baselines.py"),
                              "--verify", "--manifest", str(path)], capture_output=True, text=True)
        self.assertEqual(cli.returncode, 1, cli.stderr)
        self.assertIn("digest still matches", cli.stderr)

    def test_changed_source_is_reported_without_failing(self):
        man = copy.deepcopy(self.man)
        man["sources"]["grid.py"] = "0" * 64
        res = audit.verify_manifest(self._write(man))
        self.assertEqual(res["status"], "reproduced")
        self.assertEqual(res["changed_sources"], ["grid.py"])

    def test_headline_must_follow_the_recomputed_decisions(self):
        man = copy.deepcopy(self.man)
        man["headline"]["n_abstain"] = 0
        result = audit.verify_manifest(self._write(man))
        self.assertTrue(result["output_matches"])
        self.assertFalse(result["headline_matches"])
        self.assertEqual(result["status"], "headline_changed")

    def test_empty_fetch_preserves_existing_snapshot_and_report(self):
        path = Path(self.tmp.name) / "existing.json"
        report = Path(self.tmp.name) / "existing.md"
        for target in (path, report):
            target.write_text("preserved", encoding="utf-8")
        command = ["audit", "--save-snapshot", "--snapshot", str(path), "--write-report", "--report", str(report)]
        with mock.patch.object(audit, "fetch_all_model_endpoints", return_value={}), \
                mock.patch.object(sys, "argv", command), mock.patch("sys.stderr") as stderr, \
                self.assertRaises(SystemExit) as exit_code:
            audit.main()
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("No files written", str(stderr.write.call_args_list))
        for target in (path, report):
            self.assertEqual(target.read_text(encoding="utf-8"), "preserved")

    def test_report_lists_decisions_separately_from_rankings(self):
        content = audit.DEFAULT_REPORT.read_text(encoding="utf-8")
        h = self.man["headline"]
        self.assertIn(f"{h['n_interval_overlaps_all']} of {h['n_models']} models", content)
        self.assertIn(f"paired score of at least {h['threshold']:.2f}", content)
        self.assertEqual(content.count("| Abstain |"), h["n_abstain"])
        self.assertEqual(content.count("| Clears threshold |"), h["n_models"] - h["n_abstain"])

    def test_whole_published_report_is_bound_to_replay(self):
        report = Path(self.tmp.name) / "review.md"
        original = audit.DEFAULT_REPORT.read_text(encoding="utf-8")
        report.write_text(original, encoding="utf-8")
        self.assertEqual(audit.verify_manifest(report_path=report)["status"], "reproduced")
        # Preserve the headline and every manifest byte, but change a table row.
        report.write_text(original.replace("| Conservative", "| Altered", 1), encoding="utf-8")
        result = audit.verify_manifest(report_path=report)
        self.assertTrue(result["output_matches"])
        self.assertFalse(result["report_matches"])
        self.assertEqual(result["status"], "report_changed")
        cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_router_baselines.py"),
                              "--verify", "--report", str(report)], capture_output=True, text=True)
        self.assertEqual(cli.returncode, 1)
        self.assertIn("report", cli.stderr.lower())
        report.unlink()
        self.assertEqual(audit.verify_manifest(report_path=report)["status"], "report_changed")


class OfflineReplayReadsOnlyTheRepository(unittest.TestCase):
    def test_a_cached_region_map_does_not_change_the_replay(self):
        poisoned = {k: {"zoneKey": "FR"} for k in grid.REGION_FALLBACK}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(grid, "CACHE", Path(td)):
            (Path(td) / "data_centers.json").write_text(json.dumps(poisoned))
            with grid.offline_mode(True):
                self.assertEqual(grid.resolve_zone("aws:us-east-1"), "FR")  # a plain offline run reads the cache
            with grid.offline_mode(True, pinned=True):
                self.assertEqual(grid.resolve_zone("aws:us-east-1"), "US-MIDA-PJM")
                self.assertEqual(grid.data_centers(offline=True), {})
            self.assertTrue(audit.verify_manifest()["output_matches"])

    def test_a_failed_region_map_download_is_not_retried_on_every_lookup(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(grid, "CACHE", Path(td)), \
                mock.patch.object(grid, "_dc_failed_at", None), \
                mock.patch.object(grid, "_get", side_effect=OSError("down")) as net:
            for _ in range(5):
                self.assertEqual(grid.data_centers(), {})
            self.assertEqual(net.call_count, 1)

    def test_pinned_mode_needs_offline(self):
        with grid.offline_mode(False, pinned=True):
            self.assertFalse(grid.is_pinned())


class NetworkGuard(unittest.TestCase):
    def test_explicit_command_keeps_directory_and_child_arguments(self):
        with tempfile.TemporaryDirectory() as td:
            child = (
                "import json, os, pathlib, sys; "
                "print(json.dumps([str(pathlib.Path.cwd()), sys.argv[1:], os.environ['GRAMS_PER_TOKEN_CACHE']]))"
            )
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/no_network.py"), "--", sys.executable,
                 "-c", child, "--keep-cache"], cwd=td, text=True, capture_output=True, check=True,
            )
            directory, args, cache = json.loads(result.stdout)
            self.assertEqual(Path(directory), Path(td).resolve())
            self.assertEqual(args, ["--keep-cache"])
            self.assertNotEqual(Path(cache), grid.CACHE)

    def test_default_suite_uses_the_repo_root_and_empty_command_fails(self):
        with mock.patch.object(no_network, "run", return_value=(0, [])) as run, mock.patch("sys.stderr"):
            self.assertEqual(no_network.main(["--keep-cache"]), 0)
            run.assert_called_once_with(no_network.DEFAULT, keep_cache=True, cwd=ROOT)
            self.assertEqual(no_network.main(["--"]), 2)
            self.assertEqual(run.call_count, 1)

    def test_a_swallowed_connection_attempt_still_fails_the_run(self):
        rc, attempts = no_network.run([sys.executable, "-c", FETCH])
        self.assertEqual(rc, 0)  # the command itself caught the error
        self.assertEqual([a["host"] for a in attempts], ["example.com"])
        with mock.patch("sys.stderr"):
            self.assertEqual(no_network.main(["--", sys.executable, "-c", FETCH]), 1)

    def test_loopback_is_allowed(self):
        rc, attempts = no_network.run([sys.executable, "-c",
                                       "import socket; socket.getaddrinfo('localhost', 80)"])
        self.assertEqual((rc, attempts), (0, []))

    def test_child_processes_get_an_empty_cache(self):
        out = Path(tempfile.mkdtemp()) / "cache.txt"
        try:
            no_network.run([sys.executable, "-c",
                            f"import os; open({str(out)!r}, 'w').write(os.environ['GRAMS_PER_TOKEN_CACHE'])"])
            self.assertNotEqual(Path(out.read_text()), grid.CACHE)
        finally:
            shutil.rmtree(out.parent)


class PricesComeFromOneDatedSource(unittest.TestCase):
    def test_page_prices_are_the_list_prices(self):
        lp = json.loads((ROOT / "data" / "list_prices.json").read_text())
        prices, basis, as_of = swc.web_prices()
        self.assertEqual(as_of, lp["_meta"]["as_of"])
        self.assertEqual(set(prices), {mid for _, mid in swc.WEB_MODELS})
        for mid, (p_in, p_out) in prices.items():
            row = lp["models"].get(swc.PRICE_ALIASES.get(mid, mid))
            with self.subTest(model=mid):
                if basis[mid] == "list":
                    self.assertEqual((p_in, p_out), (row["input"], row["output"]))
                else:  # "indicative" only for a model the list does not have
                    self.assertEqual(basis[mid], "indicative")
                    self.assertIsNone(row)

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_generated_page_constants_match(self):
        js = ("const e=require(process.argv[1]);"
              "console.log(JSON.stringify([e.MODEL_PRICES,e.MODEL_PRICE_BASIS,e.PRICES_AS_OF]))")
        out = subprocess.run(["node", "-e", js, str(ROOT / "docs" / "estimator.js")],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), list(swc.web_prices()))

    def test_a_page_model_without_a_price_stops_the_build(self):
        with mock.patch.object(swc, "WEB_MODELS", swc.WEB_MODELS + [("New", "example/unpriced")]):
            with self.assertRaises(SystemExit):
                swc.web_prices()


class ValidationReportCheck(unittest.TestCase):
    def test_check_ignores_the_date_and_catches_a_changed_number(self):
        published = validate_model.REPORT_PATH.read_text()
        fresh = re.sub(r"\*Generated: \d{4}-\d{2}-\d{2} ", "*Generated: 2099-01-01 ", published, count=1)
        self.assertNotEqual(fresh, published)
        with mock.patch("sys.stderr"):
            self.assertEqual(validate_model.check_report(fresh), 0)
            with tempfile.TemporaryDirectory() as td:
                drifted = Path(td) / "Model validation.md"
                drifted.write_text(published.replace("0.97×", "0.98×", 1))
                self.assertEqual(validate_model.check_report(published, drifted), 1)


if __name__ == "__main__":
    unittest.main()
