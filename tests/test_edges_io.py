"""Offline boundaries for the package, grid readers and terminal integration."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import grid
import provenance
import statusline as sl


class RuntimeIO(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_package_relative_imports(self):
        root = Path(__file__).resolve().parents[1]
        name = "_gramly_test_package"
        spec = importlib.util.spec_from_file_location(
            name,
            root / "scripts/grams_per_token_init.py",
            submodule_search_locations=[str(root)],
        )
        pkg = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {name: pkg}):
            spec.loader.exec_module(pkg)
            for module in (
                "label",
                "bench",
                "mcp_server",
                "statusline",
                "usage_sources",
                "router",
                "advisor",
            ):
                importlib.import_module(name + "." + module)
            with (
                contextlib.redirect_stdout(io.StringIO()),
                pkg.grid.offline_mode(pinned=True),
            ):
                self.assertEqual(
                    pkg.token_carbon.main(
                        ["--server-profile", "b200-llama2-70b-offline", "--json"]
                    ),
                    0,
                )
                self.assertEqual(pkg.router.main(["--models", "not-a-model"]), 0)
            self.assertEqual(pkg.report.advisor_levers([])[0], [])
            self.assertIs(pkg.statusline.tc, pkg.token_carbon)
            self.assertEqual(
                pkg.provenance.record()["estimator_version"],
                pkg.token_carbon.__version__,
            )
            self.assertIsNone(pkg.usage_import._known_hardware("unknown"))
            data = self.root / "export.json"
            data.write_text("[]")
            self.assertFalse(pkg.usage_import.parse_openrouter(data)[0])

    def test_missing_revision_and_extra_input(self):
        with patch("subprocess.run", side_effect=OSError):
            self.assertEqual(
                provenance.code_revision.__wrapped__(), dict(commit=None, dirty=None)
            )
        self.assertIsNone(
            provenance.record({"extra": self.root / "missing"})["inputs"]["extra"]
        )

    def test_keychain_and_response(self):
        with patch(
            "subprocess.run",
            side_effect=[
                subprocess.CompletedProcess([], 0, " synthetic "),
                FileNotFoundError(),
            ],
        ):
            self.assertEqual(grid.secret.__wrapped__("test"), "synthetic")
            self.assertIsNone(grid.secret.__wrapped__("missing"))
        with patch(
            "urllib.request.urlopen", return_value=io.BytesIO(b"response")
        ) as get:
            self.assertEqual(
                grid._get("https://example.invalid", {"Test": "ok"}), b"response"
            )
            self.assertEqual(get.call_args.args[0].get_header("Test"), "ok")

    def test_backends_handle_unavailable_and_incomplete_readings(self):
        self.assertIsNone(grid._mix_to_intensity({}, "direct"))
        at = grid._parse_at("2026-01-01T00:00:00Z")
        xml = b"""<r><TimeSeries><Period/><Period><timeInterval><start>2025-12-31T23:00Z</start></timeInterval>
        <resolution>PT60M</resolution><Point/></Period></TimeSeries></r>"""
        cases = [
            (grid._entsoe, "FR", xml),
            (grid._eia, "US-MIDA-PJM", b'{"response":{"data":[{"value":null}]}}'),
            (
                grid._openelectricity,
                "AU-NSW",
                b'{"data":[{"results":[{"name":"power_wind","data":[["2026-01-02T00:00Z",20]]}]}]}',
            ),
        ]
        with patch.object(grid, "secret", return_value="fake"):
            for fn, zone, _ in cases + [(grid._electricitymaps, "FR", None)]:
                with patch.object(
                    grid, "_get", side_effect=HTTPError("", 503, "busy", {}, None)
                ):
                    self.assertIsNone(fn(zone, at, False, "direct"))
            for fn, zone, response in cases + [
                (grid._uk, "GB", b'{"data":[{"intensity":{"forecast":null}}]}')
            ]:
                with patch.object(grid, "_get", return_value=response):
                    self.assertIsNone(fn(zone, at, False, "direct"))

    def test_live_cache_and_atomic_map(self):
        with (
            grid.offline_mode(False),
            patch.object(grid, "_mem", {}),
            patch.object(
                grid,
                "_electricitymaps",
                return_value={"carbonIntensity": 123, "source": "electricitymaps"},
            ) as get,
        ):
            self.assertEqual(grid.intensity("FR")["carbonIntensity"], 123)
            self.assertEqual(grid.intensity("FR")["carbonIntensity"], 123)
            get.assert_called_once()
        with (
            grid.offline_mode(False),
            patch.object(grid, "CACHE", self.root),
            patch.object(grid, "_dc_failed_at", None),
            patch.object(grid, "_get", side_effect=[b'{"region":"FR"}', b"[]"]),
        ):
            self.assertEqual(grid.data_centers(), {"region": "FR"})
            self.assertEqual(grid.data_centers(-1), {"region": "FR"})
            (self.root / "data_centers.json").write_text("{")
            self.assertEqual(grid.data_centers(offline=True), {})

    def test_statusline_units(self):
        for value, label in [
            (0, "0 g"),
            (0.001, "0.001 g"),
            (0.1, "0.10 g"),
            (12, "12.0 g"),
            (1500, "1.50 kg"),
            (12000, "12.0 kg"),
        ]:
            self.assertEqual(sl._fmt_g(value), label)
        self.assertEqual(sl._fmt_tok(1200000), "1.2M")
        self.assertEqual(
            sl.format_statusline(
                dict(calls=1, mid_g=2, tokens_prompt=5), verbose=True, show_range=False
            ),
            "CO2e ~2.00 g (default scenario) | 5 tok | 1 call",
        )

    def test_statusline_cache_and_fallback(self):
        path = self.root / "cache.json"
        with patch.object(sl, "MAX_CACHE_ENTRIES", 1):
            sl._save_cache(path, {"a": {}, "b": {}})
            self.assertEqual(sl._load_cache(path), {"b": {}})
        sl._save_cache(path / "invalid", {})
        log = self.root / "empty.jsonl"
        log.touch()
        with patch.object(sl, "_cache_file", return_value=path):
            self.assertEqual(sl._estimate_transcript(log)["calls"], 0)
            self.assertTrue(sl._estimate_transcript(log)["cache_hit"])
        with (
            patch.object(sl, "_estimate_transcript", side_effect=OSError),
            patch.object(sl.report, "estimate_response", side_effect=ValueError),
        ):
            payload = dict(
                transcript_path=str(log),
                model={"id": "x"},
                context_window={"current_usage": {"input_tokens": -1}},
            )
            data = sl.estimate_statusline_payload(payload)
            self.assertEqual((data["calls"], data["failed_calls"]), (1, 1))
            self.assertEqual(sl.format_statusline(data), "CO2e not estimated")

    def test_statusline_stdin(self):
        for raw in ('{"model":{"id":"example"}}', "{"):
            with (
                patch("sys.stdin", io.StringIO(raw)),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(sl.main(["--json"]), 0)
                self.assertEqual(json.loads(out.getvalue())["calls"], 0)
