"""Offline conservation, schema, sync, and visualization tests for data/dc_power_hierarchy.json and docs/datacenter.html."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "dc_power_hierarchy.json"
DC_DATA_JS = ROOT / "docs" / "dc-power-data.js"
DC_VIZ_JS = ROOT / "docs" / "dc-power-viz.js"
DC_VIZ_CSS = ROOT / "docs" / "dc-power-viz.css"
DC_HTML = ROOT / "docs" / "datacenter.html"
INDEX_HTML = ROOT / "docs" / "index.html"
VENDOR_D3 = ROOT / "docs" / "vendor" / "d3.v7.min.js"
VENDOR_SANKEY = ROOT / "docs" / "vendor" / "d3-sankey.min.js"


def _index_nodes(node: dict, acc: dict[str, dict]) -> dict[str, dict]:
    acc[node["id"]] = node
    for child in node.get("children", []):
        _index_nodes(child, acc)
    return acc


def _leaf_ids(node: dict) -> list[str]:
    children = node.get("children")
    if not children:
        return [node["id"]]
    out: list[str] = []
    for c in children:
        out.extend(_leaf_ids(c))
    return out


class TestDataCentrePowerHierarchy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    def test_exact_conservation_all_archetypes(self) -> None:
        archetypes = self.payload["archetypes"]
        self.assertGreaterEqual(len(archetypes), 3)
        for arch in archetypes:
            with self.subTest(archetype=arch["id"]):
                root = arch["tree"]
                self.assertAlmostEqual(float(root["share_of_facility_active"]), 1.0, places=6)

                def check_node(node: dict) -> float:
                    share = float(node["share_of_facility_active"])
                    self.assertGreater(share, 0.0)
                    children = node.get("children")
                    if children:
                        child_sum = sum(check_node(c) for c in children)
                        self.assertAlmostEqual(
                            child_sum,
                            share,
                            places=6,
                            msg=f"{arch['id']}/{node['id']} children sum {child_sum} != {share}",
                        )
                    return share

                check_node(root)

    def test_meter_boundaries_monotonic_and_tree_aligned(self) -> None:
        boundary_ids = [b["id"] for b in self.payload["meter_boundaries"]]
        self.assertEqual(
            boundary_ids,
            ["point_a_utility", "point_b_pue1", "point_c_pue2", "point_d_pue3", "nvml_gpu", "active_silicon"],
        )
        for arch in self.payload["archetypes"]:
            with self.subTest(archetype=arch["id"]):
                ms = arch["meter_shares"]
                vals = [float(ms[bid]) for bid in boundary_ids]
                self.assertEqual(vals[0], 1.0)
                for a, b in zip(vals, vals[1:]):
                    self.assertGreaterEqual(a, b)
                by_id = _index_nodes(arch["tree"], {})
                self.assertAlmostEqual(ms["point_d_pue3"], by_id["it_equipment"]["share_of_facility_active"], places=6)
                self.assertAlmostEqual(ms["nvml_gpu"], by_id["accelerator_modules"]["share_of_facility_active"], places=6)
                self.assertAlmostEqual(ms["active_silicon"], by_id["active_silicon"]["share_of_facility_active"], places=6)

    def test_workload_phases_cover_every_leaf(self) -> None:
        leaf_set = set(_leaf_ids(self.payload["archetypes"][0]["tree"]))
        for arch in self.payload["archetypes"][1:]:
            self.assertEqual(set(_leaf_ids(arch["tree"])), leaf_set)
        for phase in self.payload["workload_phases"]:
            with self.subTest(phase=phase["id"]):
                mults = phase["multipliers"]
                self.assertTrue(leaf_set.issubset(mults.keys()))
                for k, v in mults.items():
                    self.assertGreater(float(v), 0.0, msg=f"non-positive multiplier for {k}")

    def test_silicon_hop_scenarios_sum_to_one(self) -> None:
        hop_ids = {h["id"] for h in self.payload["silicon_hops"]["hops"]}
        for scen in self.payload["silicon_hops"]["scenarios"]:
            with self.subTest(scenario=scen["id"]):
                self.assertEqual(set(scen["shares"].keys()), hop_ids)
                self.assertAlmostEqual(sum(scen["shares"].values()), 1.0, places=6)

    def test_dc_power_data_js_in_sync(self) -> None:
        from scripts import sync_web_constants as swc

        self.assertTrue(
            swc.sync_dc_power_js(check_only=True),
            "docs/dc-power-data.js is out of sync; run python3 scripts/sync_web_constants.py",
        )

    def test_no_em_dashes_and_offline_local_scripts(self) -> None:
        for path in (DC_HTML, DC_VIZ_JS, DC_VIZ_CSS, DC_DATA_JS):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Found em-dash in {path.name}")
        html = DC_HTML.read_text(encoding="utf-8")
        # Ensure all script src attributes are strictly local (no external CDN scripts)
        srcs = re.findall(r'<script[^>]+src="([^"]+)"', html)
        self.assertTrue(srcs)
        for src in srcs:
            self.assertFalse(src.startswith(("http://", "https://", "//")), f"External script in datacenter.html: {src}")
        for marker in (
            'id="beat-sankey-stage"',
            'id="beat-icicle-stage"',
            'id="beat-meter-stage"',
            'id="beat-phase-stage"',
            'id="beat-idle-stage"',
            'id="beat-phys-stage"',
        ):
            self.assertIn(marker, html)
        index_text = INDEX_HTML.read_text(encoding="utf-8")
        self.assertIn('id="dc-compact"', index_text)
        self.assertIn("./datacenter.html", index_text)
        self.assertTrue(VENDOR_D3.exists() and VENDOR_D3.stat().st_size > 100_000)
        self.assertTrue(VENDOR_SANKEY.exists() and VENDOR_SANKEY.stat().st_size > 2_000)

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_js_syntax_and_sankey_graph_conservation(self) -> None:
        for path in (DC_DATA_JS, DC_VIZ_JS, VENDOR_D3, VENDOR_SANKEY):
            res = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"node --check failed for {path.name}:\n{res.stderr}")

        probe = (
            f"require({json.dumps(str(DC_DATA_JS))});"
            f"require({json.dumps(str(DC_VIZ_JS))});"
            "const d = globalThis.DC_POWER_DATA;"
            "const v = globalThis.DCPowerViz;"
            "if (!d || !v || typeof v.buildSankeyGraph !== 'function') process.exit(2);"
            "for (const arch of d.archetypes) {"
            "  for (const compact of [true, false]) {"
            "    for (const includeIdle of [false, true]) {"
            "      const g = v.buildSankeyGraph(arch, { compact, includeIdle });"
            "      const utilOut = g.links.filter(l => l.source === 0).reduce((s, l) => s + l.value, 0);"
            "      if (Math.abs(utilOut - 1.0) > 1e-5) {"
            "        console.error('Bad utilOut', arch.id, compact, includeIdle, utilOut);"
            "        process.exit(3);"
            "      }"
            "    }"
            "  }"
            "}"
            "console.log('OK');"
        )
        res = subprocess.run(["node", "-e", probe], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Sankey graph probe failed:\n{res.stderr}\n{res.stdout}")
        self.assertEqual(res.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
