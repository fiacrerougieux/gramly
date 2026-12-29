"""Offline conservation, schema, sync, and visualization tests for data/dc_power_hierarchy.json and docs/lab/datacenter.html."""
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
DC_HTML = ROOT / "docs" / "lab" / "datacenter.html"
INDEX_HTML = ROOT / "docs" / "calculator.html"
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
        self.assertNotIn('id="dc-compact"', index_text)
        self.assertNotIn("datacenter.html", index_text.split("</nav>", 1)[1])  # below the site menu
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
            "const base='https://example.org/tour';"
            "const state={archetypeId:'google_tpu_pod', requestWh:0.00001, requestG:0};"
            "if (v.tourLink(base,true,state)!==base) process.exit(4);"
            "const q=new URL(v.tourLink(base,false,state)).searchParams;"
            "if (+q.get('wh')!==state.requestWh || q.get('g')!=='0' || q.get('arch')!==state.archetypeId) process.exit(5);"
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

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_label_shares_match_python(self) -> None:
        import token_carbon as tc

        html = (ROOT / "docs/lab/label.html").read_text()
        script = html.split('<script src="../dc-power-data.js"></script>')[1].split("<script>")[1].split("</script>")[0]
        probe = """
        for (const hw of ["h100", "gb200", "tpu_v6e"]) {
          for (const regime of ["single_node", "large_ep"]) {
            const r = evalEndpoint(MODELS[0], PROV[0], hw, regime);
            console.log(JSON.stringify([hw, regime, r.archId, r.pue[1], r.pbShares]));
          }
        }
        """
        js = "\n".join([DC_DATA_JS.read_text(), (ROOT / "docs/estimator.js").read_text(),
                        script.split("function buildSvg")[0], probe])
        result = subprocess.run(["node"], input=js, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr[-1000:])
        self.assertEqual(len(result.stdout.splitlines()), 6)
        for row in result.stdout.splitlines():
            hw, regime, arch, pue, shares = json.loads(row)
            pb = tc.power_breakdown(1, pue, hardware_class=hw, serving_regime=regime)
            self.assertEqual(arch, pb["archetype_id"])
            for name, value in pb["shares_of_utility"].items():
                self.assertAlmostEqual(value, shares[name], delta=.000051)

    def test_server_boundary_and_rack_selection(self) -> None:
        import token_carbon as tc
        from unittest.mock import patch

        for source in ("server_ac", "server_rate", "server_forecast"):
            pb = tc.power_breakdown(10, 1.25, energy_source=source, meter_g=5)
            self.assertEqual(pb["cluster_fabric_wh"], 0)
            self.assertEqual(pb["co2e_g"]["cluster_fabric"], 0)
            self.assertEqual(pb["fleet_idle_wh"], 0)
            self.assertAlmostEqual(sum(pb[k + "_wh"] for k in ("rack_host", "active_silicon", "vrm_pdn")), 10)
            self.assertAlmostEqual(pb["active_silicon_wh"], 10 * .377 / .744)
        self.assertGreater(tc.power_breakdown(10, 1.25, serving_regime="large_ep")["cluster_fabric_wh"], 0)
        with patch.dict(tc.PROVIDER_ZONES, {"example": {"pue_category": "PUE_3"}}):
            self.assertFalse(tc.pue_meter_boundary("example")["pdu_whip_gap_possible"])
            override = tc.pue_meter_boundary("example", "user")
            self.assertTrue(override["pdu_whip_gap_possible"])
            self.assertEqual(override["pue_category"], "user_supplied")
            self.assertNotIn("aligned", override["note"])
        self.assertEqual(tc.hw_it_to_gpu_band("gb200"), tc.it_to_gpu_band(
            tc.PROVIDER_HARDWARE["hardware"]["gb200"]["tdp_w"], "liquid_orv3"))
        self.assertEqual(tc._rack_profile_for_hardware("mix:tpu_v6e+tpu_v7"), "tpu_pod")

    def test_estimator_power_breakdown_rack_profiles_and_meter_boundaries(self) -> None:
        import mcp_server
        import otel
        import token_carbon as tc

        # Every ENERGY_METHODS key has an explicit ISO/IEC 30134-2 meter boundary mapping
        for key in tc.ENERGY_METHODS:
            self.assertIn(key, tc.METER_BOUNDARIES, f"Missing METER_BOUNDARIES entry for {key}")
            mb = tc.METER_BOUNDARIES[key]
            self.assertTrue(mb["it_boundary"])
            self.assertEqual(mb["utility_boundary"], "point_a_utility")

        # Rack profiles distinguish liquid ORv3 and TPU pods from air-cooled nodes
        air = tc.it_to_gpu_band(1200.0, "air_node")
        liq = tc.it_to_gpu_band(1200.0, "liquid_orv3")
        tpu = tc.it_to_gpu_band(450.0, "tpu_pod")
        self.assertLess(liq[1], air[1])
        self.assertEqual(tpu, (1.36, 1.43, 1.50))
        with self.assertRaises(ValueError):
            tc.it_to_gpu_band(700.0, "unknown_rack")

        # power_breakdown strictly conserves Wh and gCO2e across all rack profiles
        for rp in ("air_node", "liquid_orv3", "tpu_pod"):
            pb = tc.power_breakdown(10.0, 1.25, rack_profile=rp, idle_overhead=1.11, meter_g=5.0)
            total_wh = (
                pb["facility_wh"]
                + pb["fleet_idle_wh"]
                + pb["cluster_fabric_wh"]
                + pb["rack_host_wh"]
                + pb["vrm_pdn_wh"]
                + pb["active_silicon_wh"]
            )
            self.assertAlmostEqual(total_wh, pb["utility_wh"], places=5)
            self.assertAlmostEqual(sum(pb["shares_of_utility"].values()), 1.0, places=3)
            g = pb["co2e_g"]
            total_g = g["facility"] + g["fleet_idle"] + g["cluster_fabric"] + g["rack_host"] + g["vrm_pdn"] + g["active_silicon"]
            self.assertAlmostEqual(total_g, g["utility"], places=5)

        # Footprint attaches power_breakdown, meter_boundary, rack_profile, and non-GPU idle floor
        fp = tc.footprint(
            {"model": "deepseek/deepseek-r1", "provider_name": "DeepInfra", "native_tokens_prompt": 1000, "native_tokens_completion": 200},
            offline=True,
        )
        self.assertIsNotNone(fp.power_breakdown)
        self.assertIn(fp.provenance["meter_boundary"], {m["it_boundary"] for m in tc.METER_BOUNDARIES.values()})
        self.assertIn(fp.provenance["rack_profile"], tc.RACK_PROFILES)

        fp_cb = tc.footprint(
            {"model": "meta-llama/llama-3.3-70b-instruct", "provider_name": "Cerebras", "native_tokens_prompt": 200, "native_tokens_completion": 100},
            offline=True,
        )
        self.assertEqual(fp_cb.provenance["non_gpu_idle_floor_pct"], 80.0)
        self.assertTrue(any("80% TDP" in n for n in fp_cb.notes))

        # OTel attributes and MCP server carry meter_boundary and power_breakdown
        attrs = otel.carbon_attributes(fp)
        self.assertEqual(attrs["gramly.energy.meter_boundary"], fp.provenance["meter_boundary"])
        mcp_out = mcp_server._tool_estimate_footprint(
            {"model": "deepseek/deepseek-r1", "provider": "DeepInfra", "prompt_tokens": 1000, "output_tokens": 200}
        )
        self.assertEqual(mcp_out["meter_boundary"], fp.provenance["meter_boundary"])
        self.assertIsNotNone(mcp_out["power_breakdown"])


if __name__ == "__main__":
    unittest.main()
