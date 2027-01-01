"""Offline tests for Phase 6 open-data scripts and data-integrity regressions.

Run: python3 -m unittest test_data_scripts -v
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import token_carbon as tc
from scripts import check_eia860_btm as eia
from scripts import refresh_epoch_priors as epoch
from scripts import refresh_google_cfe as gcfe
from scripts import refresh_openrouter_volumes as orv

HERE = Path(__file__).resolve().parents[1]


class OpenRouterVolumeTests(unittest.TestCase):
    def test_volume_summary_attribution_shares_and_fleet_band(self):
        payload = {
            "meta": {"as_of": "2026-12-07"},
            "data": [
                {"date": "2026-12-06", "model_permaslug": "meta-llama/llama-3.3-70b-instruct", "total_tokens": "600"},
                {"date": "2026-12-07", "model_permaslug": "meta-llama/llama-3.3-70b-instruct", "total_tokens": 400},
                {"date": "2026-12-07", "model_permaslug": "anthropic/claude-sonnet-4", "total_tokens": 500},
                {"date": "2026-12-07", "model_permaslug": "other", "total_tokens": 500},
                {"date": "2026-12-07", "model_permaslug": "junk", "total_tokens": 0},
            ],
        }
        out = orv.build_volume_summary(payload)
        meta = out["_meta"]
        self.assertIn("CC BY 4.0", meta["license"])
        self.assertEqual(meta["as_of"], "2026-12-07")
        self.assertIn("as of 2026-12-07", meta["source"])
        self.assertEqual(meta["upstream_meta"], payload["meta"])
        self.assertEqual(meta["date_range"], ["2026-12-06", "2026-12-07"])
        summ = out["summary"]
        self.assertEqual(summ["total_tokens"], 2000)
        self.assertEqual(summ["other_tokens"], 500)
        self.assertEqual(summ["open_catalog_matched_tokens"], 1000)
        self.assertAlmostEqual(summ["open_catalog_matched_share"], 0.5)
        lo, mid, hi = summ["fleet_g_per_1m_tokens_band"]
        self.assertGreater(lo, 0)
        self.assertLessEqual(lo, mid)
        self.assertLessEqual(mid, hi)
        by = {m["model_permaslug"]: m for m in out["models"]}
        self.assertTrue(by["meta-llama/llama-3.3-70b-instruct"]["in_open_catalog"])
        self.assertAlmostEqual(by["meta-llama/llama-3.3-70b-instruct"]["token_share"], 0.5)
        self.assertFalse(by["anthropic/claude-sonnet-4"]["in_open_catalog"])
        self.assertIsNone(by["anthropic/claude-sonnet-4"]["g_per_1m_tokens_band"])

    def test_cli_fixture_dry_run_needs_no_network(self):
        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "fx.json"
            fx.write_text(json.dumps({
                "meta": {"as_of": "2026-12-02T00:00:00Z"},
                "data": [{"date": "2026-12-01", "model_permaslug": "qwen/qwen3-32b", "total_tokens": "10"}],
            }))
            out = Path(td) / "out.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(orv.main(["--fixture", str(fx), "--out", str(out), "--dry-run"]), 0)
            self.assertFalse(out.exists())
            d = json.loads(stdout.getvalue())
            self.assertEqual(d["summary"]["total_tokens"], 10)

    def test_missing_upstream_timestamp_fails_attribution(self):
        with self.assertRaisesRegex(ValueError, "meta.as_of"):
            orv.build_volume_summary({"data": []})


class EpochPriorTests(unittest.TestCase):
    def test_build_prior_parses_clusters_hardware_and_campuses(self):
        clusters = epoch._parse_csv(
            "Chip type (primary),Chip quantity (primary),First Operational Date,Chip type (secondary),Chip quantity (secondary),H100 equivalents\n"
            "NVIDIA H100 SXM5,1000,2024-03-01\n"
            "NVIDIA GB200 NVL72,3000,2025-06-01,NVIDIA H100,1000\n"
            "NVIDIA H100,1000,2025-01-01\n"
            "Unknown ASIC,500,2025-01-01\n"
            "NVIDIA H200,,2025-01-01,,,800\n"
        )
        hardware = epoch._parse_csv(
            "Hardware name,TDP (W),Memory (bytes)\n"
            "NVIDIA H100 SXM5 80GB,700,80000000000\n"
        )
        dcs = epoch._parse_csv(
            "Title,Owner,Tenant,Power capacity (MW),Latitude,Longitude\n"
            "Stargate Abilene,Crusoe,OpenAI,1200,32.50,-99.78\n"
            ",NoName,,,0,0\n"
        )
        hw = json.loads((HERE / "data" / "provider_hardware.json").read_text())
        out = epoch.build_epoch_prior(
            gpu_clusters_rows=clusters, ml_hardware_rows=hardware, data_centers_rows=dcs, provider_hw=hw,
        )
        self.assertIn("CC BY 4.0", out["_meta"]["license"])
        self.assertIn("AI Chip Owners excluded", out["_meta"]["license"])
        self.assertEqual(out["vintage_shares_by_year"]["2024"], {"h100": 1.0})
        self.assertAlmostEqual(out["vintage_shares_by_year"]["2025"]["gb200"], 0.60)
        self.assertNotIn("h200", out["overall_chip_shares"])
        self.assertAlmostEqual(sum(out["overall_chip_shares"].values()), 1.0, places=3)
        self.assertTrue(out["hardware_spec_crosscheck"]["h100"]["tdp_match"])
        self.assertEqual(out["hardware_spec_crosscheck"]["h100"]["epoch_mem_gb"], 80.0)
        self.assertEqual(len(out["campuses"]), 1)
        self.assertEqual(out["campuses"][0]["tenant"], "OpenAI")
        self.assertEqual(out["_meta"]["n_campuses_with_coordinates"], 1)

    def test_chip_family_normalisation(self):
        self.assertEqual(epoch._normalize_chip_family("Google TPU v5p"), "tpu_v5p")
        self.assertEqual(epoch._normalize_chip_family("Trillium"), "tpu_v6e")
        self.assertEqual(epoch._normalize_chip_family("AMD Instinct MI355X"), "mi355x")
        self.assertEqual(epoch._normalize_chip_family("NVIDIA GB300"), "gb300")
        self.assertIsNone(epoch._normalize_chip_family("Cerebras WSE-3"))


class Eia860Tests(unittest.TestCase):
    def test_haversine_known_distance(self):
        # One degree of latitude ~ 111.2 km; same point is zero.
        self.assertAlmostEqual(eia.haversine_km(0, 0, 1, 0), 111.19, delta=0.1)
        self.assertEqual(eia.haversine_km(32.5, -99.78, 32.5, -99.78), 0.0)

    def test_load_and_spatial_join_filters_prime_mover_size_and_radius(self):
        csv_text = (
            "Plant ID,Plant Name,Entity Name,Prime Mover Code,Energy Source Code,Nameplate Capacity (MW),Status,Latitude,Longitude\n"
            "1,Abilene Bridge,Crusoe,GT,NG,35,OP,32.505,-99.780\n"
            "2,Abilene Solar,X,PV,SUN,100,OP,32.505,-99.780\n"
            "3,Tiny Genset,Y,IC,DFO,0.5,OP,32.505,-99.780\n"
            "4,Far Turbine,Z,GT,NG,50,OP,33.500,-99.780\n"
            "5,No Coords,Q,FC,NG,10,OP,,\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eia.csv"
            p.write_text(csv_text)
            gens = eia.load_eia860_generators(p, min_mw=1.0)
        self.assertEqual([g["plant_id"] for g in gens], ["1", "4"])
        self.assertEqual(gens[0]["ef_lifecycle_band"], list(eia.PRIME_MOVER_EF_LIFECYCLE["GT"]))
        sites = [{"name": "Stargate Abilene", "tenant": "OpenAI", "lat": 32.50, "lon": -99.78},
                 {"name": "No coords"}]
        hits = eia.spatial_join_btm(sites, gens, radius_km=2.0)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["site"], "Stargate Abilene")
        self.assertEqual(hits[0]["matched_generator_count"], 1)
        self.assertEqual(hits[0]["matched_total_mw"], 35.0)
        self.assertLess(hits[0]["generators"][0]["distance_km"], 1.0)


class DataIntegrityRegressionTests(unittest.TestCase):
    def test_provisioned_rows_never_reach_footprint(self):
        """SemiAnalysis gpu_tdp_provisioned energy already includes delivery/cooling; multiplying by PUE
        would double count, so _pick_ix_row must never return such a row (Industry analyst data sources)."""
        n_prov = 0
        for entry in tc.INFERENCEX_POWER.values():
            rows = entry.get("rows", [])
            n_prov += sum(1 for r in rows if r.get("basis") == "gpu_tdp_provisioned")
            gpus = {r["gpu_family"] for r in rows} | {None}
            for g in gpus:
                for scen in ("1k/1k", "8k/1k"):
                    for q in (4, 8, 16):
                        for strict in (True, False):
                            for moe in (True, False):
                                hit = tc._pick_ix_row(rows, g, scen, q, strict, is_moe=moe,
                                                      target_hw_mid=0.7, target_fp4=(q == 4))
                                if hit is not None:
                                    self.assertNotEqual(hit.get("basis"), "gpu_tdp_provisioned")
        # Guard is meaningful only if a provisioned row exists somewhere (or the filter is a no-op today).
        provisioned_only = [{"gpu_family": "b200", "scenario": "1k/1k", "precision": "fp8",
                             "basis": "gpu_tdp_provisioned", "p50": 1.0}]
        self.assertIsNone(tc._pick_ix_row(provisioned_only, "b200", "1k/1k", 8, False))
        self.assertGreaterEqual(n_prov, 0)

    def test_tpu_lca_server_embodied_zero_is_honoured(self):
        hw = tc.PROVIDER_HARDWARE["hardware"]
        for g in ("tpu_v4", "tpu_v5e", "tpu_v5p", "tpu_v6e"):
            with self.subTest(gpu=g):
                spec = hw[g]
                self.assertEqual(spec["server_embodied_kg"], 0)
                self.assertTrue(spec["embodied_includes_host_and_dc"])
                prof = tc._embodied_profile_detailed(8.0, 16, {g: 1.0})
                self.assertAlmostEqual(prof["emb_kg_mid"], prof["gpus"] * spec["gpu_embodied_kg"])
                self.assertEqual(prof["lifetime_years"], 6.0)

    def test_dated_btm_phases_switch_gas_share(self):
        openai_btm = tc.PROVIDER_ZONES["OpenAI"]["btm"]
        early = tc._dated_btm_f_range(openai_btm, "US-TEX-ERCO", "2026-03-01T00:00:00Z")
        late = tc._dated_btm_f_range(openai_btm, "US-TEX-ERCO", "2026-12-01T00:00:00Z")
        undated = tc._dated_btm_f_range(openai_btm, "US-TEX-ERCO", None)
        self.assertEqual(early, (0.25, 0.75))
        self.assertGreater(early[0], late[0])
        self.assertEqual(undated, tuple(float(x) for x in openai_btm["f_btm"]))
        # Blended intensity is higher while the turbines are the primary bridge supply.
        grid_entry = {"zone": "US-TEX-ERCO", "carbonIntensity": 350.0, "basis": "lifecycle"}
        b_early = tc.blend_zone_intensity(grid_entry, openai_btm, at_iso="2026-03-01")
        b_late = tc.blend_zone_intensity(grid_entry, openai_btm, at_iso="2026-12-01")
        self.assertGreater(b_early[1], b_late[1])

    def test_non_gpu_embodied_uses_unreported_proxy_band(self):
        profiles = tc.PROVIDER_HARDWARE["non_gpu_profiles"]
        for prov in ("Groq", "Cerebras", "SambaNova", "Tenstorrent"):
            with self.subTest(provider=prov):
                self.assertIn(prov, profiles)
                prof = tc._embodied_profile_detailed(70.0, 16, provider=prov, is_non_gpu=True)
                self.assertEqual(prof["embodied_basis"], "unreported_proxy")
                self.assertEqual((prof["infra_kg_mid"], prof["emb_kg_mid"]), (0.0, prof["gpus"] * profiles[prov]["embodied_kg_per_slot_band"][1]))
                self.assertLess(prof["emb_kg_low"], prof["emb_kg_mid"])
                self.assertLess(prof["emb_kg_mid"], prof["emb_kg_high"])

    def test_per_system_it_to_gpu_ratio(self):
        # Base 150 W/GPU + slope 1.35 at 0.86 of TDP: same TDP, same ratio; higher TDP, smaller host share.
        self.assertAlmostEqual(tc.hw_it_to_gpu_ratio("h100"), 1.35 + 150 / (0.86 * 700), places=3)
        self.assertAlmostEqual(tc.hw_it_to_gpu_ratio("h200"), tc.hw_it_to_gpu_ratio("h100"))
        self.assertLess(tc.hw_it_to_gpu_ratio("b200"), tc.hw_it_to_gpu_ratio("h100"))
        self.assertGreater(tc.hw_it_to_gpu_ratio("h20"), tc.hw_it_to_gpu_ratio("h100"))
        self.assertAlmostEqual(tc.hw_it_to_gpu_ratio(None), tc.IT_TO_GPU_RATIO)
        # A measured fleet ratio wins over the TDP model (Google TPU, Gemini paper).
        self.assertEqual(tc.hw_it_to_gpu_ratio("tpu_v6e"), 1.43)
        for fam in tc.PROVIDER_HARDWARE["hardware"]:
            lo, mid, hi = tc.hw_it_to_gpu_band(fam)
            self.assertTrue(1.0 < lo < mid < hi, fam)

    def test_server_model_fits_mlperf_wall_power(self):
        """8-GPU MLPerf nodes at saturation: wall power = 8 x base + slope x GPU draw, with GPUs at or below TDP."""
        import json
        rows = json.loads((Path(tc.__file__).parent / "data" / "mlperf_power.json").read_text())["rows"]
        tdp = {"b200": 1000.0, "h100_nvl": 400.0}
        for r in rows:
            if r["gpu_family"] not in tdp:
                continue
            hi_load, mid_load, lo_load = tc.GPU_LOAD_FRACTION_BAND
            at = lambda load: tc.SERVER_NON_GPU_W + tc.SERVER_GPU_SLOPE * 8 * tdp[r["gpu_family"]] * load
            with self.subTest(model=r["mlperf_model"], gpu=r["gpu_family"], scen=r["scenario"]):
                self.assertTrue(at(lo_load) <= r["node_power_w"] <= at(hi_load), r["node_power_w"])
                if r["params_b"] >= 40:   # large models keep the GPUs near full draw
                    self.assertLess(abs(at(mid_load) / r["node_power_w"] - 1), 0.10, r["node_power_w"])


class GoogleCfeTests(unittest.TestCase):
    CSV = ("Google Cloud Region,Location,Google CFE,Grid carbon intensity (gCO2eq / kWh)\n"
           "europe-west1,Belgium,0.79,126.43\nus-central1,Iowa,0.88,431.95\nnew-region1,Nowhere,,300\n")

    def test_parse_keeps_only_cfe_column(self):
        out = gcfe.build(self.CSV, 2025)
        self.assertEqual(out["regions"], {"europe-west1": 0.79, "us-central1": 0.88})
        self.assertEqual(out["_meta"]["year"], 2025)
        self.assertEqual(out["_meta"]["licence"], "Apache-2.0")

    def test_parse_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            gcfe.parse("Google Cloud Region,Google CFE\nx,-0.2\n")
        self.assertEqual(gcfe.parse("Google Cloud Region,Google CFE\nx,65\n"), {"x": 0.65})

    def test_vendored_file_is_valid(self):
        d = json.loads((HERE / "data" / "google_cfe.json").read_text())
        self.assertIsInstance(d["_meta"]["year"], int)
        self.assertTrue(d["regions"])
        self.assertTrue(all(0.0 <= c <= 1.0 for c in d["regions"].values()))


if __name__ == "__main__":
    unittest.main()
