"""Automated fidelity check between token_carbon.py and the JS estimator in docs/estimator.js.

Note on fidelity vs. accuracy:
  - This test suite verifies **fidelity** (exact mathematical parity between Python and JS).
  - Empirical **accuracy** against external measurements (ML.ENERGY v3, InferenceX, MLPerf Power,
    Token-Energy Law, SIMPLE, Vellaisamy et al., and published literature anchors) is tested in
    `test_calibration.py` and `scripts/validate_model.py`.

Run: python3 -m unittest test_calculator_parity -v
"""
import dataclasses
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import token_carbon as tc

HERE = Path(__file__).resolve().parents[1]
HTML_PATH = HERE / "docs" / "calculator.html"
CORE_PATH = HERE / "docs" / "estimator.js"
CASES_PATH = HERE / "data" / "calculator_parity_cases.json"


def _extract_js() -> str:
    html = HTML_PATH.read_text()
    m = re.search(r"<script>\s*(.*?)\s*</script>", html, re.S)
    if not m:
        raise AssertionError("No <script> block found in docs/calculator.html")
    return m.group(1)


class CalculatorParityTests(unittest.TestCase):
    def test_calculator_links_use_matching_model_ids(self):
        js = _extract_js()
        models = json.loads(re.search(r"const MODELS=(.*?);", CORE_PATH.read_text(), re.S)[1].replace(",\\n]", "]"))
        ids = {m[1] for m in models}
        rows = js.split("const PARETO_MODELS=[", 1)[1].split("];", 1)[0]
        links = [line for line in rows.splitlines() if "calcIdx:" in line]
        self.assertGreaterEqual(len(links), 3)
        for line in links:
            key = re.search(r'k:"([^"]+)"', line)[1]
            model = re.search(r'calcIdx:modelIndex\("([^"]+)"\)', line)[1]
            self.assertIn(model, ids)
            self.assertEqual(key, model.split("/")[1])
        for model in re.findall(r'\b(?:ma|mb|m):modelIndex\("([^"]+)"\)', js):
            self.assertIn(model, ids)

    def test_web_constants_in_sync_with_python(self):
        from scripts import sync_web_constants as swc
        self.assertTrue(
            swc.sync_html(check_only=True),
            "docs/estimator.js constants are out of sync with Python/JSON; run: python3 scripts/sync_web_constants.py",
        )

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_load_ranges_include_the_providers_sites(self):
        script = ("const E=require(process.argv[1]);console.log(JSON.stringify(E.gridSpread({lo:20,md:100,hi:400},{pueBand:[1.1,1.2,1.5]})))")
        low, high = json.loads(subprocess.check_output(["node", "-e", script, str(CORE_PATH)], text=True))
        self.assertAlmostEqual(low, 0.2 * 1.1 / 1.2)
        self.assertAlmostEqual(high, 4 * 1.5 / 1.2)

    def test_side_by_side_verdict_matches_the_router(self):
        import router
        cases = []
        for name, other, grids, same in (("far", 9.0, (100, 100, 100), False), ("near", 1.3, (100, 100, 100), False),
                                         ("wide grid", 6.0, (20, 100, 700), False), ("same model", 9.0, (100, 100, 100), True)):
            ends, web = [], []
            for tag, mid in (("a", 1.0), ("b", other)):
                lo, hi = mid * 0.8, mid * 1.6
                g = [v * mid for v in grids] if same else list(grids)
                wh = 1000 * mid / g[1]
                ends.append(router.EndpointScore(
                    tag, tag, None, intensity_low=g[0], intensity_mid=g[1], intensity_high=g[2], pue=1.2, pue_low=1.1, pue_high=1.4,
                    model="m" if same else tag, hardware_class="h100", carbon_g_low=lo, carbon_g_mid=mid, carbon_g_high=hi,
                    energy_wh_low=wh, energy_wh_mid=wh, energy_wh_high=wh, it_wh_mid=wh))
                web.append({"m": ["", "m" if same else tag, 1, 1, 16], "p": {"tag": tag, "pueBand": [1.1, 1.2, 1.4]}, "cacheWarm": True,
                            "e": {"hw": {"cls": "h100", "nonGpu": False}, "emb": 0}, "meter": wh, "loI": g[0], "mdI": g[1], "hiI": g[2],
                            "totLo": lo, "totMid": mid, "totHi": hi})
            cases.append((name, ends, web))
            if name == cases[0][0]:                # the same pair on chips we have no load readings for
                for chips in ("tpu_v6e", "mix:h100+trainium3"):
                    other_ends = [dataclasses.replace(x, hardware_class=chips) for x in ends]
                    other_web = [dict(w, e={**w["e"], "hw": {"cls": chips, "nonGpu": False}}) for w in web]
                    cases.append((chips, other_ends, other_web))
        # Every provider the router holds back for missing grid data is held back here, and no other.
        source = CORE_PATH.read_text(encoding="utf-8")
        self.assertEqual(json.loads(re.search(r"NO_GRID_DATA=(\[.*?\])", source)[1]),
                         [n for n, e in tc.PROVIDER_ZONES.items() if e.get("unresolved_region")])
        script = ("const E=require(process.argv[1]);console.log(JSON.stringify(JSON.parse(process.argv[2]).map(([a,b])=>"
                  "[E.pairedProbLower(a,b),E.comparisonLimit(a,b,'single_node')])))")
        got = json.loads(subprocess.check_output(["node", "-e", script, str(CORE_PATH), json.dumps([w for *_, w in cases])], text=True))
        for (name, (a, b), _), (score, limit) in zip(cases, got, strict=True):
            with self.subTest(name):
                self.assertAlmostEqual(score, router.paired_prob_lower(a, b), places=4)
                self.assertEqual(score >= 0.85 and not limit, not router.confidence_tie_set([a, b])["abstain"])

    def test_estimator_script_versions_follow_source_changes(self):
        from scripts import site_assets, sync_web_constants as swc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            (docs / "lab").mkdir(parents=True)
            calculator, label = docs / "calculator.html", docs / "lab/label.html"
            calculator.write_text('<script src="estimator.js"></script>')
            label.write_text('<script src="../estimator.js?v=abc"></script>')
            estimator = docs / "estimator.js"
            estimator.write_text("version1")
            with mock.patch.object(site_assets, "DOCS", docs), mock.patch.multiple(
                swc, ROOT=root, INDEX_HTML_PATH=calculator
            ):
                self.assertFalse(swc.sync_estimator_urls(check_only=True))
                self.assertIn("?v=abc", label.read_text())
                swc.sync_estimator_urls()
                self.assertTrue(swc.sync_estimator_urls(check_only=True))
                estimator.write_text("version2")
                self.assertFalse(swc.sync_estimator_urls(check_only=True))
                swc.sync_estimator_urls()
                url = site_assets.versioned("estimator.js")
                self.assertIn(f'src="{url}"', calculator.read_text())
                self.assertIn(f'src="../{url}"', label.read_text())
                label.write_text(label.read_text() * 2)
                with self.assertRaisesRegex(RuntimeError, "one estimator"):
                    swc.sync_estimator_urls(check_only=True)

    def test_dashboard_grids_follow_the_python_resolver_at_each_transition(self):
        from scripts.sync_web_constants import dashboard_profile

        with tc.grid.offline_mode(pinned=True):
            for provider in (None, *tc.PROVIDER_ZONES):
                if provider in tc.SPECIALIST_PROVIDERS:
                    with self.assertRaisesRegex(ValueError, "Unsupported workload"):
                        tc.footprint({"model": "openai/gpt-oss-120b", "provider_name": provider})
                    continue
                profile = dashboard_profile(provider)
                dates = [row["since"] for row in profile["dated"]]
                self.assertEqual(dates, sorted(set(dates), reverse=True))
                for row in (profile["defaultGrid"], *profile["dated"]):
                    day = row.get("since")
                    with self.subTest(provider=provider, day=day):
                        fp = tc.footprint({"model": "openai/gpt-oss-120b", "provider_name": provider,
                                           "created_at": day and day + "T12:00:00Z",
                                           "tokens_prompt": 500, "tokens_completion": 500})
                        self.assertEqual(row["zones"], sorted(z["zone"] for z in fp.zones))
                        self.assertEqual(row["conf"], fp.location_confidence)
                        self.assertEqual(row["pueBand"], fp.pue_band)
                        self.assertEqual(row["gridWeighting"], fp.provenance["grid_weighting"])
                        self.assertAlmostEqual(row["grid"]["md"], 1000 * fp.usage_g_mid / fp.energy_wh)

    def test_roundoff_cannot_change_dashboard_cache_version(self):
        from scripts.sync_web_constants import dashboard_grid

        grid = dashboard_grid("Azure", None)
        self.assertEqual(grid["gridWeighting"], "capacity_prior")
        with mock.patch.object(tc, "weighted_zone_mean", return_value=(grid["grid"]["md"] + 1e-12, True)):
            self.assertEqual(dashboard_grid("Azure", None), grid)

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_every_web_preset_uses_the_pinned_grid_and_weights(self):
        from scripts.sync_web_constants import WEB_PROVIDERS
        script = CORE_PATH.read_text() + """
console.log(JSON.stringify({cloud: CLOUD, rows: PROV.map(p => ({
  tag: p.tag, zones: p.zones, mid: wMean(p.zones, p.zones.map(z => blendZone(z, p.btm)[1]), p.zw)
}))}));
"""
        result = json.loads(subprocess.check_output(["node", "-"], input=script, text=True))
        with tc.grid.offline_mode(pinned=True):
            for key in tc.grid.REGION_FALLBACK:
                region = key.replace("-", ":", 1)
                with self.subTest(region=region):
                    self.assertEqual(result["cloud"].get(region), tc.grid.resolve_zone(region))
            for row, (_, provider, tag) in zip(result["rows"], WEB_PROVIDERS, strict=True):
                with self.subTest(tag=tag):
                    fp = tc.footprint({"model": "openai/gpt-oss-120b", "provider_name": provider,
                                       "tokens_prompt": 500, "tokens_completion": 500}, endpoint_tag=tag)
                    self.assertEqual(row["tag"], tag)
                    self.assertEqual(row["zones"], [z["zone"] for z in fp.zones])
                    self.assertAlmostEqual(row["mid"], 1000 * fp.usage_g_mid / fp.energy_wh)

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_endpoint_labels_match_python_workloads_and_disclosure(self):
        import label
        from scripts.sync_web_constants import WEB_MODELS, WEB_PROVIDERS

        page = (HERE / "docs" / "lab" / "label.html").read_text(encoding="utf-8")
        label_js = page.split("<script>", 1)[1].split("MODELS.forEach(", 1)[0]
        select = page.split('id="sel-reg">', 1)[1].split('</select>', 1)[0]
        regimes = re.findall(r'<option value="([^"]+)"', select)
        self.assertIn("large_ep", regimes)
        power = (HERE / "docs" / "dc-power-data.js").read_text()
        script = "\n".join([CORE_PATH.read_text(), power, label_js, "const regimes=" + json.dumps(regimes) + ";"]) + """
console.log(JSON.stringify(regimes.flatMap(reg => MODELS.flatMap(m => PROV.map(p => {
  const {gLo, gMid, gHi, disc, sess, m1, dq, meterBnd, pueCat, pbShares, costSess, loads} = evalEndpoint(m, p, 'auto', reg);
  return {model: m[1], tag: p.tag, reg, gLo, gMid, gHi, disc, sess, m1, dq, meterBnd, pueCat, pbShares, costSess, loads};
})))));
"""
        result = json.loads(subprocess.check_output(["node", "-"], input=script, text=True))
        index = json.loads((HERE / "data" / "disclosure_index.json").read_text(encoding="utf-8"))
        scores = {c["zones_key"]: c for c in index["companies"]}
        presets = [(reg, model, provider, tag) for reg in regimes for _, model in WEB_MODELS
                   for _, provider, tag in WEB_PROVIDERS]
        tol = json.loads(CASES_PATH.read_text())["_meta"]["tolerance_rel"]
        with tc.grid.offline_mode(pinned=True):
            for row, (regime, model, provider, tag) in zip(result, presets, strict=True):
                with self.subTest(tag=tag, model=model, regime=regime):
                    self.assertEqual((row["reg"], row["model"], row["tag"]), (regime, model, tag))
                    price = label._model_price_usd(model, uncached_in=80000, cached_in=720000, out_tokens=12000)
                    self.assertEqual(round(row["costSess"], 5) if row["costSess"] is not None else None, price)
                    score = scores.get(provider, {})
                    self.assertEqual(row["disc"], {"tier": score.get("tier"), "pts": score.get("points"),
                                                   "max": score.get("max_points"), "pct": score.get("share_pct")})
                    for key, calls, prompt, cached, out in (("sess", 40, 20000, 18000, 300),
                                                           ("m1", 1000, 1000, 0, 1000)):
                        fp = tc.footprint({"model": model, "provider_name": provider,
                                           "native_tokens_prompt": prompt, "native_tokens_cached": cached,
                                           "native_tokens_completion": out}, endpoint_tag=tag, serving_regime=regime)
                        self.assertAlmostEqual(row["gMid"], 1000 * fp.usage_g_mid / fp.energy_wh)
                        grid_band = fp.provenance["grid_intensity_g_per_kwh"]
                        self.assertAlmostEqual(row["gLo"], grid_band["min"])
                        self.assertAlmostEqual(row["gHi"], grid_band["max"])
                        self.assertEqual(row[key]["source"], fp.provenance["energy_source"])
                        if key == "sess":
                            self.assertEqual(row["dq"], tc.data_quality(fp.provenance, fp.location_confidence))
                            self.assertEqual(row["meterBnd"], fp.provenance["meter_boundary"])
                            cases = fp.load_scenarios()
                            self.assertEqual([c["key"] for c in row["loads"]], [c["key"] for c in cases])
                            for web, case in zip(row["loads"], cases):
                                self.assertAlmostEqual(web["lo"], case["usage_g_low"] * calls, delta=tol * web["lo"])
                                self.assertAlmostEqual(web["hi"], case["usage_g_high"] * calls, delta=tol * web["hi"])
                            self.assertEqual(row["pueCat"], tc.pue_meter_boundary(provider)["pue_category"])
                            for part, share in fp.power_breakdown["shares_of_utility"].items():
                                self.assertAlmostEqual(row["pbShares"][part], share, delta=.000051, msg=part)
                        # estimateIT returns embodied mg. The label adds them to operational grams.
                        for name, per_call in (("meterKwh", fp.energy_wh / 1000), ("emb", fp.embodied_g),
                                               ("embLo", fp.embodied_g_low), ("embHi", fp.embodied_g_high),
                                               ("lo", fp.usage_g_low + fp.embodied_g_low),
                                               ("mid", fp.usage_g_mid + fp.embodied_g),
                                               ("hi", fp.usage_g_high + fp.embodied_g_high)):
                            expected = per_call * calls
                            self.assertAlmostEqual(row[key][name], expected, delta=tol * expected,
                                                   msg=f"{key}.{name} for {model} on {tag}")

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_browser_warns_about_impossible_power_where_python_does(self):
        script = """
        const E = require(process.argv[1]);
        const out = {};
        for (const m of E.MODELS) for (const name of ["single_node", "interactive", "single_stream"])
          out[m[1] + "|" + name] = Object.fromEntries([1, 8, 64].map(b => [b, Boolean(E.powerWarning(m, {source: "tier3_moe_routing_physics", bMid: b}))]));
        const mixtral = ["Mixtral", "mistralai/mixtral-8x7b-instruct"];
        console.log(JSON.stringify([out, E.powerWarning(mixtral, {source: "tier3_moe_routing_physics", bMid: 64})]));
        """
        web, web_mixtral = json.loads(subprocess.run(["node", "-e", script, str(CORE_PATH)],
                                                   capture_output=True, text=True, check=True).stdout)
        warned = set()
        for key, by_batch in web.items():
            model, regime = key.split("|")
            if model not in tc.MODELS:
                continue
            fp = tc.footprint({"model": model, "native_tokens_prompt": 500, "native_tokens_completion": 500},
                              zones=["DE"], offline=True, serving_regime=regime)
            expected = (fp.provenance["implied_gpu_power_share"] or 0) > 1
            self.assertEqual(by_batch[str(fp.provenance["batch"])], expected, key)
            if expected:
                warned.add(key)
        # No model in the menu is over the limit at the precision we assume. Mixtral is, and both tools say so.
        fp = tc.footprint({"model": "mistralai/mixtral-8x7b-instruct", "native_tokens_prompt": 500, "native_tokens_completion": 500},
                          zones=["DE"], offline=True)
        self.assertGreater(fp.provenance["implied_gpu_power_share"], 1)
        self.assertIn(f"{fp.provenance['implied_gpu_power_share']:.0%} of the GPUs' power limit", web_mixtral)
        self.assertNotIn("openai/gpt-oss-120b|single_node", warned)

    def test_js_syntax_valid(self):
        # The page's inline script runs after estimator.js, so check them as one program.
        js = CORE_PATH.read_text() + "\n" + "\n".join(re.findall(r"<script>(.*?)</script>", HTML_PATH.read_text(), re.S))
        with tempfile.NamedTemporaryFile(suffix=".js", mode="w", delete=False) as f:
            f.write(js)
            tmp_path = Path(f.name)
        try:
            res = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"node --check failed:\n{res.stderr}")
        finally:
            tmp_path.unlink(missing_ok=True)

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_load_rule_matches_the_router(self):
        ratios = [0.0, 1.0, 1.5, 2.2, 2.23, 2.24, 3.0, 200.0]
        script = "const E=require(process.argv[1]);console.log(JSON.stringify(JSON.parse(process.argv[2]).map(r=>E.loadCouldReverse(1,r))))"
        web = json.loads(subprocess.run(["node", "-e", script, str(CORE_PATH), json.dumps(ratios)], check=True, capture_output=True, text=True).stdout)
        checks = [tc.load_check(1.0, r) for r in ratios]
        self.assertEqual(web, [bool(c and not c["holds_at_moderate_load"]) for c in checks])

    @unittest.skipUnless(shutil.which("node"), "node binary not available")
    def test_python_and_js_calculator_parity(self):
        spec = json.loads(CASES_PATH.read_text())
        cases = spec["cases"]
        tol = float(spec["_meta"]["tolerance_rel"])

        core = CORE_PATH.read_text()
        harness = (
            core
            + "\nconst CASES = "
            + json.dumps(cases)
            + """;
const out = CASES.map(c => {
  const m = MODELS.find(x => x[1] === c.model);
  const p = PROV.find(x => x.tag === c.provider_tag);
  if (!m || !p) throw new Error("Missing model/provider in JS: " + c.name);
  const gen = c.out_tokens / c.tps;
  const e = estimateIT(m, p, c.out_tokens, c.uncached_in, c.cached_in, gen, c.hardware, c.regime || "single_node");
  const {whMid:meter, whLo:meterLo, whHi:meterHi, usageLo:useLo, usageMid:useMid, usageHi:useHi, emb} =
    meterFootprint(e, p.pueBand, gridBand(p));
  return {
    name: c.name, tier: e.tier,
    e_lo: meterLo, e_mid: meter, e_hi: meterHi,
    g_lo: useLo, g_mid: useMid, g_hi: useHi,
    emb_mid: emb,
    split: (() => { const t = tokenSplit(e, useMid + emb, c.uncached_in + c.cached_in, c.out_tokens);
      return [t.unc, t.cac, t.gen]; })(),
    cv: (() => { const cv = contractView(p, {meter, meterLo, meterHi});
      return cv ? {m: cv.m, h: cv.h ? [cv.h.gLo / 1000, cv.h.gMid / 1000, cv.h.gHi / 1000] : null} : null; })(),
  };
});
console.log(JSON.stringify(out));
"""
        )
        res = subprocess.run(["node", "-"], input=harness, capture_output=True, text=True, check=True)
        js_rows = {r["name"]: r for r in json.loads(res.stdout)}

        with tc.grid.offline_mode(pinned=True):
            for c in cases:
                with self.subTest(case=c["name"]):
                    gen = {
                        "model": c["model"],
                        "provider_name": c["provider_name"],
                        "native_tokens_prompt": c["uncached_in"] + c["cached_in"],
                        "native_tokens_cached": c["cached_in"],
                        "native_tokens_completion": c["out_tokens"],
                        "generation_time": int(round(c["out_tokens"] / c["tps"] * 1000)),
                    }
                    hw_arg = None if c["hardware"] == "auto" else c["hardware"]
                    tag_arg = c["provider_tag"] if "/" in c["provider_tag"] else None
                    fp = tc.footprint(gen, endpoint_tag=tag_arg, hardware=hw_arg,
                                      serving_regime=c.get("regime", "single_node"))
                    jr = js_rows[c["name"]]

                    self.assertEqual(jr["tier"], fp.provenance["energy_tier"])
                    for key, py_val in [
                        ("e_lo", fp.energy_wh_low),
                        ("e_mid", fp.energy_wh),
                        ("e_hi", fp.energy_wh_high),
                        ("g_lo", fp.usage_g_low),
                        ("g_mid", fp.usage_g_mid),
                        ("g_hi", fp.usage_g_high),
                        ("emb_mid", fp.embodied_g),
                    ]:
                        rel = abs(jr[key] - py_val) / max(py_val, 1e-12)
                        self.assertLessEqual(
                            rel, tol,
                            f"{c['name']} {key}: JS={jr[key]:.6f} vs PY={py_val:.6f} (rel={rel*100:.2f}% > {tol*100:.1f}%)",
                        )

                    # Token-type split (energy-share allocation of operational + embodied grams).
                    ts = fp.token_split_g
                    for js_v, py_v, lbl in zip(jr["split"],
                                               (ts["input_uncached"], ts["input_cached"], ts["output"] + ts["reasoning"]),
                                               ("input_uncached", "input_cached", "generated")):
                        if py_v < 1e-12 and js_v < 1e-12:
                            continue
                        self.assertLessEqual(abs(js_v - py_v) / max(py_v, 1e-12), tol, f"{c['name']} split {lbl}: JS={js_v} PY={py_v}")

                    # Provider-contracts overlay: same matching type, same hourly-CFE band where one exists.
                    cv = fp.contract_views
                    self.assertEqual(jr["cv"] is None, cv is None, c["name"])
                    if cv:
                        self.assertEqual(jr["cv"]["m"], cv["matching"])
                        self.assertEqual(jr["cv"]["h"] is None, cv["hourly_cfe"] is None, c["name"])
                        if cv["hourly_cfe"]:
                            h = cv["hourly_cfe"]
                            for js_v, py_v in zip(jr["cv"]["h"], (h["g_low"], h["g_mid"], h["g_high"])):
                                self.assertLessEqual(abs(js_v - py_v) / max(py_v, 1e-12), tol, c["name"])


if __name__ == "__main__":
    unittest.main()
