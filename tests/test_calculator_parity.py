"""Automated fidelity check between token_carbon.py and the JS estimator in docs/estimator.js.

Note on fidelity vs. accuracy:
  - This test suite verifies **fidelity** (exact mathematical parity between Python and JS).
  - Empirical **accuracy** against external measurements (ML.ENERGY v3, InferenceX, MLPerf Power,
    Token-Energy Law, SIMPLE, Vellaisamy et al., and published literature anchors) is tested in
    `test_calibration.py` and `scripts/validate_model.py`.

Run: python3 -m unittest test_calculator_parity -v
"""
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

FAKE_DCS = {
    "aws-eu-west-1": {"zoneKey": "IE"},
    "aws-eu-north-1": {"zoneKey": "SE-SE3"},
    "aws-us-east-1": {"zoneKey": "US-MIDA-PJM"},
    "aws-us-east-2": {"zoneKey": "US-MIDA-PJM"},
    "aws-us-west-2": {"zoneKey": "US-NW-PACW"},
    "gcp-europe-west1": {"zoneKey": "BE"},
    "gcp-europe-west4": {"zoneKey": "NL"},
    "gcp-us-central1": {"zoneKey": "US-MIDW-MISO"},
    "gcp-us-east5": {"zoneKey": "US-MIDA-PJM"},
    "azure-swedencentral": {"zoneKey": "SE-SE3"},
    "azure-eastus": {"zoneKey": "US-MIDA-PJM"},
    "azure-eastus2": {"zoneKey": "US-MIDA-PJM"},
}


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
  const meter = p.pueBand[1] * e.itMid;
  const [meterLo, meterHi] = combineLogRss(meter, [[e.itLo, e.itMid, e.itHi], p.pueBand]);
  const zs = p.zones.map(z => { const [lo, md, hi] = blendZone(z, p.btm); return {lo, md, hi}; });
  const loI = Math.min(...zs.map(x => x.lo));
  const hiI = Math.max(...zs.map(x => x.hi));
  const mdI = wMean(p.zones, zs.map(x => x.md), p.zw);
  const useMid = mdI * meter / 1000;
  const [useLo, useHi] = combineLogRss(useMid, [[meterLo, meter, meterHi], [loI, mdI, hiI]]);
  return {
    name: c.name, tier: e.tier,
    e_lo: meterLo, e_mid: meter, e_hi: meterHi,
    g_lo: useLo, g_mid: useMid, g_hi: useHi,
    emb_mid: e.emb / 1000,
    split: (() => { const t = tokenSplit(e, useMid + e.emb / 1000, c.uncached_in + c.cached_in, c.out_tokens);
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

        with mock.patch("grid.intensity", return_value=None), mock.patch("grid.data_centers", return_value=FAKE_DCS):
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
