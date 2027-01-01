"""Recurrent prefix sensitivity leaves the original request intact."""
import json
import shutil
import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path

import token_carbon as tc

QWEN = "qwen/qwen3.5-397b-a17b"
ROOT = Path(__file__).resolve().parents[1]


def request(cached, model=QWEN, **kwargs):
    gen = dict(model=model, tokens_prompt=33024, tokens_completion=64,
               native_tokens_cached=cached)
    return tc.footprint(gen, offline=True, hardware="H100", **kwargs)


class CacheRecompute(unittest.TestCase):
    def test_reference_and_range(self):
        fp = request(32768, pue=1, batch=64)
        self.assertAlmostEqual(fp.energy_wh, 0.13084394322113987)
        self.assertAlmostEqual(fp.energy_wh_high, 0.36747843897919874)
        self.assertEqual((fp.tokens_in_uncached, fp.tokens_in_cached), (256, 32768))
        info = json.loads(json.dumps(asdict(fp)))["provenance"]["cache_reuse"]
        self.assertIsNone(info["restored_prefix_tokens"])
        self.assertEqual(info["assumed_skipped_tokens"], 32768)
        cold = info["full_recompute"]
        self.assertTrue(cold["above_energy_range"])
        self.assertAlmostEqual(cold["energy_wh"], 0.8259598237224021)
        self.assertIn("Recomputing the full prompt", fp.summary())

    def test_usage_and_grid(self):
        gen = dict(model=QWEN, tokens_prompt=33024, tokens_completion=64)
        usage = {"prompt_tokens_details": {"cached_tokens": 32768, "cache_write_tokens": 128}}
        opts = dict(pue=1.4, batch=1, zones=["FR"])
        fp = tc.footprint(gen, usage=usage, offline=True, hardware="H100", **opts)
        cold = fp.provenance["cache_reuse"]["full_recompute"]
        ref = request(0, **opts)
        self.assertEqual(fp.tokens_in_cache_write, 128)
        self.assertEqual(cold["energy_wh"], ref.energy_wh)
        self.assertEqual(cold["usage_g_mid"], ref.usage_g_mid)
        self.assertFalse(cold["above_energy_range"])
        self.assertNotIn("native_tokens_cached", gen)

    def test_scope(self):
        for x in (request(0), request(32768, "openai/gpt-oss-120b"),
                  request(32768, "openai/gpt-oss-20b"), request(32768, "qwen/qwen3-30b-a3b")):
            self.assertNotIn("cache_reuse", x.provenance)
        self.assertEqual(request(40000).provenance["cache_reuse"]["assumed_skipped_tokens"], 33024)

    @unittest.skipUnless(shutil.which("node"), "Node required for browser parity")
    def test_browser(self):
        script = """
const t=require('./docs/estimator.js'), p={...t.PROV[0],pueBand:[1,1,1]};
function calc(id,c) {
 const m=t.MODELS.find(x=>x[1]===id);
 return t.cacheRecompute(m,p,64,256,c,1,'h100','single_node',{md:500,lo:500,hi:500});
}
const q="qwen/qwen3.5-397b-a17b";
console.log(JSON.stringify([calc(q,32768),calc(q,0),calc("openai/gpt-oss-120b",32768)]));
"""
        cold, miss, sliding = json.loads(subprocess.check_output(["node", "-e", script], cwd=ROOT))
        ref = request(32768, pue=1, batch=64).provenance["cache_reuse"]["full_recompute"]
        self.assertAlmostEqual(cold["whMid"], ref["energy_wh"])
        self.assertAlmostEqual(cold["usageMid"], ref["energy_wh"] * 0.5)
        self.assertIsNone(miss)
        self.assertIsNone(sliding)
