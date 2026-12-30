"""Service identities, workload eligibility and execution geography are independent."""
import datetime
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from shutil import which

import report
import router
import token_carbon as tc
import usage_import as ui
from scripts import build_disclosure_index as index, watch_disclosure as watch

MODEL = "openai/gpt-oss-120b"


class CatalogueTests(unittest.TestCase):
    def test_identity_and_scope(self):
        services = tc.CATALOGUE["services"]
        self.assertEqual(len(services), 163)
        self.assertEqual(len({s["slug"] for s in services.values() if "slug" in s}), 137)
        self.assertFalse(tc.PROVIDER_ZONES.keys() - services.keys())
        self.assertEqual(tc.provider_key("SpaceXSI"), "xAI")
        self.assertEqual(tc.provider_key("ModelRun [by Modular]"), "ModelRun")
        self.assertEqual(tc.provider_key("Modular"), "Modular")
        self.assertEqual(tc.provider_key("google-vertex"), "Google")
        self.assertEqual(tc.provider_key("Google AI Studio"), "Google AI Studio")
        self.assertEqual(tc.provider_key("new provider"), "new provider")
        self.assertEqual(tc.provider_zones("io.net"), tc.provider_zones("Io Net"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            tc._provider_aliases({"A": {"label": "B"}, "B": {"label": "Bee"}})
        rows = index.catalogue_rows(json.loads(index.OUT_JSON.read_text()))
        self.assertEqual(sum(bool(r["company"]) for r in rows), 55)
        self.assertTrue(all(r["url"].startswith("https://") for r in rows))
        service = {r["key"]: r for r in rows}
        self.assertEqual(service["TypeSafe"]["estimate"], "Specialist")
        self.assertEqual(service["Cohere"]["estimate"], "Text only")
        self.assertEqual(service["Scaleway Serverless"]["company"], "")
        self.assertEqual(service["Stealth"]["status"], "unresolved")

    def test_no_text_fallback(self):
        for gen in ({"model": "typesafe/jev-1.16:free"}, {"model": "cohere/embed-5-fast"},
                    {"model": MODEL, "provider_name": "Celeris"},
                    {"model": MODEL, "workload": "multimodal_understanding"}):
            with self.assertRaisesRegex(ValueError, "Unsupported workload"):
                tc.footprint(gen, total_b=8, active_b=8, offline=True)
            with self.assertRaisesRegex(ValueError, "Unsupported workload"):
                router.score_endpoint({**gen, "model_id": gen["model"]})
        self.assertIsNone(tc.unsupported_workload(MODEL, "Cohere", "text"))
        self.assertIsNone(tc.unsupported_workload(MODEL, "Inworld"))
        self.assertIsNone(tc.provider_zones("TypeSafe"))
        for key in ("Inworld", "Celeris", "Hyperbolic"):
            self.assertEqual(tc.provider_zones(key), (tc._expand(["@US"]), "declared"))
        self.assertEqual(tc.unsupported_workload("typesafe/jev-router"), "routing")

    @unittest.skipUnless(which("node"), "requires Node")
    def test_browser_guard(self):
        subprocess.run(["node", "-e", """
const e = require('./docs/estimator.js'), assert = require('node:assert/strict');
assert.equal(e.providerKey('SpaceXSI'), 'xAI');
assert.equal(e.unsupportedWorkload('typesafe/jev-1.16:free'), 'decisions');
assert.equal(e.unsupportedWorkload('openai/gpt-oss-120b','Inworld'), null);
assert.throws(()=>e.estimateIT(['x','cohere/embed-5-fast'],{}), /Unsupported workload/);
assert.throws(()=>e.estimateIT(['x','custom'],{workload:'video'}), /Unsupported workload/);
"""], check=True)

    def test_endpoint_region_is_provider_specific(self):
        zones = tc.candidate_zones
        self.assertEqual(zones("Amazon Bedrock", data_region="europe", endpoint_region="eu-north-1")[0],
                         ["aws:eu-north-1"])
        self.assertEqual(zones("Amazon Bedrock", endpoint_region="aws:us-west-2")[0], ["aws:us-west-2"])
        self.assertEqual(zones("Google", endpoint_region="eu-north-1"), zones("Google"))
        for args in (("amazon-bedrock/us-east-1", None), (None, "us")):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                zones("Amazon Bedrock", *args, endpoint_region="eu-north-1")
        self.assertEqual(zones("Scaleway Serverless")[0], ["FR"])
        self.assertTrue(tc.provider_serves("Scaleway Serverless", "scaleway/paris", MODEL)[0])

    def test_sdk_and_import_keep_observed_region(self):
        record = dict(model=MODEL, provider_name="Amazon Bedrock", endpoint_region="us-west-2",
                      data_region="us", usage={"prompt_tokens": 500, "completion_tokens": 30})
        gen, _ = tc.normalize_response(record)
        self.assertEqual(gen["endpoint_region"], "us-west-2")
        self.assertIn("us-west-2", report.estimate_response(record)["loc"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.jsonl"
            path.write_text(json.dumps({**record, "tokens_prompt": 500, "tokens_completion": 30}))
            calls, _ = ui.parse_openrouter(path)
            self.assertEqual(calls[0].endpoint_region, "us-west-2")
            self.assertIn("us-west-2", report.estimate_call(calls[0])["loc"])
            path.write_text(json.dumps({**record, "workload": "image", "tokens_prompt": 100}))
            images, _ = ui.parse_openrouter(path)
            self.assertIn("Unsupported workload", report.estimate_call(images[0])["err"])
        self.assertIn("usage_revision", ui.parse_settings("openrouter", ""))


class DiscoveryTests(unittest.TestCase):
    def test_alias_new_missing_and_invalid_rows(self):
        services = {"A": {"slug": "aa", "label": "Alpha"}, "B": {"slug": "bb", "label": "Bee"}}
        rows = [{"slug": "aa", "name": "A2"}, {"slug": "cc", "name": "Bee"}]
        state, events = watch.registry_changes(rows, {}, services, set())
        self.assertEqual(state["names"]["bb"], "B")
        self.assertEqual(state["missing"], ["bb"])
        text = watch.render(events, datetime.date(2026, 12, 30))
        for term in ("possible alias of B", "Name changed", "Without location", "truncation"):
            self.assertIn(term, text)
        self.assertEqual(watch.registry_changes(rows, state, services, set())[1], [])
        for bad in [[], rows * 2, [{}]]:
            self.assertEqual(watch.registry_changes(bad, state, services, set())[0], state)

    def test_watch_reuses_fetch_and_keeps_prior_on_error(self):
        registry = {}
        rows = [{"name": "Azure", "slug": "azure", "datacenters": ["US"]}]
        disc = {"providers": {"Azure": {}}}
        _, events = watch.check_openrouter(disc, {}, lambda _: (200, "", json.dumps({"data": rows})), registry=registry)
        self.assertIn("azure", registry["names"])
        self.assertTrue(any(e["kind"] == "catalogue" for e in events))
        prior = {"openrouter": {"Hyperbolic": ["US"]}}
        payload = {"data": [{"name": "Hyperbolic", "slug": "hyperbolic", "datacenters": ["DE"]}]}
        current, events = watch.check_openrouter(disc, prior, lambda _: (200, "", json.dumps(payload)), registry=registry)
        self.assertEqual(current["Hyperbolic"], ["DE"])
        self.assertEqual(events[0]["kind"], "openrouter")
        before = registry.copy()
        watch.check_openrouter(disc, {}, lambda _: (500, "", ""), registry=registry)
        self.assertEqual(before, registry)
