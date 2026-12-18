"""Execution wiring: attach what actually ran to logged decisions, from Python and the command line."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import router

ROOT = Path(__file__).resolve().parents[1]

RESP = {
    "id": "gen-abc", "provider": "DeepInfra", "model": "openai/gpt-oss-120b",
    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
    "usage": {"prompt_tokens": 1400, "completion_tokens": 420, "prompt_tokens_details": {"cached_tokens": 0}},
}


def _score():
    ep = {"provider_name": "DeepInfra", "tag": "deepinfra/fp4", "status": 0, "quantization": "fp4",
          "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}}
    with router.tc.grid.offline_mode(True):
        return router.score_endpoint(ep, model="openai/gpt-oss-120b", prompt_tokens=1500, output_tokens=500)


class ExecutionFromResponse(unittest.TestCase):
    def test_reported_zero_cache_is_kept(self):
        ex = router.execution_from_openrouter(RESP)
        self.assertEqual(ex, {"request_id": "gen-abc", "success": True, "prompt_tokens": 1400,
                              "completion_tokens": 420, "cached_tokens": 0, "provider_name": "DeepInfra",
                              "model": "openai/gpt-oss-120b"})

    def test_unreported_cache_is_left_out(self):
        resp = {**RESP, "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        self.assertNotIn("cached_tokens", router.execution_from_openrouter(resp))

    def test_error_response_is_a_failure(self):
        self.assertFalse(router.execution_from_openrouter({"id": "x", "error": {"code": 502}})["success"])


class AttachExecution(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.jsonl"
        self.s = _score()
        self.first = router.log_decision(self.path, self.s, task_id="t1", arm="carbon")
        self.second = router.log_decision(self.path, self.s, task_id="t2", arm="carbon")

    def tearDown(self):
        self.tmp.cleanup()

    def _recs(self):
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def test_defaults_to_last_and_selects_by_id(self):
        router.attach_execution(self.path, {"request_id": "r2", "success": True})
        router.attach_execution(self.path, {"request_id": "r1", "success": False},
                                decision_id=self.first["decision_id"])
        recs = self._recs()
        self.assertEqual([r["execution"]["request_id"] for r in recs], ["r1", "r2"])

    def test_second_attempt_is_appended_not_overwritten(self):
        router.attach_execution(self.path, {"request_id": "a1", "success": False}, decision_id=self.first["decision_id"])
        rec = router.attach_execution(self.path, {"request_id": "a2", "success": True, "accepted": True},
                                      decision_id=self.first["decision_id"])
        recs = self._recs()
        self.assertEqual(len(recs), 3)
        self.assertEqual(rec["attempt_of"], self.first["decision_id"])
        self.assertEqual(recs[0]["execution"]["request_id"], "a1")
        self.assertEqual((recs[2]["task_id"], recs[2]["execution"]["request_id"]), ("t1", "a2"))
        rep = router.settle_decisions(self.path, live_grid=False)
        t1 = next(t for t in rep["tasks"] if t["task_id"] == "t1")
        self.assertEqual(t1["attempts"], 2)

    def test_rejects_unknown_fields_and_missing_ids(self):
        with self.assertRaises(ValueError):
            router.attach_execution(self.path, {"request_id": "r", "success": True, "tokens": 3})
        with self.assertRaises(ValueError):
            router.attach_execution(self.path, {"success": True})
        with self.assertRaises(ValueError):
            router.attach_execution(self.path, {"request_id": "r", "success": True}, decision_id="nope")


class FakeClient:
    def __init__(self):
        self.calls = []

    def chat(self, model, messages, **kw):
        self.calls.append((model, messages, kw))
        return RESP, None


class Dispatch(unittest.TestCase):
    def test_dispatch_pins_the_chosen_endpoint_without_fallbacks(self):
        s = _score()
        client = FakeClient()
        resp, ex = router.dispatch_decision(s, "hello", max_tokens=50, client=client)
        model, messages, kw = client.calls[0]
        self.assertEqual(kw["provider"], {"only": ["deepinfra/fp4"], "allow_fallbacks": False})
        self.assertEqual(kw["max_tokens"], 50)
        self.assertEqual(messages, [{"role": "user", "content": "hello"}])
        self.assertEqual((ex["tag"], ex["prompt_tokens"], ex["cached_tokens"]), ("deepinfra/fp4", 1400, 0))


class CommandLine(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "router.py"), *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=120)

    def test_record_execution_then_settle(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Path(d) / "l.jsonl"
            resp = Path(d) / "resp.json"
            resp.write_text(json.dumps(RESP))
            rec = router.log_decision(ledger, _score(), task_id="t1", arm="carbon")
            out = self._run("record-execution", str(ledger), "--from-response", str(resp), "--accepted",
                            "--decision-id", rec["decision_id"])
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(rec["decision_id"], out.stdout)
            ex = json.loads(ledger.read_text())["execution"]
            self.assertEqual((ex["request_id"], ex["accepted"], ex["cached_tokens"]), ("gen-abc", True, 0))
            out = self._run("settle", str(ledger), "--offline", "--json")
            self.assertEqual(out.returncode, 0, out.stderr)
            rep = json.loads(out.stdout)
            self.assertEqual((rep["n_executed"], rep["outcomes"]["n_accepted"]), (1, 1))

    def test_record_execution_needs_ids(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Path(d) / "l.jsonl"
            router.log_decision(ledger, _score())
            out = self._run("record-execution", str(ledger), "--prompt-tokens", "10")
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("request_id and success", out.stderr)

    def test_dispatch_requires_a_ledger(self):
        out = self._run("openai/gpt-oss-120b", "--dispatch", "hi")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("needs --log-decision", out.stderr)


if __name__ == "__main__":
    unittest.main()
