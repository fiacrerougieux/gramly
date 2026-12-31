"""Offline tests for the read-only stdio MCP server (mcp_server.py)."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

import mcp_server as ms
import token_carbon as tc


def _rpc(method: str, params: dict | None = None, req_id: int | None = 1) -> dict:
    msg: dict = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    return msg


class McpProtocolAndToolsTests(unittest.TestCase):
    def test_stdio_session_lifecycle_and_all_tools(self):
        requests = [
            _rpc("initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test"}}, req_id=1),
            _rpc("notifications/initialized", {}, req_id=None),
            _rpc("ping", {}, req_id=2),
            _rpc("tools/list", {}, req_id=3),
            _rpc(
                "tools/call",
                {
                    "name": "estimate_footprint",
                    "arguments": {
                        "model": "meta-llama/llama-3.3-70b-instruct",
                        "prompt_tokens": 5000,
                        "output_tokens": 300,
                        "cached_tokens": 4000,
                        "provider": "DeepInfra",
                    },
                },
                req_id=4,
            ),
            _rpc(
                "tools/call",
                {
                    "name": "estimate_response",
                    "arguments": {
                        "response": {
                            "model": "deepseek/deepseek-r1",
                            "provider": "DeepInfra",
                            "usage": {"prompt_tokens": 2000, "completion_tokens": 400},
                        }
                    },
                },
                req_id=5,
            ),
            _rpc(
                "tools/call",
                {
                    "name": "compare_configurations",
                    "arguments": {
                        "a": {"model": "meta-llama/llama-3.3-70b-instruct", "prompt_tokens": 5000, "output_tokens": 300, "zones": ["FR"]},
                        "b": {"model": "meta-llama/llama-3.3-70b-instruct", "prompt_tokens": 5000, "output_tokens": 300, "zones": ["AU-NSW"]},
                    },
                },
                req_id=6,
            ),
            _rpc(
                "tools/call",
                {
                    "name": "lookup_model_and_provider",
                    "arguments": {"model": "claude-sonnet-4-6", "provider": "Anthropic"},
                },
                req_id=7,
            ),
            _rpc(
                "tools/call",
                {
                    "name": "analyze_usage_records",
                    "arguments": {
                        "records": [
                            {
                                "model": "meta-llama/llama-3.3-70b-instruct",
                                "provider_name": "DeepInfra",
                                "tokens_prompt": 12000,
                                "tokens_completion": 500,
                            }
                        ]
                    },
                },
                req_id=8,
            ),
            _rpc("resources/list", {}, req_id=9),
            _rpc("resources/read", {"uri": "gramly://methodology/limits"}, req_id=10),
            _rpc("resources/read", {"uri": "gramly://catalog/summary"}, req_id=11),
        ]

        stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout = io.StringIO()
        rc = ms.serve_stdio(stdin=stdin, stdout=stdout)
        self.assertEqual(rc, 0)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        # 12 messages minus 1 notification = 11 responses.
        self.assertEqual(len(responses), 11)
        by_id = {r["id"]: r["result"] for r in responses}

        self.assertEqual(by_id[1]["protocolVersion"], "2025-03-26")
        self.assertEqual(by_id[1]["serverInfo"]["version"], tc.__version__)
        self.assertEqual(by_id[2], {})

        tool_names = [t["name"] for t in by_id[3]["tools"]]
        self.assertEqual(
            tool_names,
            [
                "estimate_footprint",
                "estimate_response",
                "compare_configurations",
                "lookup_model_and_provider",
                "analyze_usage_records",
            ],
        )

        # estimate_footprint
        self.assertFalse(by_id[4]["isError"])
        fp_data = by_id[4]["structuredContent"]
        self.assertTrue(fp_data["is_modelled"])
        self.assertTrue(fp_data["energy_method"])
        self.assertLessEqual(fp_data["usage_g_low"], fp_data["usage_g_mid"])
        self.assertLessEqual(fp_data["usage_g_mid"], fp_data["usage_g_high"])

        # estimate_response
        self.assertFalse(by_id[5]["isError"])
        self.assertGreater(by_id[5]["structuredContent"]["usage_g_mid"], 0)

        # compare_configurations: France nuclear grid should be lower CO2e than AU-NSW coal grid.
        self.assertFalse(by_id[6]["isError"])
        cmp_data = by_id[6]["structuredContent"]
        self.assertLess(cmp_data["ratio_a_over_b_mid"], 1.0)
        self.assertGreater(cmp_data["p_a_less_than_b"], 0.8)
        self.assertGreater(cmp_data["load_check"]["flip_ratio"], 1.0)

        # lookup_model_and_provider
        self.assertFalse(by_id[7]["isError"])
        lk = by_id[7]["structuredContent"]
        self.assertFalse(lk["model"]["published_size"])
        self.assertEqual(lk["model"]["closed_size_tier"], "mid")
        self.assertTrue(lk["provider"]["known"])
        self.assertGreater(len(lk["provider"]["zones"]), 0)
        self.assertGreater(lk["provider"]["pue"], 1.0)

        # analyze_usage_records
        self.assertFalse(by_id[8]["isError"])
        adv = by_id[8]["structuredContent"]
        self.assertEqual(adv["n_records"], 1)
        self.assertTrue(adv["is_modelled"])

        # resources
        uris = [r["uri"] for r in by_id[9]["resources"]]
        self.assertEqual(uris, ["gramly://methodology/limits", "gramly://catalog/summary"])
        self.assertIn("1/21 in band", by_id[10]["contents"][0]["text"])
        cat = json.loads(by_id[11]["contents"][0]["text"])
        self.assertTrue(cat["offline_only"])
        self.assertGreater(cat["open_weight_models"], 10)

    def test_closed_model_refused_unless_opted_in(self):
        strict = ms.call_tool(
            "estimate_footprint",
            {"model": "claude-sonnet-4-6", "prompt_tokens": 1000, "output_tokens": 200, "provider": "Anthropic"},
        )
        self.assertTrue(strict["isError"])

        opt_in = ms.call_tool(
            "estimate_footprint",
            {
                "model": "claude-sonnet-4-6",
                "prompt_tokens": 1000,
                "output_tokens": 200,
                "provider": "Anthropic",
                "allow_closed_size_assumptions": True,
            },
        )
        self.assertFalse(opt_in["isError"])
        self.assertTrue(opt_in["structuredContent"]["size_assumed"])

    def test_error_handling_and_protocol_guards(self):
        stdin = io.StringIO(
            "not json\n"
            + json.dumps({"jsonrpc": "1.0"}) + "\n"
            + json.dumps(_rpc("no/such/method", {}, req_id=99)) + "\n"
            + json.dumps(_rpc("tools/call", {"name": "no_such_tool"}, req_id=100)) + "\n"
            + json.dumps(_rpc("resources/read", {"uri": "gramly://nope"}, req_id=101)) + "\n"
        )
        stdout = io.StringIO()
        ms.serve_stdio(stdin=stdin, stdout=stdout)
        resps = [json.loads(l) for l in stdout.getvalue().splitlines() if l.strip()]
        self.assertEqual(resps[0]["error"]["code"], -32700)
        self.assertEqual(resps[1]["error"]["code"], -32600)
        self.assertEqual(resps[2]["error"]["code"], -32601)
        self.assertTrue(resps[3]["result"]["isError"])
        self.assertEqual(resps[4]["error"]["code"], -32002)

    def test_cli_print_config_and_list_tools(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(ms.main(["--print-config"]), 0)
        cfg = json.loads(out.getvalue())
        self.assertEqual(cfg["mcpServers"]["gramly"]["command"], "grams-mcp")

        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            self.assertEqual(ms.main(["--print-config", "--npx"]), 0)
        cfg2 = json.loads(out2.getvalue())
        self.assertEqual(cfg2["mcpServers"]["gramly"], {"command": "npx", "args": ["-y", "@gramly/cli", "mcp"]})

        out3 = io.StringIO()
        with contextlib.redirect_stdout(out3):
            self.assertEqual(ms.main(["--list-tools"]), 0)
        self.assertEqual(len(json.loads(out3.getvalue())), 5)


if __name__ == "__main__":
    unittest.main()
