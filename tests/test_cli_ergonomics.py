"""Tests for CLI ergonomics (clig.dev conventions) across all Python and npm entry points."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import advisor
import mcp_server
import report
import router
import statusline
import token_carbon as tc

ROOT = Path(__file__).resolve().parents[1]
FIX_CLAUDE = ROOT / "fixtures" / "usage" / "claude" / "projects"


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


class VersionAndHelpParity(unittest.TestCase):
    def test_all_python_clis_support_version_flag(self):
        clis = [
            ("token_carbon", tc.main),
            ("report", report.main),
            ("statusline", statusline.main),
            ("advisor", advisor.main),
            ("router", router.main),
            ("mcp_server", mcp_server.main),
        ]
        for name, fn in clis:
            with self.subTest(cli=name):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                    fn(["--version"])
                self.assertEqual(cm.exception.code, 0)
                self.assertIn(tc.__version__, out.getvalue())
                self.assertNotIn("\x1b[", out.getvalue())

    def test_router_subcommands_support_version_and_argv(self):
        for sub in ("settle", "record-execution"):
            with self.subTest(sub=sub):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                    router.main([sub, "--version"])
                self.assertEqual(cm.exception.code, 0)
                self.assertIn(tc.__version__, out.getvalue())

    def test_token_carbon_stdin_quiet_and_error_exit(self):
        gen = {
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider_name": "DeepInfra",
            "native_tokens_prompt": 100,
            "native_tokens_completion": 50,
        }
        fp = tc.footprint(gen, offline=True)
        resp = {"choices": [{"message": {"content": "hello world"}}]}
        fake = mock.Mock()
        fake.return_value.chat.return_value = (resp, fp)

        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(tc, "CarbonOpenRouter", fake),
            mock.patch("sys.stdin", io.StringIO("Explain PUE\n")),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = tc.main(["--quiet"])
        self.assertEqual(rc, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn("usage, location-based", out.getvalue())
        self.assertEqual(fake.return_value.chat.call_args.args[1][0]["content"], "Explain PUE")

        # Missing prompt on a TTY exits with usage error code 2.
        err2 = io.StringIO()
        with mock.patch("sys.stdin", _FakeTty()), contextlib.redirect_stderr(err2), self.assertRaises(SystemExit) as cm:
            tc.main([])
        self.assertEqual(cm.exception.code, 2)

        # Runtime error prints clean error message and exits 1 (not raw traceback).
        boom = mock.Mock()
        boom.return_value.chat.side_effect = RuntimeError("missing OPENROUTER_API_KEY")
        err3 = io.StringIO()
        with mock.patch.object(tc, "CarbonOpenRouter", boom), contextlib.redirect_stderr(err3):
            rc = tc.main(["hi"])
        self.assertEqual(rc, 1)
        self.assertIn("missing OPENROUTER_API_KEY", err3.getvalue())

    def test_advisor_quiet_stdin_and_missing_file_exit_code(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = advisor.main(["--demo", "--quiet"])
        self.assertEqual(rc, 0)
        line = out.getvalue().strip()
        self.assertEqual(len(line.splitlines()), 1)
        self.assertIn("calls", line)
        self.assertIn("CO2e", line)

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = advisor.main(["/nonexistent/openrouter.jsonl"])
        self.assertEqual(rc, 1)
        self.assertIn("error:", err.getvalue())

    def test_statusline_nonblocking_on_tty_and_quiet_zero(self):
        out = io.StringIO()
        with mock.patch("sys.stdin", _FakeTty()), contextlib.redirect_stdout(out):
            rc = statusline.main(["--no-cache", "--quiet"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(), "")

    def test_report_json_and_quiet_and_bad_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rep"
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = report.main([
                    "--claude-dir", str(FIX_CLAUDE),
                    "--no-codex", "--no-gemini", "--no-antigravity", "--no-pi", "--no-opencode",
                    "--no-cache", "--yes", "--json", "--out", str(out_dir),
                ])
            self.assertEqual(rc, 0, err_buf.getvalue())
            parsed = json.loads(out_buf.getvalue())
            self.assertIn("total", parsed)
            self.assertNotIn("\x1b[", out_buf.getvalue())
            self.assertNotIn("\r", err_buf.getvalue())

            # Invalid --since date exits 2 with a helpful argparse error.
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2), self.assertRaises(SystemExit) as cm:
                report.main(["--since", "not-a-date"])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("YYYY-MM-DD", err2.getvalue())

    def test_router_settle_quiet_and_error_exit(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = router.main(["settle", "/nonexistent/ledger.jsonl", "--offline"])
        self.assertEqual(rc, 1)
        self.assertIn("error:", err.getvalue())


class NodeCliLauncher(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_gramly_cli_help_version_unknown_arg_and_mcp(self):
        env = {**os.environ, "NO_COLOR": "1"}
        cli = str(ROOT / "app" / "cli.mjs")

        h = subprocess.run(["node", cli, "--help"], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("statusline", h.stdout)
        self.assertIn("mcp", h.stdout)
        self.assertNotIn("\u2014", h.stdout)
        self.assertNotIn("\x1b[", h.stdout)

        v = subprocess.run(["node", cli, "--version"], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(v.returncode, 0, v.stderr)
        self.assertIn(tc.__version__, v.stdout)

        self.assertIn("dashboard", h.stdout)
        bad = subprocess.run(["node", cli, "dashboard", "--not-a-real-flag"], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("unknown argument", bad.stderr)

        mcp_res = subprocess.run(["node", cli, "mcp", "--list-tools"], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(mcp_res.returncode, 0, mcp_res.stderr)
        tools = json.loads(mcp_res.stdout)
        self.assertTrue(any(t["name"] == "estimate_footprint" for t in tools))

    @unittest.skipUnless(shutil.which("node") and shutil.which("bun"), "node or bun is not installed")
    def test_default_command_summarises_logs_with_node_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The bundle reads data/ and docs/ two folders above itself.
            for name in ("data", "docs"):
                (Path(tmp) / name).symlink_to(ROOT / name)
            app = Path(tmp) / "app"
            app.mkdir()
            shutil.copy(ROOT / "app" / "cli.mjs", app)
            subprocess.run(["bun", "build", str(ROOT / "app/src/summary.ts"), "--target=node",
                            f"--outfile={app / 'dist' / 'summary.mjs'}"], check=True, capture_output=True, timeout=60)
            env = {"PATH": os.path.dirname(shutil.which("node")), "HOME": tmp, "NO_COLOR": "1",
                   "CLAUDE_CONFIG_DIR": str(ROOT / "fixtures/usage/claude")}

            def run(*args):
                return subprocess.run([shutil.which("node"), str(app / "cli.mjs"), *args], capture_output=True, text=True,
                                      env=env, timeout=60)
            text = run("--all")
            self.assertEqual(text.returncode, 0, text.stderr)
            self.assertRegex(text.stdout, r"[\d.,]+ k?g to [\d.,]+ k?g CO2e")
            self.assertIn("Quiet H100 server", text.stdout)
            self.assertNotIn("\x1b[", text.stdout)
            data = json.loads(run("--all", "--json").stdout)
            self.assertGreater(data["calls"], 0)
            self.assertLessEqual(data["span"][0], data["low"])
            self.assertGreaterEqual(data["span"][1], data["high"])
            self.assertEqual(run("--days", "0").returncode, 2)
            self.assertEqual(run("--not-a-real-flag").returncode, 2)
            empty = subprocess.run([shutil.which("node"), str(app / "cli.mjs")], capture_output=True, text=True, timeout=60,
                                   env={**env, "CLAUDE_CONFIG_DIR": tmp})
            self.assertIn("No model calls found", empty.stdout)


if __name__ == "__main__":
    unittest.main()
