"""Optional offline browser check. Requires Playwright, Chrome and app dependencies."""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check():
    from playwright.sync_api import sync_playwright

    fixtures = json.loads((ROOT / "fixtures/usage/sources.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        target = home / ".openclaw/agents/main/sessions/example.jsonl"
        target.parent.mkdir(parents=True)
        record = next(f["records"][1] for f in fixtures if f["agent"] == "openclaw")
        record["message"]["model"] = "gpt-5"
        target.write_text(
            "\n".join(
                json.dumps(dict(record, id=str(i), timestamp=f"2026-01-0{i}T12:00:00Z"))
                for i in (1, 2)
            )
        )
        csv = home / "export.csv"
        csv.write_text(next(f["text"] for f in fixtures if f["agent"] == "cursor"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        env = dict(
            HOME=tmp,
            PATH=os.environ["PATH"],
            PORT=port,
            TOKEN_TRACE_DB=str(home / "db.sqlite"),
            GRAMLY_ESTIMATOR="js",
            OPENCLAW_STATE_DIR=str(home / ".openclaw"),
        )
        server = subprocess.Popen(
            [shutil.which("bun") or "bun", "src/server.ts"],
            cwd=ROOT / "app",
            stdout=subprocess.PIPE,
            env=env,
            text=True,
        )
        try:
            assert server.stdout
            url = next(
                line.split("link: ")[1].strip()
                for line in server.stdout
                if "private link: " in line
            )
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page()
                page.set_default_timeout(8000)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route(
                    "**/*",
                    lambda r: (
                        r.continue_()
                        if r.request.url.startswith("http://127.0.0.1:" + port + "/")
                        else r.abort()
                    ),
                )
                page.goto(url)
                page.click("#btn-scan")
                page.wait_for_selector('#scan-results input[value="openclaw"]:enabled')
                page.select_option("#import-period", "0")
                page.click("#btn-import")
                page.wait_for_selector('#dashboard h3:text("Usage coverage")')
                assert (
                    "240"
                    in page.locator('#dashboard [data-metric="tokens"]').inner_text()
                )
                page.select_option("#period", "custom")
                for field in ("from", "through"):
                    page.fill("#period-" + field, "2026-01-02")
                    page.locator("#period-" + field).dispatch_event("change")
                assert (
                    "120"
                    in page.locator('#dashboard [data-metric="tokens"]').inner_text()
                )
                page.click('[data-tab="import"]')
                page.click("#tab-import summary")
                page.set_input_files("#usage-file", csv)
                page.click("#load-export")
                page.wait_for_selector('#dashboard td:text("Cursor")')
                assert (
                    "360"
                    in page.locator('#dashboard [data-metric="tokens"]').inner_text()
                )
                # Verify CSP, embedded JSON and rendering in the self-contained report.
                subprocess.run(
                    [
                        sys.executable,
                        "report.py",
                        "--no-cache",
                        "--no-discovery",
                        "--yes",
                        "--quiet",
                        "--cursor-csv",
                        str(csv),
                        "--out",
                        tmp,
                    ],
                    cwd=ROOT,
                    check=True,
                )
                page.unroute("**/*")
                page.goto((home / "report.html").as_uri())
                page.wait_for_selector("#usage-coverage")
                assert "Cursor" in page.locator("#usage-coverage").inner_text()
                assert not errors, errors
                browser.close()
                print(
                    "Local scan, cross-day selection, export upload and coverage passed"
                )
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    check()
