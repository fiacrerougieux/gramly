#!/usr/bin/env python3
"""Release check: run the three published entry points on a fresh checkout, with the network blocked.

    python3 scripts/release_check.py            # check the current commit (HEAD)
    python3 scripts/release_check.py --rev v0.4.0

The commit is cloned from this repository into a temporary folder, so uncommitted changes, caches
and ignored files play no part. In the clone, under scripts/no_network.py:

  1. calculator: the web estimator's parity test runs docs/estimator.js in Node against Python,
     and the page must state its grid factors' sources and years and its price date;
  2. usage report: report.py runs offline on fixtures/usage, and report.json must give the
     estimator version, the dates of its grid, size and price data, and its accounting basis;
  3. published audit: scripts/audit_router_baselines.py --verify must rebuild the router audit's
     digest, and the audit must state its snapshot date and grid basis.

Exits 0 when all three pass. Standard library only (Node is needed for the calculator).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = Path("reports") / "Router baseline audit.md"


def calculator_disclosure(page: str, estimator_js: str) -> list[str]:
    """What the web page fails to say about its data vintage and evidence basis (empty when it says it all)."""
    missing = []
    if not re.search(r"Grid factors are location-based annual averages on a lifecycle basis", page):
        missing.append("grid basis sentence")
    if not re.search(r"Ember 20\d\d", page):
        missing.append("grid data years")
    if "PRICES_AS_OF" not in page or not re.search(r'const PRICES_AS_OF="\d{4}-\d{2}-\d{2}"', estimator_js):
        missing.append("price date")
    if not re.search(r"<th>Energy basis</th>", page):
        missing.append("energy evidence tiers")
    return missing


def report_disclosure(rep: dict) -> list[str]:
    """What an offline report.json fails to say about its data vintage and evidence basis."""
    missing = []
    v = rep.get("version") or {}
    for key in ("estimator", "method_key", "sizes", "prices_as_of", "annual_grid_fetched"):
        if not v.get(key):
            missing.append(f"version.{key}")
    basis = " ".join(rep.get("basis") or [])
    if "Location-based" not in basis:
        missing.append("location-based basis")
    if "for the year" not in basis or "annual_intensity.json, fetched" not in basis:
        missing.append("offline grid vintage in basis")
    if "Attributional" not in basis:
        missing.append("attributional basis")
    return missing


def audit_disclosure(text: str, verify: dict) -> list[str]:
    """What the published audit fails to say, or fails to reproduce."""
    missing = []
    if not re.search(r"fetched \d{4}-\d{2}-\d{2}", text):
        missing.append("snapshot date")
    if "annual grid averages" not in text:
        missing.append("grid basis")
    if verify.get("status") != "reproduced" or not verify.get("output_matches"):
        missing.append(f"replay ({verify.get('status')})")
    return missing


def citation_disclosure(cff_text: str, version: str | None) -> list[str]:
    """What CITATION.cff fails to declare or keep in sync with the estimator version."""
    missing = []
    if "cff-version: 1.2.0" not in cff_text:
        missing.append("cff-version 1.2.0")
    if version and f'version: "{version}"' not in cff_text:
        missing.append(f'version "{version}"')
    if not re.search(r'^date-released:\s*"\d{4}-\d{2}-\d{2}"$', cff_text, re.M):
        missing.append("date-released YYYY-MM-DD")
    if not re.search(r"^authors:\s*$", cff_text, re.M):
        missing.append("authors")
    return missing


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=900)


def _guarded(cwd: Path, *cmd: str) -> subprocess.CompletedProcess:
    return _run([sys.executable, "scripts/no_network.py", "--", *cmd], cwd)


def check(rev: str) -> list[tuple[str, list[str], str]]:
    """Clone rev and run the three checks; returns (name, problems, detail) per check."""
    results = []
    with tempfile.TemporaryDirectory(prefix="gpt-release-") as tmp:
        co = Path(tmp) / "checkout"
        r = _run(["git", "clone", "--quiet", "--no-checkout", str(ROOT), str(co)], ROOT)
        if r.returncode:
            sys.exit(f"git clone failed: {r.stderr.strip()}")
        r = _run(["git", "checkout", "--quiet", rev], co)
        if r.returncode:
            sys.exit(f"git checkout {rev} failed: {r.stderr.strip()}")
        sha = _run(["git", "rev-parse", "--short", "HEAD"], co).stdout.strip()

        # 1. calculator
        problems = []
        if not shutil.which("node"):
            problems.append("node not installed")
        else:
            r = _guarded(co, sys.executable, "-m", "unittest", "tests.test_calculator_parity")
            if r.returncode or "skipped" in r.stderr.splitlines()[-1]:
                problems.append("parity test failed or skipped: " + r.stderr.strip().splitlines()[-1])
        page = (co / "docs" / "calculator.html").read_text(encoding="utf-8")
        js = (co / "docs" / "estimator.js").read_text(encoding="utf-8")
        problems += calculator_disclosure(page, js)
        price = re.search(r'const PRICES_AS_OF="([^"]+)"', js)
        results.append(("calculator", problems, f"prices as of {price.group(1) if price else '?'}"))

        # 2. offline usage report on the fixtures
        out = Path(tmp) / "report"
        fx = co / "fixtures" / "usage"
        r = _guarded(co, sys.executable, "report.py", "--yes",
                     "--claude-dir", str(fx / "claude"), "--codex-dir", str(fx / "codex"),
                     "--gemini-dir", str(fx / "gemini"), "--antigravity-dir", str(fx / "antigravity"),
                     "--no-pi", "--no-opencode",
                     "--openrouter-csv", str(fx / "openrouter" / "activity.csv"), "--out", str(out))
        if r.returncode or not (out / "report.json").exists():
            results.append(("usage report", ["report.py failed: " + (r.stderr.strip().splitlines() or ["?"])[-1]], ""))
        else:
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            v = rep.get("version", {})
            results.append(("usage report", report_disclosure(rep),
                             f"estimator {v.get('estimator')}, grid fetched {v.get('annual_grid_fetched')}, "
                             f"sizes {v.get('sizes')}, prices {v.get('prices_as_of')}"))

        # 3. published audit replay
        r = _guarded(co, sys.executable, "scripts/audit_router_baselines.py", "--verify")
        try:
            verify = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
        except ValueError:
            verify = {"status": "no JSON from --verify: " + (r.stderr.strip().splitlines() or ["?"])[-1]}
        text = (co / AUDIT).read_text(encoding="utf-8")
        snap = re.search(r"fetched (\d{4}-\d{2}-\d{2})", text)
        results.append(("published audit", audit_disclosure(text, verify),
                        f"snapshot fetched {snap.group(1) if snap else '?'}, status {verify.get('status')}"))

        # 4. citation metadata
        cff_path = co / "CITATION.cff"
        ver_m = re.search(r'^__version__ = "([^"]+)"$', (co / "token_carbon.py").read_text(encoding="utf-8"), re.M)
        ver = ver_m.group(1) if ver_m else None
        if not cff_path.exists():
            results.append(("citation", ["CITATION.cff missing"], f"expected version {ver or '?'}"))
        else:
            cff_text = cff_path.read_text(encoding="utf-8")
            rel_m = re.search(r'^date-released:\s*"([^"]+)"$', cff_text, re.M)
            results.append(("citation", citation_disclosure(cff_text, ver),
                            f"version {ver or '?'}, date-released {rel_m.group(1) if rel_m else '?'}"))
    print(f"Release check of {rev} ({sha}) on a fresh checkout, network blocked:")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="HEAD", help="Commit, tag or branch to check (default: HEAD)")
    a = ap.parse_args(argv)
    results = check(a.rev)
    for name, problems, detail in results:
        print(f"  {'ok  ' if not problems else 'FAIL'} {name}: {detail}")
        for p in problems:
            print(f"       missing or failed: {p}")
    return 0 if all(not p for _, p, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
