#!/usr/bin/env python3
"""Check that the public site serves the same files as this checkout.

    python3 scripts/check_live_site.py

The daily live-site workflow runs this on main. It fails when a page is missing or differs, for example after
a failed Pages deploy. Pages takes a minute or two to update, so a difference is checked again before it counts.
"""
from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
SITE = "https://fiacrerougieux.github.io/gramly/"
FILES = ("index.html", "calculator.html", "disclosure-index.html", "research.html", "tools.html",
         "lab/label.html", "lab/calibration.html", "estimator.js", "theme.css")
WAITS = (120, 300)  # seconds before each new try


def fetch(name: str) -> bytes:
    # A new query string each time skips any cached copy.
    req = urllib.request.Request(f"{SITE}{name}?check={int(time.time())}", headers={"User-Agent": "site-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def problems() -> list[str]:
    out = []
    for name in FILES:
        try:
            if fetch(name) != (DOCS / name).read_bytes():
                out.append(f"{name}: differs from this checkout")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            out.append(f"{name}: {e}")
    return out


def main() -> int:
    bad = problems()
    for wait in WAITS:
        if not bad:
            break
        print(f"{len(bad)} problem(s), trying again in {wait} s", flush=True)
        time.sleep(wait)
        bad = problems()
    for line in bad:
        print(line, file=sys.stderr)
    if not bad:
        print(f"The site serves the same {len(FILES)} files as this checkout.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
