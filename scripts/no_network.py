#!/usr/bin/env python3
"""Run a command with every network connection blocked and fail if any was attempted.

    python3 scripts/no_network.py                       # the default test suite
    python3 scripts/no_network.py -- python3 scripts/audit_router_baselines.py --verify

Each Python process the command starts loads scripts/netguard/sitecustomize.py, which refuses
connections to anything but loopback and logs the attempt. The command also gets an empty
GRAMS_PER_TOKEN_CACHE, as on a fresh install, so nothing it reads comes from this machine's cache.
Exit status: the command's own if it failed, otherwise 1 when any connection was attempted.
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = Path(__file__).resolve().parent / "netguard"
DEFAULT = [sys.executable, "-m", "unittest", "discover", "-p", "test_*.py"]


def run(cmd: list[str], *, keep_cache: bool = False) -> tuple[int, list[dict]]:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "attempts.jsonl"
        env = dict(os.environ, NETGUARD_LOG=str(log),
                   PYTHONPATH=os.pathsep.join(p for p in (str(GUARD), os.environ.get("PYTHONPATH")) if p))
        if not keep_cache:
            env["GRAMS_PER_TOKEN_CACHE"] = str(Path(d) / "cache")
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        attempts = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return rc, attempts


def main(argv: list[str]) -> int:
    keep_cache = "--keep-cache" in argv
    argv = [a for a in argv if a != "--keep-cache"]
    cmd = argv[argv.index("--") + 1:] if "--" in argv else DEFAULT
    rc, attempts = run(cmd, keep_cache=keep_cache)
    if attempts:
        by_where = collections.Counter(f"{a['where']} -> {a['host']}" for a in attempts)
        print(f"\nno_network: {len(attempts)} blocked connection attempt(s):", file=sys.stderr)
        for k, n in by_where.most_common():
            print(f"  {n:4d}  {k}", file=sys.stderr)
    else:
        print("no_network: no connection attempted", file=sys.stderr)
    if rc:
        return rc
    return 1 if attempts else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
