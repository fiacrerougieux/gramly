#!/usr/bin/env python3
"""Block non-loopback Python connections and fail if any were attempted.

    python3 scripts/no_network.py                       # the default test suite
    python3 scripts/no_network.py -- python3 scripts/audit_router_baselines.py --verify

An explicit command runs in the caller's directory, so running Bun tests from app/
does not discover other worktrees. The default suite runs at the repository root.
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


def run(cmd: list[str], *, keep_cache: bool = False, cwd: Path = ROOT) -> tuple[int, list[dict]]:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "attempts.jsonl"
        env = dict(os.environ, NETGUARD_LOG=str(log),
                   PYTHONPATH=os.pathsep.join(p for p in (str(GUARD), os.environ.get("PYTHONPATH")) if p))
        if not keep_cache:
            env["GRAMS_PER_TOKEN_CACHE"] = str(Path(d) / "cache")
        rc = subprocess.run(cmd, cwd=cwd, env=env).returncode
        attempts = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return rc, attempts


def main(argv: list[str]) -> int:
    if "--" in argv:
        split = argv.index("--")
        flags, cmd, cwd = argv[:split], argv[split + 1:], Path.cwd()
        if not cmd:
            print("no_network: expected a command after --", file=sys.stderr)
            return 2
    else:
        flags, cmd, cwd = argv, DEFAULT, ROOT
    rc, attempts = run(cmd, keep_cache="--keep-cache" in flags, cwd=cwd)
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
