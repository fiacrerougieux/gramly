"""Provenance for estimates: which code and which input bytes produced a number.

A hash detects drift only while the original bytes stay retrievable. Every input listed here is
tracked in git, so a recorded commit plus these hashes is enough to rebuild the inputs exactly
(`git checkout <commit>`), and a changed hash says which file to look at when today's estimate
differs from the recorded one.
"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

__all__ = [
    "ESTIMATOR_INPUTS",
    "file_sha256",
    "input_hashes",
    "code_revision",
    "record",
    "changed_inputs",
    "digest",
]

ROOT = Path(__file__).resolve().parent

# Files the estimator and router read at import, as repo-relative paths.
ESTIMATOR_INPUTS = (
    "data/server_profiles.json",
    "data/provider_catalogue.json",
    "data/provider_zones.json",
    "data/provider_hardware.json",
    "data/opt_in_hardware.json",
    "data/annual_intensity.json",
    "data/inferencex_power.json",
    "data/google_cfe.json",
    "data/training.json",
    "zone_codes.json",
)


@functools.lru_cache(maxsize=64)
def _sha256_cached(path: str, mtime_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: str | Path) -> str | None:
    """SHA-256 of a file's bytes, or None when it does not exist (cached per mtime and size)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        st = p.stat()
    except OSError:
        return None
    return _sha256_cached(str(p), st.st_mtime_ns, st.st_size)


def input_hashes(paths: Iterable[str | Path] = ESTIMATOR_INPUTS) -> dict[str, str | None]:
    return {str(rel): file_sha256(rel) for rel in paths}


@functools.lru_cache(maxsize=1)
def code_revision() -> dict:
    """The git commit of the working tree and whether tracked files differ from it."""
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def record(extra_inputs: dict[str, str | Path] | None = None) -> dict:
    """Provenance block for one estimate: estimator version, code revision and input hashes."""
    if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
        from . import token_carbon as tc  # late import: token_carbon may import this module
    else:  # run from a checkout
        import token_carbon as tc  # late import: token_carbon may import this module

    inputs = input_hashes()
    for name, path in (extra_inputs or {}).items():
        inputs[name] = file_sha256(path)
    return {"estimator_version": tc.__version__, "code": code_revision(), "inputs": inputs}


def changed_inputs(recorded: dict | None, current: dict | None = None) -> list[str]:
    """Inputs whose hash differs between a recorded provenance block and now (or another block)."""
    if not recorded or not recorded.get("inputs"):
        return []
    now = (current or record())["inputs"]
    return sorted(k for k, v in recorded["inputs"].items() if now.get(k) != v)


def _canonical(obj: Any) -> Any:
    """Round floats to 9 significant digits so platform libm differences do not change a digest."""
    if isinstance(obj, float):
        return float(f"{obj:.9g}")
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    return obj


def digest(obj: Any) -> str:
    """SHA-256 of a result's canonical JSON (sorted keys, compact, floats to 9 significant digits)."""
    s = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"), allow_nan=True)
    return hashlib.sha256(s.encode()).hexdigest()
