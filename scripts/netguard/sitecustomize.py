"""Network guard loaded by scripts/no_network.py through PYTHONPATH, in every Python process it starts.

Any connection to a host other than loopback fails with OSError, the way a dropped network fails, and
is appended to the JSON-lines file named by NETGUARD_LOG with the test file and function that made it.
Code that catches the error and falls back still passes, so the log, not a test failure, is what shows
an unexpected network access.
"""
import importlib.machinery
import importlib.util
import json
import os
import socket
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG = os.environ.get("NETGUARD_LOG")
_LOOPBACK = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


def _where() -> str:
    for fr in reversed(traceback.extract_stack()[:-3]):
        name = os.path.basename(fr.filename)
        if name.startswith("test_") and name.endswith(".py"):
            return f"{name}:{fr.name}"
    for fr in reversed(traceback.extract_stack()[:-3]):
        if _HERE not in fr.filename and "/lib/python" not in fr.filename and "\\lib\\" not in fr.filename:
            return f"{os.path.basename(fr.filename)}:{fr.name}"
    return "?"


def _block(host, port):
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"host": str(host), "port": port, "where": _where(),
                                "argv": " ".join(sys.argv[:2])}) + "\n")
    raise OSError(f"network access blocked by scripts/no_network.py: {host}:{port}")


_getaddrinfo = socket.getaddrinfo
_connect = socket.socket.connect
_connect_ex = socket.socket.connect_ex


def _guarded_getaddrinfo(host, port, *a, **kw):
    h = host.decode() if isinstance(host, bytes) else host
    if h is not None and str(h).lower() not in _LOOPBACK:
        _block(h, port)
    return _getaddrinfo(host, port, *a, **kw)


def _target_ok(address) -> bool:
    if isinstance(address, tuple) and address:
        return str(address[0]).lower() in _LOOPBACK or str(address[0]).startswith("127.")
    return True  # AF_UNIX paths and the like


def _guarded_connect(self, address):
    if not _target_ok(address):
        _block(address[0], address[1] if len(address) > 1 else None)
    return _connect(self, address)


def _guarded_connect_ex(self, address):
    if not _target_ok(address):
        _block(address[0], address[1] if len(address) > 1 else None)
    return _connect_ex(self, address)


socket.getaddrinfo = _guarded_getaddrinfo
socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex

# Run the sitecustomize this one shadows (Homebrew and some distributions ship one).
_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _HERE])
if _spec and _spec.loader:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
