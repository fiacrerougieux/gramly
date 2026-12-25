"""The dashboard waits a few seconds for the estimator, so starting it must not depend on DNS."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

SIDECAR = Path(__file__).resolve().parents[1] / "app" / "sidecar" / "emissions_server.py"


class SidecarStartup(unittest.TestCase):
    def test_binding_does_not_look_up_the_host_name(self):
        spec = importlib.util.spec_from_file_location("gramly_sidecar", SIDECAR)
        assert spec and spec.loader
        sidecar = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sidecar)
        with mock.patch("socket.getfqdn", side_effect=AssertionError("looked up the host name")):
            server = sidecar.LocalServer(("127.0.0.1", 0), sidecar.EmissionsHandler)
        self.addCleanup(server.server_close)
        self.assertGreater(server.server_port, 0)


if __name__ == "__main__":
    unittest.main()
