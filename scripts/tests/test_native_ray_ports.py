import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.shared.utils.native_ray_ports import pick_port, port_ceiling, bootstrap, install

class NativeRayPortsTests(unittest.TestCase):
    def test_ceiling_follows_both_os_ranges(self):
        with patch("subprocess.check_output", side_effect=["49152", "40000"]):
            self.assertEqual(port_ceiling(), 39999)
        with patch("subprocess.check_output", side_effect=["9000", "49152"]):
            with self.assertRaises(RuntimeError): port_ceiling()

    def test_skips_busy_and_allocated_ports(self):
        with socket.socket() as sock:
            sock.bind(("", 10000))
            with patch.dict(os.environ, ZTA_RAY_PORT_CEILING="10002"):
                self.assertEqual(pick_port({10001}), 10002)
                with self.assertRaises(RuntimeError): pick_port({10001, 10002})

    def test_native_bootstrap_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.shared.utils.native_ray_ports.port_ceiling", return_value=49151):
            directory, ceiling = bootstrap(Path(tmp))
            self.assertEqual(ceiling, 49151)
            self.assertIn("install()", (directory / "sitecustomize.py").read_text())

    def test_non_native_runtime_untouched(self):
        from ray._private.node import Node
        original = Node._get_unused_port
        with patch.dict(os.environ, ZTA_NATIVE_MPS="0"):
            install()
        self.assertIs(Node._get_unused_port, original)
