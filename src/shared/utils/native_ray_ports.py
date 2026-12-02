"""Native-only Ray port selection below the macOS ephemeral range.

Ray 2.51 releases reserved agent ports before spawning the agents. macOS can
assign those ports to Ray's port-0 object manager in the meantime. Keep cached
service ports outside the OS auto-allocation range to avoid that collision.
"""
import os
import random
import socket
import subprocess
import sys


def port_ceiling():
    values = [int(subprocess.check_output(["sysctl", "-n", key], text=True).strip())
              for key in ("net.inet.ip.portrange.first", "net.inet.ip.portrange.hifirst")]
    upper = min(values) - 1
    if upper < 10000:
        raise RuntimeError("No safe native Ray service port range below OS ephemeral ports")
    return upper


def pick_port(allocated_ports=None):
    allocated = set(allocated_ports or ())
    upper = int(os.environ["ZTA_RAY_PORT_CEILING"])
    if not 10000 <= upper < 65535:
        raise ValueError("Invalid native Ray port ceiling")
    ports = list(range(10000, upper + 1))
    random.SystemRandom().shuffle(ports)
    for port in ports:
        if port in allocated:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No available native Ray service port below ephemeral range")


def install():
    if sys.platform != "darwin" or os.environ.get("ZTA_NATIVE_MPS") != "1":
        return
    from ray._private.node import Node
    if getattr(Node, "_zta_ports_installed", False):
        return
    original_cached = Node._get_cached_port
    def cached(self, port_name, default_port=None):
        # Includes the dashboard's fixed default, which is also ephemeral on macOS.
        if default_port and default_port > int(os.environ["ZTA_RAY_PORT_CEILING"]):
            default_port = None
        return original_cached(self, port_name, default_port)
    Node._get_unused_port = lambda self, allocated_ports=None: pick_port(allocated_ports)
    Node._get_cached_port = cached
    Node._zta_ports_installed = True


def bootstrap(run_dir):
    """Return a native-only Python startup directory and checked port ceiling."""
    upper = port_ceiling()
    directory = run_dir / "native_bootstrap"
    directory.mkdir()
    (directory / "sitecustomize.py").write_text(
        "from src.shared.utils.native_ray_ports import install\ninstall()\n")
    return directory, upper
