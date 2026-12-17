"""HTTP port of the guidance bridge, shared by bridge_node and its clients.

Resolution order (first match wins):
  1. an explicit value (e.g. the ROS parameter 'http_port' when it is > 0),
  2. the environment variable COMBINI_BRIDGE_PORT,
  3. DEFAULT_PORT (5000, the historical port).

Benchmark / scenario runs should export COMBINI_BRIDGE_PORT (e.g. 5100 +
ROS_DOMAIN_ID) so they never collide with an interactive bridge on 5000.
"""
import os

DEFAULT_PORT = 5000
PORT_ENV = "COMBINI_BRIDGE_PORT"


def bridge_port(explicit=None):
    """Port to serve on / connect to; raises ValueError for invalid values."""
    for value, source in ((explicit, "explicit value"), (os.environ.get(PORT_ENV), PORT_ENV)):
        if value is None or value == "" or value == 0:
            continue
        port = int(value)
        if not 0 < port < 65536:
            raise ValueError(f"{source}: invalid TCP port {value!r}")
        return port
    return DEFAULT_PORT


def bridge_url(path="/", explicit=None, host="127.0.0.1"):
    """Base URL of the bridge HTTP API, e.g. bridge_url('/command')."""
    return f"http://{host}:{bridge_port(explicit)}{path}"
