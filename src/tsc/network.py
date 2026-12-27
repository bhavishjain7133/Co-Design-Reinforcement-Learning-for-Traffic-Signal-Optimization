"""Builds the SUMO network (isolated 4-arm intersection, 3 lanes per approach, 50 km/h).

The XML inputs are written by this module and compiled with netconvert, so the network is
fully defined by the code below. The .net.xml is rebuilt only if it is missing.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import SUMO_DIR, V_MAX
from .demand import LANES

_SUF = "" if LANES == 3 else f"_L{LANES}"          # 3 lanes keeps the original file names

NODES = """<?xml version="1.0" encoding="UTF-8"?>
<nodes>
    <node id="C" x="0.0"    y="0.0"    type="traffic_light"/>
    <node id="N" x="0.0"    y="150.0"  type="priority"/>
    <node id="S" x="0.0"    y="-150.0" type="priority"/>
    <node id="E" x="150.0"  y="0.0"    type="priority"/>
    <node id="W" x="-150.0" y="0.0"    type="priority"/>
</nodes>
"""

EDGES = """<?xml version="1.0" encoding="UTF-8"?>
<edges>
""" + "".join(f'    <edge id="{a}2{b}" from="{a}" to="{b}" numLanes="{LANES}" speed="{V_MAX}"/>\n'
              for a, b in [("N", "C"), ("C", "N"), ("S", "C"), ("C", "S"),
                           ("E", "C"), ("C", "E"), ("W", "C"), ("C", "W")]) + "</edges>\n"

# lane 0: right + through, lane 1: through, lane 2: left  (Liang et al. 2019)
_TURNS = {"N": ("C2W", "C2S", "C2E"), "S": ("C2E", "C2N", "C2W"),
          "E": ("C2N", "C2W", "C2S"), "W": ("C2S", "C2E", "C2N")}   # (right, through, left)
_CONN = {3: ((0, "r", 0), (0, "t", 0), (1, "t", 1), (2, "l", 2)),     # (fromLane, movement, toLane)
         2: ((0, "r", 0), (0, "t", 0), (1, "l", 1)),
         1: ((0, "r", 0), (0, "t", 0), (0, "l", 0))}[LANES]
CONNECTIONS = '<?xml version="1.0" encoding="UTF-8"?>\n<connections>\n' + "".join(
    f'    <connection from="{a}2C" to="{dict(r=r, t=t, l=l)[m]}" fromLane="{fl}" toLane="{tl}"/>\n'
    for a, (r, t, l) in _TURNS.items() for fl, m, tl in _CONN) + "</connections>\n"


def sumo_binary(name: str) -> str:
    """Path to a SUMO tool (netconvert, sumo) from the eclipse-sumo pip package or PATH."""
    try:
        import sumo
        exe = Path(sumo.SUMO_HOME) / "bin" / (name + (".exe" if os.name == "nt" else ""))
        if exe.exists():
            return str(exe)
    except ImportError:
        pass
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found: pip install eclipse-sumo")
    return found


def ensure_network(setback: float = 0.0) -> Path:
    """setback d >= 0 (m): every incoming lane stops d m further upstream than the original network
    (SUMO lane stopOffset = 1 + d, since SUMO already stops vehicles 1 m before the line; probe-checked)."""
    if setback > 0:
        return _setback_network(float(setback))
    net = SUMO_DIR / f"intersection{_SUF}.net.xml"
    if net.exists():
        return net
    SUMO_DIR.mkdir(parents=True, exist_ok=True)
    (SUMO_DIR / f"intersection{_SUF}.nod.xml").write_text(NODES)
    (SUMO_DIR / f"intersection{_SUF}.edg.xml").write_text(EDGES)
    (SUMO_DIR / f"intersection{_SUF}.con.xml").write_text(CONNECTIONS)
    subprocess.run([sumo_binary("netconvert"),
                    "--node-files", str(SUMO_DIR / f"intersection{_SUF}.nod.xml"),
                    "--edge-files", str(SUMO_DIR / f"intersection{_SUF}.edg.xml"),
                    "--connection-files", str(SUMO_DIR / f"intersection{_SUF}.con.xml"),
                    "--no-turnarounds", "true", "--output-file", str(net)], check=True)
    return net


def _setback_network(d: float) -> Path:
    net = SUMO_DIR / f"intersection{_SUF}_sb{d:g}.net.xml"
    if net.exists():
        return net
    ensure_network()
    edges = EDGES
    for a in "NSEW":
        old = f'<edge id="{a}2C" from="{a}" to="C" numLanes="{LANES}" speed="{V_MAX}"/>'
        assert old in edges
        edges = edges.replace(old, old[:-2] + f'><stopOffset value="{1.0 + d:.3f}" vClasses="all"/></edge>')
    import tempfile
    tag = f"sb{d:g}_{os.getpid()}"
    edg = Path(tempfile.mkdtemp(prefix="tsc_net_")) / f"{tag}.edg.xml"   # scratch input outside the project
    edg.write_text(edges)
    tmp = SUMO_DIR / f"{tag}.net.xml"
    subprocess.run([sumo_binary("netconvert"),
                    "--node-files", str(SUMO_DIR / f"intersection{_SUF}.nod.xml"),
                    "--edge-files", str(edg),
                    "--connection-files", str(SUMO_DIR / f"intersection{_SUF}.con.xml"),
                    "--no-turnarounds", "true", "--output-file", str(tmp)], check=True)
    os.replace(tmp, net)                     # atomic: parallel workers never read a half-written file
    return net
