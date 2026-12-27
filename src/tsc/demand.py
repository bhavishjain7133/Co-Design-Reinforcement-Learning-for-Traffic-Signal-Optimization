"""Traffic demand exactly as in Liang et al. (2019), Sec. VII-A.

Every incoming lane has its own Poisson arrival stream:
  lane 0 (right-most, right+through allowed) -> through traffic, 0.1 veh/s
  lane 1 (middle, through only)              -> through traffic, 0.1 veh/s
  lane 2 (left-most, left only)              -> left-turn traffic, 0.1 veh/s
so per approach: through 0.2 veh/s, left 0.1 veh/s (no right-turn demand is specified).
Rush hour: the west-to-east lanes (W2C lanes 0 and 1) carry 0.2 veh/s each.

The same (seed, profile) always gives the same vehicles (common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import os

import numpy as np

# lane count of every approach (lane-count study; 3 = Liang) and the lane each stream uses
LANES = int(os.environ.get("TSC_LANES", "3"))
assert LANES in (1, 2, 3), LANES
STREAM_LANE = {3: (0, 1, 2), 2: (0, 0, 1), 1: (0, 0, 0)}[LANES]   # streams a0, a1 (through), a2 (left)

# stream id -> (incoming edge, outgoing edge, depart lane)
STREAMS = {}
_THROUGH = {"N": "C2S", "S": "C2N", "E": "C2W", "W": "C2E"}
_LEFT = {"N": "C2E", "S": "C2W", "E": "C2S", "W": "C2N"}
for _a in "NESW":
    STREAMS[f"{_a}0"] = (f"{_a}2C", _THROUGH[_a], STREAM_LANE[0])
    STREAMS[f"{_a}1"] = (f"{_a}2C", _THROUGH[_a], STREAM_LANE[1])
    STREAMS[f"{_a}2"] = (f"{_a}2C", _LEFT[_a], STREAM_LANE[2])

LIANG_NORMAL = {s: 0.1 for s in STREAMS}                        # veh/s per lane
LIANG_RUSH = dict(LIANG_NORMAL, W0=0.2, W1=0.2)                 # west-to-east lanes doubled


@dataclass(frozen=True)
class DemandProfile:
    """periods = ((duration_s, {stream: rate_veh_per_s}), ...); scale multiplies every rate."""
    periods: tuple
    scale: float = 1.0

    @property
    def horizon_s(self) -> float:
        return float(sum(p[0] for p in self.periods))

    def rate(self, stream: str, t: float) -> float:
        start = 0.0
        for duration, rates in self.periods:
            if start <= t < start + duration:
                return self.scale * rates[stream]
            start += duration
        return 0.0


def sample_arrivals(profile: DemandProfile, seed: int) -> list[tuple[float, str]]:
    """Time-sorted (release_time_s, stream). Each stream has its own random generator
    seeded by (seed, stream index); within a period arrivals are Poisson with that rate."""
    vehicles = []
    for idx, stream in enumerate(sorted(STREAMS)):
        rng = np.random.default_rng([int(seed), idx])
        start = 0.0
        for duration, _ in profile.periods:
            lam = profile.rate(stream, start)
            t = start
            while lam > 0:
                t += rng.exponential(1.0 / lam)
                if t >= start + duration:
                    break
                vehicles.append((round(t, 1), stream))
            start += duration
    vehicles.sort()
    return vehicles


def write_route_file(vehicles, path: Path, v_max: float, accel: float, decel: float,
                     length: float, min_gap: float) -> Path:
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>",
             f'  <vType id="car" carFollowModel="Krauss" length="{length}" minGap="{min_gap}" '
             f'accel="{accel}" decel="{decel}" maxSpeed="{v_max}"/>']
    for stream in sorted(STREAMS):
        src, dst, _ = STREAMS[stream]
        lines.append(f'  <route id="r_{stream}" edges="{src} {dst}"/>')
    for i, (t, stream) in enumerate(vehicles):
        lines.append(f'  <vehicle id="v{i}" type="car" route="r_{stream}" depart="{t:.1f}" '
                     f'departLane="{STREAMS[stream][2]}" departSpeed="max" departPos="base"/>')
    lines.append("</routes>")
    path.write_text("\n".join(lines))
    return path
