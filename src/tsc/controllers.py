"""Reference controllers and Webster's formula.   [Manuscript Sec. V-C]

Liang et al. (2019) compare with fixed-time plans of 30 s and 40 s per phase; Webster's
plan (optimal cycle and split for the known demand) is added as a stronger reference.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .demand import STREAMS
from .env import N_PHASES, PHASE_GROUPS


def flow_ratios(profile, t: float, sat: dict | None = None) -> np.ndarray:
    """Critical flow ratio y_i of each phase at time t: max over the lanes served of
    (lane arrival rate / lane saturation flow)."""
    sat = sat or C.saturation_flows()
    r = lambda s: 3600.0 * profile.rate(s, t)
    lane_flow = lambda a, l: sum(r(s) for s, v in STREAMS.items() if s[0] == a and v[2] == l)   # veh/h on lane
    return np.array([max(lane_flow(a, l) / sat[f"lane{l}"] for a in ap for l in ln) for ap, ln in PHASE_GROUPS])


def webster_greens(y, yellow=C.YELLOW, startup=C.STARTUP_LOST, g_min=C.G_MIN, g_max=C.G_MAX):
    """Webster (1958): C0 = (1.5 L + 5) / (1 - Y), greens split in proportion to y_i,
    L = N_PHASES * (startup lost time + yellow).  Returns (C0, greens, X = Y C0 / (C0 - L))."""
    y = np.asarray(y, float)
    Y, L = y.sum(), N_PHASES * (startup + yellow)
    if Y >= 1:
        return np.inf, np.full(N_PHASES, g_max), np.inf
    cyc = (1.5 * L + 5.0) / (1.0 - Y)
    g = np.clip((cyc - L) * y / Y + startup, g_min, g_max)
    return cyc, g, Y * cyc / (cyc - L)


def webster_tod(profile):
    """Webster plan recomputed for the demand period that contains t (knows the demand)."""
    return lambda t: webster_greens(flow_ratios(profile, t))[1]


def webster_flat(profile):
    """One Webster plan for the whole hour, from the time-averaged demand."""
    H = profile.horizon_s
    starts = np.cumsum([0.0] + [p[0] for p in profile.periods[:-1]])
    y = sum(p[0] / H * flow_ratios(profile, s) for p, s in zip(profile.periods, starts))
    g = webster_greens(y)[1]
    return lambda t: g


def fixed(seconds: float):
    g = np.full(N_PHASES, float(seconds))
    return lambda t: g


class TargetTracker:
    """Uses the RL action set: each cycle the phase furthest from its target green moves by one
    step of +-Delta (clipped); nothing changes if every phase is within Delta/2 of its target.
    With target = Webster time-of-day plan it isolates the effect of Delta (pilot P1)."""
    def __init__(self, target_fn):
        self.target_fn = target_fn

    def act(self, g, delta: float, t: float) -> int:
        diff = self.target_fn(t) - g
        i = int(np.argmax(np.abs(diff)))
        if abs(diff[i]) < delta / 2:
            return 0
        return 1 + 2 * i if diff[i] > 0 else 2 + 2 * i
