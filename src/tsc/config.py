"""All constants of the study in one place.

Intersection, vehicles, demand, phases, action set and state follow Liang et al. (2019),
"Deep Reinforcement Learning for Traffic Light Control in Vehicular Networks", Sec. V and VII-A.
Only two things are added for the co-design study: the green increment Delta becomes the
design variable (Liang: fixed 5 s), and the cost is the time-average queue J_Q.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .demand import LANES, LIANG_NORMAL, LIANG_RUSH, DemandProfile

ROOT = Path(__file__).resolve().parents[2]          # the "Winter Work" folder
SUMO_DIR = ROOT / "sumo"
# TSC_RUNS lets the smoke test write to a separate folder instead of runs/.
RUNS = ROOT / os.environ.get("TSC_RUNS", "runs")
_SMOKE = "TSC_RUNS" in os.environ
FIG_DIR = RUNS / "figures" if _SMOKE else ROOT / "manuscript" / "figures"
TAB_DIR = RUNS / "tables" if _SMOKE else ROOT / "manuscript" / "tables"

# ---------------- Liang et al. (2019), Sec. V-B, VII-A ----------------
V_MAX = 13.9               # m/s (50 km/h)
ACCEL, DECEL = 1.0, 4.5    # m/s^2
VEH_LENGTH, MIN_GAP = 5.0, 2.0   # m
YELLOW = 4.0               # s
G_MIN, G_MAX = 0.0, 60.0   # s; a phase with 0 s green is skipped
G0 = (30.0,) * (4 if LANES > 1 else 2)   # initial greens (= Liang's 30 s fixed-time plan); 1 lane: 2 phases
FIXED_TIME_PLANS = (30.0, 40.0)  # Liang's fixed-time baselines
GRID_CELL = 5.0            # m; 300 m x 300 m area -> 60 x 60 grid
STEP_LENGTH = 0.1          # s, SUMO step (not given in the paper)
HORIZON = 3600.0           # s, one-hour episode
STARTUP_LOST = 2.0         # s, used only in Webster's formula

# ---------------- demand scenarios (Liang's two demand levels) ----------------
DEMAND_SCALE = float(os.environ.get("TSC_SCALE", "0.7"))   # 0.7 x Liang (P0: at 1.0 the rush period has Y = 1.03 > 1, unstable for any controller)
SCENARIOS = {
    "normal": ((HORIZON, LIANG_NORMAL),),
    "rush": ((HORIZON, LIANG_RUSH),),
    # time-varying: Liang's normal and rush demand in sequence (20 min each)
    "nrn": ((1200.0, LIANG_NORMAL), (1200.0, LIANG_RUSH), (1200.0, LIANG_NORMAL)),
}
MAIN_SCENARIO = "nrn"

# ---------------- design variable ----------------
DELTA_BOUNDS = (1.0, 15.0)  # s
DELTA0 = 5.0                # s, Liang's value
# Policy/critic input. "mlp": compact state only (greens, t/H, pending, queue per phase) with an MLP.
# "cnn": Liang et al.'s 60x60x2 grid encoder + the same vector. With Liang's encoder the policy
# could not even imitate the Webster tracker (57 % accuracy), so "mlp" is used for the Delta study.
NET = os.environ.get("TSC_NET", "mlp")
VAL_DELTAS = (2.0, 5.0, 8.0, 12.0)   # Stage-1 validation designs (policy is conditioned on Delta)
DELTA_STARTS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)    # six initial designs (EnvPG paper: P1..P6)
ORACLE_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)

# ---------------- seeds (disjoint) ----------------
TRAIN_SEED0 = 10_000
VAL_SEEDS = tuple(range(2001, 2021))
FD_SEEDS = tuple(range(4001, 4021))
TEST_SEEDS = tuple(range(3001, 3051))

# ---------------- saturation flows (measured by `python run.py p0`) ----------------
DEFAULT_SAT = {"lane0": 1500.0, "lane1": 1500.0, "lane2": 1500.0}   # placeholder until P0 has run


def saturation_flows() -> dict:
    for f in (RUNS / "P0" / "calibration.json", ROOT / "runs" / "P0" / "calibration.json"):   # lane study: main P0
        if f.exists():
            return json.loads(f.read_text())["sat_flow_vph"]
    return dict(DEFAULT_SAT)


def profile(scenario: str = MAIN_SCENARIO, scale: float = DEMAND_SCALE) -> DemandProfile:
    return DemandProfile(periods=SCENARIOS[scenario], scale=float(scale))
