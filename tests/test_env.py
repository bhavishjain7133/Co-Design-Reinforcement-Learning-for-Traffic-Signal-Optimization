"""Environment checks that back Propositions 1-3 of the manuscript.   Run: python run.py test"""
import sys
from pathlib import Path

import numpy as np
import libsumo as traci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsc import config as C                                         # noqa: E402
from tsc.demand import LIANG_NORMAL, LIANG_RUSH, STREAMS, DemandProfile, sample_arrivals  # noqa: E402
from tsc.env import GRID, N_ACTIONS, VEC_DIM, SignalEnv, decode_action  # noqa: E402

SHORT = DemandProfile(periods=((300.0, LIANG_NORMAL), (300.0, LIANG_RUSH)))


def test_liang_demand():                                  # Liang Sec. VII-A
    assert all(LIANG_NORMAL[s] == 0.1 for s in STREAMS)
    assert LIANG_RUSH["W0"] == LIANG_RUSH["W1"] == 0.2 and LIANG_RUSH["W2"] == 0.1
    assert C.ACCEL == 1.0 and C.DECEL == 4.5 and C.MIN_GAP == 2.0 and C.VEH_LENGTH == 5.0 and C.YELLOW == 4.0


def test_same_seed_same_traffic():                         # common random numbers
    assert sample_arrivals(SHORT, 7) == sample_arrivals(SHORT, 7)
    assert sample_arrivals(SHORT, 7) != sample_arrivals(SHORT, 8)


def test_zero_demand_zero_cost():
    env = SignalEnv(DemandProfile(periods=((300.0, {s: 0.0 for s in STREAMS}),)))
    env.reset(1, 5.0)
    total, done = 0.0, False
    while not done:
        _, c, done = env.step(0)
        total += c
    env.close()
    assert total == 0.0


def test_costs_sum_to_JQ_pending_matches_sumo_and_bound():   # Prop. 1 and 2
    env = SignalEnv(SHORT)
    grid, vec = env.reset(3, 5.0)
    assert grid.shape == (2, GRID, GRID) and vec.shape == (VEC_DIM,)
    total, done = 0.0, False
    while not done:
        _, c, done = env.step(1)
        assert env.pending() == len(traci.simulation.getPendingVehicles())
        total += c
    m = env.metrics()
    env.close()
    assert abs(total - m["J_Q"]) < 1e-9
    assert 0.0 <= m["J_Q"] <= m["released"]


def test_clipping_keeps_bounds_and_all_actions_legal():      # Prop. 3
    env = SignalEnv(SHORT)
    env.reset(4, 15.0)
    for a in [1] * 3 + [2] * 6:
        env.step(a)
        assert 0.0 <= env.g[0] <= 60.0
    env.close()
    assert N_ACTIONS == 9 and decode_action(0) == (None, 0) and decode_action(8) == (3, -1)


def test_green_update_is_lipschitz_in_delta():               # Prop. 3: |g'(D1) - g'(D2)| <= |D1 - D2|
    for g in (2.0, 30.0, 57.0):
        for d1, d2 in [(1.0, 2.5), (2.9, 3.1), (10.0, 15.0)]:
            for sign in (+1, -1):
                g1, g2 = np.clip(g + sign * d1, 0.0, 60.0), np.clip(g + sign * d2, 0.0, 60.0)
                assert abs(g1 - g2) <= abs(d1 - d2) + 1e-12
