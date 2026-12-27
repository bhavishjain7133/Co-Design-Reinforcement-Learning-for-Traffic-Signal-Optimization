"""Cycle-level signal-control environment on SUMO (libsumo), set up as Liang et al. (2019).
[Manuscript Sec. III-B]

Phases (fixed cyclic order): 0 NS through(+right), 1 NS left, 2 EW through(+right), 3 EW left.
Each green is followed by a 4 s yellow; a phase whose green is 0 s is skipped (Liang Sec. III).
Action (Liang Sec. V-B, Fig. 3): no change, or one phase's green +-Delta  ->  9 actions.
Liang uses Delta = 5 s and bounds [0, 60] s; here Delta is the design and the new green is
clipped to [0, 60] instead of masking the action (Prop. 3: action set independent of Delta).

State (Liang Sec. V-A): 60x60x2 grid (5 m cells over 300 m x 300 m) of vehicle presence and
speed (m/s), plus the current greens g (Liang's MDP node <t1..t4>, Fig. 3), elapsed time t/H
and the number of vehicles waiting to enter (queue beyond the simulated 150 m).

Cost of decision k: c_k = (1/H) * integral over cycle k of q(t) dt,
q(t) = halted vehicles on incoming lanes + vehicles released but not yet inserted.
Sum_k c_k = J_Q exactly (Prop. 2).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import libsumo as traci

from . import config as C
from .demand import _LEFT, LANES, DemandProfile, sample_arrivals, write_route_file
from .network import ensure_network

INCOMING = ("N2C", "E2C", "S2C", "W2C")
# phase i serves the lanes PHASE_GROUPS[i] = (approaches, lane indices)
PHASE_GROUPS = {3: ((("N", "S"), (0, 1)), (("N", "S"), (2,)), (("E", "W"), (0, 1)), (("E", "W"), (2,))),
                2: ((("N", "S"), (0,)), (("N", "S"), (1,)), (("E", "W"), (0,)), (("E", "W"), (1,))),
                1: ((("N", "S"), (0,)), (("E", "W"), (0,)))}[LANES]
PHASE_LANES = tuple(tuple(f"{a}2C_{l}" for a in ap for l in ln) for ap, ln in PHASE_GROUPS)
PERMISSIVE_LEFT = LANES == 1        # one lane: left turns share the green and yield ('g')
N_PHASES = len(PHASE_GROUPS)
N_ACTIONS = 1 + 2 * N_PHASES     # 0 = no change; 2i+1 = phase i +Delta; 2i+2 = phase i -Delta
GRID = int(300 / C.GRID_CELL)    # 60
VEC_DIM = 2 * N_PHASES + 2       # g/60, t/H, pending/50, halted vehicles per phase / 20


def decode_action(a: int):
    if a == 0:
        return None, 0
    return (a - 1) // 2, (+1 if (a - 1) % 2 == 0 else -1)


class SignalEnv:
    def __init__(self, profile: DemandProfile, step_length: float = C.STEP_LENGTH, g0=C.G0,
                 g_min: float = C.G_MIN, g_max: float = C.G_MAX, yellow: float = C.YELLOW):
        self.profile, self.dt = profile, step_length
        self.g0, self.g_min, self.g_max, self.yellow = np.array(g0, float), g_min, g_max, yellow
        self.H = profile.horizon_s
        self.net = ensure_network()
        self._tmp = Path(tempfile.mkdtemp(prefix="tsc_"))
        self._states = None
        self.running = False

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int, delta: float, setback: float = 0.0):
        self.close()
        self.seed, self.delta, self.setback = int(seed), float(delta), float(setback)
        net = self.net if self.setback <= 0 else ensure_network(self.setback)
        vehicles = sample_arrivals(self.profile, self.seed)
        self.release = np.array([v[0] for v in vehicles])
        route = write_route_file(vehicles, self._tmp / f"r{os.getpid()}.rou.xml", C.V_MAX, C.ACCEL, C.DECEL,
                                 C.VEH_LENGTH, C.MIN_GAP)
        traci.start(["sumo", "-n", str(net), "-r", str(route), "--step-length", str(self.dt),
                     "--seed", str(self.seed), "--time-to-teleport", "-1", "--no-step-log", "true",
                     "--no-warnings", "true", "--collision.action", "warn", "--end", str(self.H + 1)])
        self.running = True
        if self._states is None:
            links = traci.trafficlight.getControlledLinks("C")
            self._states = ["".join(self._link_state(l, lanes) for l in links) for lanes in PHASE_LANES]
        self.t, self.g = 0.0, self.g0.copy()
        self.departed = self.arrived = self.collisions = self.k = 0
        self.halt_area = self.pend_area = 0.0
        return self.observe()

    @staticmethod
    def _link_state(link, lanes) -> str:
        if not link or link[0][0] not in lanes:
            return "r"
        src, dst = link[0][0].rsplit("_", 1)[0], link[0][1].rsplit("_", 1)[0]
        return "g" if PERMISSIVE_LEFT and dst == _LEFT[src[0]] else "G"

    def step(self, action: int, delta: float | None = None):
        """One cycle. `delta` overrides the design for this decision only (EnvPG current copy)."""
        d = self.delta if delta is None else float(delta)
        phase, sign = decode_action(int(action))
        if phase is not None:
            self.g[phase] = np.clip(self.g[phase] + sign * d, self.g_min, self.g_max)
        return self._run_cycle()

    def step_with_greens(self, greens):
        """Reference controllers (fixed time, Webster) set the greens directly."""
        self.g = np.clip(np.asarray(greens, float), self.g_min, self.g_max)
        return self._run_cycle()

    def _run_cycle(self):
        before = self.halt_area + self.pend_area
        if self.g.sum() <= 0:                    # all phases skipped: hold red for 1 s so time advances
            traci.trafficlight.setRedYellowGreenState("C", "r" * len(self._states[0]))
            self._advance(1.0)
        for i in range(N_PHASES):
            if self.g[i] <= 0 or self.done:      # skipped phase (Liang Sec. III)
                continue
            traci.trafficlight.setRedYellowGreenState("C", self._states[i])
            self._advance(self.g[i])
            traci.trafficlight.setRedYellowGreenState("C", self._states[i].replace("G", "y").replace("g", "y"))
            self._advance(self.yellow)
        self.k += 1
        cost = (self.halt_area + self.pend_area - before) / self.H
        return self.observe(), cost, self.done

    @property
    def done(self) -> bool:
        return self.t >= self.H - 1e-9

    def close(self):
        if self.running:
            traci.close()
            self.running = False

    # --------------------------------------------------------------- simulation
    def _advance(self, duration: float):
        for _ in range(int(round(duration / self.dt))):
            if self.done:
                return
            traci.simulationStep()
            self.t = traci.simulation.getTime()
            self.departed += traci.simulation.getDepartedNumber()
            self.arrived += traci.simulation.getArrivedNumber()
            halted = sum(traci.edge.getLastStepHaltingNumber(e) for e in INCOMING)
            self.halt_area += halted * self.dt
            self.pend_area += self.pending() * self.dt
            self.collisions += traci.simulation.getCollidingVehiclesNumber()

    def pending(self) -> int:
        """Released (depart < t) but not inserted. Equals len(getPendingVehicles()) (test)."""
        return int(np.searchsorted(self.release, self.t - 1e-6, side="right")) - self.departed

    # ------------------------------------------------------------- observation
    def observe(self):
        """(grid [2, 60, 60], vec [10]). grid[0] = presence, grid[1] = speed in m/s (Liang Sec. V-A)."""
        grid = np.zeros((2, GRID, GRID), dtype=np.float32)
        for vid in traci.vehicle.getIDList():
            x, y = traci.vehicle.getPosition(vid)
            col, row = int((x + 150.0) // C.GRID_CELL), int((150.0 - y) // C.GRID_CELL)
            if 0 <= row < GRID and 0 <= col < GRID:
                grid[0, row, col] = 1.0
                grid[1, row, col] = traci.vehicle.getSpeed(vid)
        queue = [sum(traci.lane.getLastStepHaltingNumber(l) for l in lanes) / 20.0 for lanes in PHASE_LANES]
        vec = np.array(list(self.g / 60.0) + [self.t / self.H, self.pending() / 50.0] + queue, dtype=np.float32)
        return grid, vec

    def metrics(self) -> dict:
        released = int(np.searchsorted(self.release, self.H + 1e-6, side="right"))
        return {"J_Q": (self.halt_area + self.pend_area) / self.H, "J_halt": self.halt_area / self.H,
                "J_pend": self.pend_area / self.H, "released": released,
                "pending_end": released - self.departed, "throughput": self.arrived,
                "collisions": self.collisions, "decisions": self.k,
                "wait_per_veh_s": (self.halt_area + self.pend_area) / max(released, 1)}
