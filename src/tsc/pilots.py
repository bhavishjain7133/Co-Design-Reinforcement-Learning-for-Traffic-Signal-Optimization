"""Experiments that need no learning.   [Manuscript Sec. III-E and V]
P0: saturation flow (Liang's vehicles), Webster degree of saturation for Liang's demand,
    and a simulated capacity check (is the intersection stable? -> W6).
P1: is Delta well posed? (Webster-tracking controller with the RL action set; W3, W4).
baselines: Liang's fixed-time 30 s / 40 s plans and Webster plans on the test seeds.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import libsumo as traci

from . import config as C
from . import controllers as K
from .demand import write_route_file
from .fd import ci_half
from .network import ensure_network
from .rollout import controller_episode, make_pool

BASELINES = ("fixed30", "fixed40", "webster_flat", "webster_tod")


# ------------------------------------------------------------------ P0
def measure_saturation_flow(repeats: int = 5) -> dict:
    """Queue the north approach (red 120 s, all three lanes), then green 60 s; per-lane discharge
    rate from stop-line crossings after the first 10 s of green (start-up excluded)."""
    net = ensure_network()
    lanes = ("N2C_0", "N2C_1", "N2C_2")
    rates = {l: [] for l in lanes}
    (C.RUNS / "P0").mkdir(parents=True, exist_ok=True)
    for rep in range(repeats):
        veh = [(round(0.4 * i, 1), s) for i, s in enumerate(["N0", "N1", "N2"] * 100)]
        route = write_route_file(veh, C.RUNS / "P0" / "saturation.rou.xml", C.V_MAX, C.ACCEL, C.DECEL,
                                 C.VEH_LENGTH, C.MIN_GAP)
        traci.start(["sumo", "-n", str(net), "-r", str(route), "--step-length", str(C.STEP_LENGTH),
                     "--seed", str(rep), "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1"])
        links = traci.trafficlight.getControlledLinks("C")
        traci.trafficlight.setRedYellowGreenState("C", "r" * len(links))
        for _ in range(int(120 / C.STEP_LENGTH)):
            traci.simulationStep()
        traci.trafficlight.setRedYellowGreenState("C", "".join("G" if l and l[0][0].startswith("N2C") else "r" for l in links))
        prev = {l: set(traci.lane.getLastStepVehicleIDs(l)) for l in lanes}
        cross = {l: [] for l in lanes}
        for k in range(int(60 / C.STEP_LENGTH)):
            traci.simulationStep()
            for l in lanes:
                cur = set(traci.lane.getLastStepVehicleIDs(l))
                cross[l] += [k * C.STEP_LENGTH] * len(prev[l] - cur)
                prev[l] = cur
        traci.close()
        for l in lanes:
            t = np.array(cross[l]); t = t[t >= 10.0]
            rates[l].append(3600.0 * (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 else np.nan)
    return {"lane0": float(np.nanmean(rates["N2C_0"])), "lane1": float(np.nanmean(rates["N2C_1"])),
            "lane2": float(np.nanmean(rates["N2C_2"])), "per_repeat": {l: rates[l] for l in lanes}}


def webster_table(sat: dict, scale: float = C.DEMAND_SCALE) -> list[dict]:
    rows = []
    for sc, periods in C.SCENARIOS.items():
        prof = C.profile(sc, scale)
        start = 0.0
        for i, (dur, _) in enumerate(periods):
            y = K.flow_ratios(prof, start, sat)
            cyc, g, X = K.webster_greens(y)
            rows.append({"scenario": sc, "period": i + 1, "start_s": start, "y": np.round(y, 4).tolist(),
                         "Y": float(y.sum()), "cycle_s": float(cyc), "greens_s": np.round(g, 1).tolist(), "X": float(X)})
            start += dur
    return rows


def p0(workers: int = 2) -> dict:
    out = C.RUNS / "P0"
    out.mkdir(parents=True, exist_ok=True)
    sat = measure_saturation_flow()
    sat_flow = {k: sat[k] for k in ("lane0", "lane1", "lane2")}
    table = webster_table(sat_flow)
    cal = {"sat_flow_vph": sat_flow, "saturation_raw": sat, "webster_liang_demand": table}
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))
    # simulated check: every baseline in every scenario (10 validation seeds), and a demand-scale sweep
    rows = []
    for sc in C.SCENARIOS:
        with make_pool(sc, workers) as pool:
            res = pool.map(controller_episode, [{"kind": k, "traffic_seed": s, "scale": C.DEMAND_SCALE}
                                                for k in BASELINES for s in C.VAL_SEEDS[:10]])
        rows += [{"scenario": sc, "scale": C.DEMAND_SCALE, "plan": r["kind"], "seed": r["traffic_seed"], **r["metrics"]} for r in res]
    for scale in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1} - {C.DEMAND_SCALE}):
        with make_pool(C.MAIN_SCENARIO, workers, scale) as pool:
            res = pool.map(controller_episode, [{"kind": k, "traffic_seed": s, "scale": scale}
                                                for k in ("fixed30", "webster_tod") for s in C.VAL_SEEDS[:10]])
        rows += [{"scenario": C.MAIN_SCENARIO, "scale": scale, "plan": r["kind"], "seed": r["traffic_seed"],
                  **r["metrics"]} for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(out / "capacity_check.csv", index=False)
    print("\nSaturation flow (veh/h):", {k: round(v) for k, v in sat_flow.items()})
    print(f"\nWebster at demand scale {C.DEMAND_SCALE}:")
    print(pd.DataFrame(table)[["scenario", "period", "Y", "cycle_s", "X"]].round(3).to_string(index=False))
    print(f"\nSimulated at demand scale {C.DEMAND_SCALE} (10 seeds):")
    print(df[df.scale == C.DEMAND_SCALE].groupby(["scenario", "plan"])[["J_Q", "J_pend", "pending_end", "wait_per_veh_s"]]
          .mean().round(2).to_string())
    return cal


# ------------------------------------------------------------------ P1
def p1(workers: int = 2) -> pd.DataFrame:
    out = C.RUNS / "P1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in C.SCENARIOS:
        with make_pool(sc, workers) as pool:
            res = pool.map(controller_episode, [{"kind": "tracker", "delta": d, "traffic_seed": s}
                                                for d in C.ORACLE_GRID for s in C.VAL_SEEDS])
        rows += [{"scenario": sc, "delta": r["delta"], "seed": r["traffic_seed"], **r["metrics"]} for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    verdict = {}
    for sc, g in df.groupby("scenario"):
        piv = g.pivot(index="seed", columns="delta", values="J_Q")
        best = float(piv.mean().idxmin())
        halves = [ci_half(piv[d] - piv[best]) for d in piv.columns if d != best]
        span = float(piv.mean().max() - piv.mean().min())
        verdict[sc] = {"best_delta": best, "W3_interior_minimum": bool(min(C.ORACLE_GRID) < best < max(C.ORACLE_GRID)),
                       "span_veh": span, "median_paired_ci_half": float(np.median(halves)),
                       "W4_identifiable": bool(span >= 3 * np.median(halves)),
                       "J_by_delta": {str(d): float(piv[d].mean()) for d in piv.columns}}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))
    return df


# ------------------------------------------------------------------ baselines on test seeds
def baselines(scenario: str, workers: int = 2) -> pd.DataFrame:
    out = C.RUNS / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    with make_pool(scenario, workers) as pool:
        res = pool.map(controller_episode, [{"kind": k, "traffic_seed": s} for k in BASELINES for s in C.TEST_SEEDS])
    df = pd.DataFrame([{"scenario": scenario, "method": r["kind"], "seed": r["traffic_seed"], **r["metrics"]} for r in res])
    df.to_csv(out / f"{scenario}.csv", index=False)
    print(df.groupby("method")[["J_Q", "pending_end", "wait_per_veh_s"]].mean().round(3))
    return df
