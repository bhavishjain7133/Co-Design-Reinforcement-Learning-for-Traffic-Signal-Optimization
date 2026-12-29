"""Frozen-policy profile (reference for Stage 2) and the final held-out evaluation.
[Manuscript Sec. VI-B, VI-E]
Folder convention (written by run.py):
  runs/stage1/<scenario>_s<seed>/            PPO, design-conditioned
  runs/oracle/<scenario>_d<Delta>_s<seed>/    PPO at one fixed Delta
  runs/stage2/<scenario>_start<D0>_s<seed>/   EnvPG, frozen actor
  runs/stage3/<scenario>_start<D0>_s<seed>/   EnvPG, joint
  runs/sf/<scenario>_start<D0>_s<seed>/       score-function baseline
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .fd import fd_gradient, frozen_profile
from .rollout import controller_episode, evaluate, make_pool, policy_episode


def load_actor(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the stage that writes it first")
    return str(path)


def profile_run(scenario: str, seed: int = 1, workers: int = 2, n_seeds: int = 20) -> dict:
    """J(theta_1, Delta) on a fine grid and FD gradients at 4 points, for the Stage-1 policy."""
    actor = load_actor(C.RUNS / "stage1" / f"{scenario}_s{seed}" / "actor_final.pt")
    grid = np.arange(1.0, 15.01, 1.0)
    with make_pool(scenario, workers) as pool:
        prof = frozen_profile(pool, actor, grid, C.VAL_SEEDS[:n_seeds])
        prof["fd"] = [fd_gradient(pool, actor, d, 1.0, C.FD_SEEDS[:n_seeds]) for d in (2.0, 5.0, 8.0, 12.0)]
    out = C.RUNS / "profile"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{scenario}_s{seed}.json").write_text(json.dumps(prof, indent=1))
    return prof


def _final_delta(run_dir: Path) -> float:
    h = json.loads((run_dir / "history.json").read_text())
    return float(h[-1]["delta"])


def final_eval(scenario: str, workers: int = 2, n_test: int = 50, only: str | None = None) -> pd.DataFrame:
    """Test evaluation of every run (50 test seeds). only = a co-design folder name: evaluate just that
    folder and replace its rows in the existing runs/final/<scenario>.csv (other rows kept unchanged)."""
    seeds = C.TEST_SEEDS[:n_test]
    rows = []
    with make_pool(scenario, workers) as pool:
        def add(method, run_dir, delta, start=np.nan, seed=np.nan, actor="actor_final.pt"):
            j = evaluate(pool, load_actor(run_dir / actor), delta, seeds, offset=17000)
            rows.extend({"scenario": scenario, "method": method, "start": start, "seed": seed, "delta": delta,
                         "test_seed": s, "J_Q": float(v)} for s, v in zip(seeds, j))
            print(f"{method:8s} start={start} seed={seed} Delta={delta:6.3f}  test J_Q {j.mean():.3f}", flush=True)

        for d in ([] if only else sorted((C.RUNS / "stage1").glob(f"{scenario}_s*"))):
            add("stage1", d, C.DELTA0, seed=int(d.name.split("_s")[-1]))
        for d in ([] if only else sorted((C.RUNS / "oracle").glob(f"{scenario}_d*_s*"))):
            m = re.match(rf"{scenario}_d([\d.]+)_s(\d+)", d.name)
            add("oracle", d, float(m.group(1)), seed=int(m.group(2)))
        pf = C.RUNS / "profile" / f"{scenario}_s1.json"
        s1 = C.RUNS / "stage1" / f"{scenario}_s1"
        if not only and pf.exists() and s1.exists():      # Stage-1 policy at the best Delta of its validation grid
            p = json.loads(pf.read_text())
            add("frozen_best", s1, float(p["grid"][int(np.argmin(p["mean"]))]), seed=1)
        for d in [] if only else sorted((C.RUNS / "oracle2").glob(f"{scenario}_d*_s*"), key=lambda p: float(p.name.split("_d")[1].split("_s")[0])):
            m = re.match(rf"{scenario}_d([\d.]+)_s(\d+)", d.name)
            if (d / "summary.json").exists():
                add("oracle2", d, float(m.group(1)), seed=int(m.group(2)), actor="actor_best.pt")
                add("oracle2_last", d, float(m.group(1)), seed=int(m.group(2)))
        for folder in ((only,) if only else ("codesign", "codesign2", "codesign3", "codesignfd", "codesignfd2")):
            for d in sorted((C.RUNS / folder).glob(f"{scenario}_start*_s*")):
                m = re.match(rf"{scenario}_start([\d.]+)_s(\d+)", d.name)
                sf = d / "summary.json"
                if sf.exists():
                    sm = json.loads(sf.read_text())
                    add(folder, d, float(sm["best_delta"]), start=float(m.group(1)), seed=int(m.group(2)),
                        actor="actor_best.pt")
                    add(folder + "_last", d, float(sm["final_delta"]), start=float(m.group(1)), seed=int(m.group(2)))
        for stage in (() if only else ("stage2", "stage3", "sf")):
            for d in sorted((C.RUNS / stage).glob(f"{scenario}_start*_s*")):
                m = re.match(rf"{scenario}_start([\d.]+)_s(\d+)", d.name)
                if (d / "actor_final.pt").exists():
                    add(stage, d, _final_delta(d), start=float(m.group(1)), seed=int(m.group(2)))
    df = pd.DataFrame(rows)
    out = C.RUNS / "final"
    out.mkdir(parents=True, exist_ok=True)
    if only and (out / f"{scenario}.csv").exists():
        old = pd.read_csv(out / f"{scenario}.csv")
        old = old[~old.method.isin([only, only + "_last"])]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out / f"{scenario}.csv", index=False)
    return df


def check_stage1(scenario: str, seed: int = 1, workers: int = 2, n: int = 20) -> dict:
    """Diagnostic for a Stage-1 policy at Delta_0 on validation seeds: sampled policy (the one PPO
    trains and EnvPG differentiates), greedy policy, and the Webster tracker that uses the same action set."""
    actor = load_actor(C.RUNS / "stage1" / f"{scenario}_s{seed}" / "actor_final.pt")
    seeds = C.VAL_SEEDS[:n]
    with make_pool(scenario, workers) as pool:
        js = evaluate(pool, actor, C.DELTA0, seeds, greedy=False)
        jg = evaluate(pool, actor, C.DELTA0, seeds, greedy=True)
        tr = pool.map(controller_episode, [{"kind": "tracker", "delta": C.DELTA0, "traffic_seed": s} for s in seeds])
    jt = np.array([r["metrics"]["J_Q"] for r in tr])
    from .fd import ci_half
    res = {"scenario": scenario, "seed": seed, "delta": C.DELTA0, "n_seeds": n}
    print(f"\nStage 1 check: {scenario}, seed {seed}, Delta = {C.DELTA0} s, {n} validation seeds")
    print(f"{'controller':22s} {'J_Q mean':>9s} {'95% CI':>8s} {'minus tracker':>14s}")
    for name, j in (("PPO sampled", js), ("PPO greedy", jg), ("Webster tracker", jt)):
        res[name] = {"mean": float(j.mean()), "ci_half": float(ci_half(j)), "per_seed": j.tolist(),
                     "diff_vs_tracker": float((j - jt).mean()), "diff_ci_half": float(ci_half(j - jt))}
        print(f"{name:22s} {j.mean():9.2f} {ci_half(j):8.2f} {(j - jt).mean():+9.2f} +- {ci_half(j - jt):.2f}")
    # what the greedy policy actually does (5 seeds): actions, greens, entropy of pi
    with make_pool(scenario, workers) as pool:
        tr = pool.map(policy_episode, [{"actor_path": actor, "delta": C.DELTA0, "traffic_seed": s,
                                        "policy_seed": 7000 + s, "greedy": g, "record": False, "trace": True}
                                       for s in seeds[:5] for g in (True, False)])
    acts = np.concatenate([t["act"] for t in tr[0::2]])
    greens = [t["greens"] for t in tr[0::2]]
    ent = np.concatenate([t["entropy"] for t in tr[1::2]])
    from .env import N_ACTIONS, N_PHASES
    names = ["keep"] + [f"P{i}{s}" for i in range(N_PHASES) for s in "+-"]
    hist = {names[i]: float(np.mean(acts == i)) for i in range(N_ACTIONS)}
    g_end = np.mean([g[-1] for g in greens], axis=0)
    g_min = np.min(np.concatenate(greens), axis=0)
    res["greedy_actions"] = hist
    res["greedy_final_greens"] = g_end.tolist()
    res["greedy_min_greens"] = g_min.tolist()
    res["greedy_greens_seed0"] = greens[0].tolist()
    res["entropy_mean"] = float(ent.mean())
    res["entropy_max"] = float(np.log(N_ACTIONS))
    print("greedy action share  :", "  ".join(f"{k}:{v:.2f}" for k, v in hist.items()))
    print("greedy greens at end :", np.round(g_end, 1), "  min over episode:", np.round(g_min, 1))
    print(f"policy entropy       : {ent.mean():.3f}  (uniform = {np.log(N_ACTIONS):.3f})")
    out = C.RUNS / "check"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{scenario}_s{seed}.json").write_text(json.dumps(res, indent=1))
    return res
