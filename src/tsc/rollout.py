"""Running episodes in parallel worker processes (one SUMO instance per process).

Every episode is reproducible: the traffic comes from `traffic_seed`; the policy's action
sampling, epsilon-exploration and design perturbation come from `policy_seed`. The same pair
of seeds for two designs gives a paired (common-random-numbers) comparison.
Networks are passed to workers as a saved file (`actor_path`), not pickled per task.
"""
from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from . import config as C
from . import controllers as K
from .env import N_ACTIONS, SignalEnv
from .models import Actor

_ENV: SignalEnv | None = None
_PROFILE = None
_CACHE = {}


def _init(scenario: str, scale: float):
    global _ENV, _PROFILE
    torch.set_num_threads(1)
    _PROFILE = C.profile(scenario, scale)
    _ENV = SignalEnv(_PROFILE)


def make_pool(scenario: str, workers: int, scale: float = C.DEMAND_SCALE):
    return get_context("spawn").Pool(workers, initializer=_init, initargs=(scenario, scale))


def save_actor(actor, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), path)
    return str(path)


def _load_actor(path: str) -> Actor:
    key = (path, Path(path).stat().st_mtime_ns)
    if key not in _CACHE:
        _CACHE.clear()
        a = Actor()
        a.load_state_dict(torch.load(path))
        a.eval()
        _CACHE[key] = a
    return _CACHE[key]


def _reflect(x: float, lo: float, hi: float) -> float:
    """Perturbed design reflected into [lo, hi]; clipping would pile mass on the bound and bias
    the critic's slope there (seen in Stage 2 v1 at Delta = 15)."""
    if x < lo:
        x = 2 * lo - x
    if x > hi:
        x = 2 * hi - x
    return float(np.clip(x, lo, hi))


def _t(grid, vec):
    return torch.from_numpy(grid).unsqueeze(0), torch.from_numpy(vec).unsqueeze(0)


def policy_episode(task: dict) -> dict:
    """task: actor_path, delta, traffic_seed, policy_seed;
    optional: sigma (std of the per-decision design perturbation, EnvPG Alg. 1), eps, greedy, record,
    trace (also return the greens after every decision and the policy entropy, for diagnostics)."""
    actor = _load_actor(task["actor_path"])
    delta, sigma = float(task["delta"]), float(task.get("sigma", 0.0))
    eps, greedy, record = float(task.get("eps", 0.0)), bool(task.get("greedy", False)), bool(task.get("record", True))
    rng = np.random.default_rng(int(task["policy_seed"]))
    gen = torch.Generator().manual_seed(int(task["policy_seed"]))
    lo, hi = C.DELTA_BOUNDS
    (grid, vec), done = _ENV.reset(task["traffic_seed"], delta, float(task.get("setback", 0.0))), False
    G, V, A, R, Z, LP = [grid], [vec], [], [], [], []
    trace, GR, ENT = bool(task.get("trace", False)), [], []
    z_in = torch.tensor([float(task.get("delta_policy", delta))])   # design the policy is told (diagnostics)
    while not done:
        with torch.no_grad():
            p = actor.probs(*_t(grid, vec), z_in)[0]
        if greedy:
            a = int(torch.argmax(p))
        elif eps > 0 and rng.random() < eps:
            a = int(rng.integers(N_ACTIONS))
        else:
            a = int(torch.multinomial(p, 1, generator=gen))
        z_cur = _reflect(delta + sigma * rng.standard_normal(), lo, hi) if sigma > 0 else delta
        if trace:
            ENT.append(float(-(p * torch.log(p + 1e-12)).sum()))
        (grid, vec), c, done = _ENV.step(a, z_cur)
        if trace:
            GR.append(_ENV.g.copy())
        A.append(a); R.append(c); Z.append(z_cur); LP.append(float(torch.log(p[a] + 1e-12)))
        if record:
            G.append(grid); V.append(vec)
    m = _ENV.metrics()
    _ENV.close()
    out = {"metrics": m, "cost": np.array(R), "act": np.array(A), "z_cur": np.array(Z), "logp": np.array(LP)}
    if record:
        out["grid"], out["vec"] = np.stack(G), np.stack(V)     # length T+1 (last = terminal)
    if trace:
        out["greens"], out["entropy"] = np.stack(GR), np.array(ENT)
    return out


def tracker_episode(task: dict) -> dict:
    """Webster tracker (same action set as the policy) at design task["delta"]; records the
    states and actions, which are the demonstrations for the Stage-1 warm start."""
    delta = float(task["delta"])
    (grid, vec), done = _ENV.reset(task["traffic_seed"], delta), False
    tracker = K.TargetTracker(K.webster_tod(_PROFILE))
    G, V, A = [], [], []
    while not done:
        a = tracker.act(_ENV.g, delta, _ENV.t)
        G.append(grid); V.append(vec); A.append(a)
        (grid, vec), _, done = _ENV.step(a)
    m = _ENV.metrics()
    _ENV.close()
    return {"grid": np.stack(G), "vec": np.stack(V), "act": np.array(A), "delta": delta, "metrics": m}


def dagger_episode(task: dict) -> dict:
    """DAgger: the current (greedy) policy drives, the Webster tracker labels every visited state."""
    actor = _load_actor(task["actor_path"])
    delta = float(task["delta"])
    (grid, vec), done = _ENV.reset(task["traffic_seed"], delta), False
    tracker = K.TargetTracker(K.webster_tod(_PROFILE))
    z_in = torch.tensor([delta])
    G, V, A = [], [], []
    while not done:
        G.append(grid); V.append(vec); A.append(tracker.act(_ENV.g, delta, _ENV.t))
        with torch.no_grad():
            a = int(torch.argmax(actor.probs(*_t(grid, vec), z_in)[0]))
        (grid, vec), _, done = _ENV.step(a)
    m = _ENV.metrics()
    _ENV.close()
    return {"grid": np.stack(G), "vec": np.stack(V), "act": np.array(A), "delta": delta, "metrics": m}


def controller_episode(task: dict) -> dict:
    """task: kind in {fixed30, fixed40, webster_flat, webster_tod, tracker}, traffic_seed, optional delta."""
    kind, delta = task["kind"], float(task.get("delta", C.DELTA0))
    _, done = _ENV.reset(task["traffic_seed"], delta), False
    if kind.startswith("fixed"):
        target = K.fixed(float(kind[5:]))
    elif kind == "webster_flat":
        target = K.webster_flat(_PROFILE)
    else:
        target = K.webster_tod(_PROFILE)
    tracker = K.TargetTracker(target)
    while not done:
        if kind == "tracker":
            _, _, done = _ENV.step(tracker.act(_ENV.g, delta, _ENV.t))
        else:
            _, _, done = _ENV.step_with_greens(target(_ENV.t))
    m = _ENV.metrics()
    _ENV.close()
    return {"metrics": m, **task}


def evaluate(pool, actor_path: str, delta: float, seeds, greedy: bool = False, offset: int = 7000,
             delta_policy: float | None = None, setback: float = 0.0) -> np.ndarray:
    """J_Q of a policy at design delta on fixed seeds (policy stream = offset + seed, so paired).
    delta_policy: design given to the policy if different from the one applied (diagnostics only)."""
    tasks = [{"actor_path": actor_path, "delta": delta, "traffic_seed": s, "policy_seed": offset + s,
              "greedy": greedy, "record": False, "setback": setback,
              **({} if delta_policy is None else {"delta_policy": delta_policy})}
             for s in seeds]
    return np.array([r["metrics"]["J_Q"] for r in pool.map(policy_episode, tasks)])
