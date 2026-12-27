"""Score-function (SF) co-design baseline.   [Manuscript Sec. V-C]

As in the EnvPG paper's SF benchmark (Schaff et al. 2019; Cauz et al. 2024): in every episode
the design is drawn from a Gaussian N(mu, s^2), the policy (input: the drawn Delta) is trained by
PPO on those episodes, and (mu, log s) follow the likelihood-ratio gradient of J:
    dJ/dmu = E[(J - b)(Delta - mu)/s^2],   dJ/dlog s = E[(J - b)((Delta - mu)^2/s^2 - 1)],
with b = batch mean of J. The reported design is mu. Episodes per iteration = M + N of EnvPG,
so both methods use the same simulation budget.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .fd import fd_gradient
from .models import Actor, ValueNet
from .ppo import ppo_update
from .rollout import evaluate, make_pool, policy_episode, save_actor


def run_sf(scenario, delta_init, seed, out_dir: Path, actor_init: Path, iters=60, episodes=14, s_init=2.0,
           s_min=0.2, lr_design=0.25, lr_actor=3e-5, val_every=5, n_val=10, n_fd=20, workers=2):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(dict(scenario=scenario, delta_init=delta_init, seed=seed,
                                                         iters=iters, episodes=episodes, s_init=s_init, s_min=s_min,
                                                         lr_design=lr_design, lr_actor=lr_actor,
                                                         actor_init=str(actor_init)), indent=2))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, value = Actor(), ValueNet()
    actor.load_state_dict(torch.load(actor_init))
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-4)
    params = torch.tensor([float(delta_init), float(np.log(s_init))], requires_grad=True)   # (mu, log s)
    opt_d = torch.optim.Adam([params], lr=lr_design)
    lo, hi = C.DELTA_BOUNDS
    base = C.TRAIN_SEED0 + 100_000 * seed + 70_000 + int(10 * delta_init) * 1_000
    hist, t0 = [], time.time()
    cur = out_dir / "actor_current.pt"
    with make_pool(scenario, workers) as pool:
        for k in range(iters + 1):
            mu, s = float(params[0]), max(float(torch.exp(params[1])), s_min)
            path = save_actor(actor, cur)
            rec = {"k": k, "delta": mu, "s": s, "wall_s": time.time() - t0}
            if k % val_every == 0 or k == iters:
                jv = evaluate(pool, path, mu, C.VAL_SEEDS[:n_val])
                rec["val_J"], rec["val_sd"] = float(jv.mean()), float(jv.std(ddof=1))
            if k == iters:
                rec["fd"] = fd_gradient(pool, path, mu, 1.0, C.FD_SEEDS[:n_fd])
                hist.append(rec)
                break
            deltas = np.clip(mu + s * rng.standard_normal(episodes), lo, hi)
            eps = pool.map(policy_episode, [{"actor_path": path, "delta": float(deltas[i]),
                                             "traffic_seed": base + k * 100 + i,
                                             "policy_seed": 600_000 + base + k * 100 + i} for i in range(episodes)])
            J = np.array([e["metrics"]["J_Q"] for e in eps])
            adv = J - J.mean()
            g_mu = float(np.mean(adv * (deltas - mu) / s ** 2))
            g_ls = float(np.mean(adv * ((deltas - mu) ** 2 / s ** 2 - 1.0)))
            opt_d.zero_grad()
            params.grad = torch.tensor([g_mu, g_ls])
            opt_d.step()
            with torch.no_grad():
                params[0].clamp_(lo, hi)
                params[1].clamp_(min=float(np.log(s_min)))
            ppo_update(actor, value, opt_a, opt_v, eps, deltas)
            rec.update({"grad": g_mu, "grad_abs": abs(g_mu), "train_J": float(J.mean())})
            hist.append(rec)
            print(f"[SF {scenario} start{delta_init:g} s{seed}] k {k:3d}  mu {mu:6.3f}  s {s:5.2f}  J {J.mean():7.3f}"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
            (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    save_actor(actor, out_dir / "actor_final.pt")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    return hist
