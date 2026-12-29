"""Stages 2 and 3: EnvPG actor-critic (Srivastava, EnvPG v3, Algorithm 1) for the design Delta.
[Manuscript Sec. IV-C, IV-D]

Per outer iteration k (baseline design zeta_k = Delta_k):
 1. M episodes with the policy pi(.|s, zeta_k); at every decision the design used for the green
    update is perturbed: zeta_pert = clip(zeta_k + sigma*N(0,1))  (current-step copy).
 2. Critic Q_phi(s, a, zeta, xi) by TD (Eq. 24-25):
        y = c + beta*log pi(a|s,zeta_k) + (1-done) * sum_a' pi(a'|s',zeta_k) Q_target(s',a',zeta_k,zeta_k)
        loss = (Q_phi(s, a, zeta_pert, zeta_k) - y)^2
 3. N episodes at zeta_k without perturbation give the visited states (w(s), Eq. 21) and the
    design gradient (Eq. 22), gamma = 1:
        g = (1/N) sum_episodes sum_t sum_a [ pi(a|s_t,zeta_k) dQ(s_t,a,zeta,zeta_k)/dzeta
                                           + dpi(a|s_t,zeta)/dzeta * Q(s_t,a,zeta_k,zeta_k) ]  at zeta = zeta_k
    (sum_a pi * dlog pi * Q = sum_a dpi * Q). Derivatives by autograd through the networks only,
    never through SUMO.
 4. Stage 3 only: actor step on the same states (entropy-regularised PG, Eq. 16/23).
 5. After warm-up: zeta_{k+1} = Proj_[1,15](Adam step along -g).
Stage 2: actor frozen (Stage-1 policy), beta = 0.  Stage 3: actor updated, beta annealed to ~0.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .fd import fd_gradient
from .models import Actor, TwoCopyCritic, ValueNet
from .ppo import ppo_update
from .rollout import evaluate, make_pool, policy_episode, save_actor

COST_SCALE = 0.1      # critic works with 0.1 * cost; gradients are rescaled back to J_Q units


def _transitions(eps):
    keys = {"g": [], "v": [], "g2": [], "v2": [], "a": [], "c": [], "d": [], "z": [], "rtg": []}
    for ep in eps:
        T = len(ep["act"])
        keys["g"].append(ep["grid"][:-1]); keys["v"].append(ep["vec"][:-1])
        keys["g2"].append(ep["grid"][1:]); keys["v2"].append(ep["vec"][1:])
        keys["a"].append(ep["act"]); keys["c"].append(ep["cost"] * COST_SCALE); keys["z"].append(ep["z_cur"])
        d = np.zeros(T, np.float32); d[-1] = 1.0; keys["d"].append(d)
        keys["rtg"].append(np.cumsum((ep["cost"] * COST_SCALE)[::-1])[::-1].copy())   # return-to-go (gamma = 1)
    out = {k: torch.as_tensor(np.concatenate(v)) for k, v in keys.items()}
    out["a"] = out["a"].long()
    for k in ("c", "d", "z", "rtg"):
        out[k] = out[k].float()
    return out


def design_gradient(actor, critic, grids, vecs, zk: float, n_episodes: int, beta: float = 0.0) -> float:
    g, v = torch.as_tensor(grids), torch.as_tensor(vecs)
    z = torch.tensor(zk, requires_grad=True)
    zc = torch.full((len(g),), zk)
    zv = z.expand(len(g))
    with torch.no_grad():
        pi_k = actor.probs(g, v, zc)
        q_k = critic(g, v, zc, zc)
    q_z = critic(g, v, zv, zc)              # current copy varies, future copy fixed at zeta_k
    pi_z = actor.probs(g, v, zv)
    f = (pi_k * q_z).sum() + (pi_z * q_k).sum()
    if beta > 0:                            # c^H contains beta*log pi
        f = f + beta * COST_SCALE * (pi_k * torch.log(pi_z + 1e-12)).sum()
    (grad,) = torch.autograd.grad(f / n_episodes, z)
    return float(grad) / COST_SCALE


def run_envpg(scenario, stage, delta_init, seed, out_dir: Path, actor_init: Path, iters=60, warmup=10,
              M=8, N=6, sigma=1.0, eps=0.1, critic_steps=100, batch=128, window=3, lr_critic=1e-4,
              lr_actor=3e-5, actor_steps=10, lr_zeta=0.25, polyak=0.995, beta0=0.05, beta_anneal=0.95,
              beta_min=1e-3, val_every=5, n_val=10, fd_every=0, fd_h=1.0, n_fd=20, workers=2, critic_target="td",
              policy="auto", zeta_decay=None, zeta_opt="adam", step_clip=None, entropy_reg=False, ppo_ent=0.01,
              fixed_design=False, actor_anneal=False, ent_anneal=False, critic_reset=False,
              design_grad="envpg", fd_design_every=5, step_decay=None):
    """critic_target: "td" = Algorithm 1 (bootstrap at zeta_k); "mc" = Monte-Carlo return-to-go
    of the perturbed episode (no bootstrapping; diagnostic for the bias of the TD critic).
    policy: "auto" = frozen (stage 2) / EnvPG actor step (stage 3);
            "ppo"  = co-design: the policy is updated by PPO on the N episodes at zeta_k while the
                     design is updated by EnvPG in the same iteration (value net from Stage 1).
    zeta_decay: if set, design step size lr_zeta * d / (d + k - warmup) (Robbins-Monro), so that the
                design steps shrink to 0 and the iterate can settle.
    zeta_opt: "adam" (as before) or "sgd" = the plain step of the EnvPG paper, Eq. 14:
              Delta_{k+1} = Proj(Delta_k - lr_zeta * g_k); the step then shrinks only when g_k does.
    step_clip: largest design change per iteration (safety for a noisy g_k).
    entropy_reg: co-design with the entropy-regularised objective J_H of the EnvPG paper (Eq. 13):
                 beta_k = max(beta_min, beta0 * beta_anneal^k) enters the critic target and the design
                 gradient, and PPO uses entropy bonus ppo_ent, so that the policy stays stochastic.
    actor_anneal: PPO step size lr_actor * (1 - k/iters), so that the policy iterate settles (standard PPO).
    ent_anneal:   PPO entropy bonus ppo_ent * beta_k / beta0, the same temperature schedule as J_H.
    fixed_design: oracle at a fixed Delta: the same PPO learner, budget and seeds, no critic and no design step.
    critic_reset: a fresh critic (and target) every iteration, trained only on the current replay window.
    design_grad:  "envpg" (critic-based, Eq. 22) or "fd": paired finite difference [J(D+h)-J(D-h)]/2h of the
                  current policy on n_fd fresh training-traffic seeds, every fd_design_every iterations
                  (no critic); the design step is taken only on those iterations.
    step_decay:   sgd only: design step size lr_zeta / (1 + j / step_decay), j = number of design steps already
                  taken (Robbins-Monro: sum of steps infinite, sum of squares finite), so that Delta can settle."""
    assert stage in (2, 3)
    mode = policy if policy != "auto" else ("frozen" if stage == 2 else "envpg")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in dict(locals()).items() if k != "out_dir"}
    cfg["sat_flow"] = C.saturation_flows()
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(seed)
    actor = Actor()
    actor.load_state_dict(torch.load(actor_init))
    critic = TwoCopyCritic()
    target = copy.deepcopy(critic)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    if mode == "ppo":
        value = ValueNet()
        value.load_state_dict(torch.load(Path(actor_init).parent / "value_final.pt"))
        opt_v = torch.optim.Adam(value.parameters(), lr=1e-4)
    zeta = torch.tensor([float(delta_init)], requires_grad=True)
    opt_z = torch.optim.Adam([zeta], lr=lr_zeta)
    lo, hi = C.DELTA_BOUNDS
    buf, hist, t0 = [], [], time.time()
    n_design = 0                                     # design steps taken so far (for step_decay)
    best = [float("inf"), -1, float(delta_init)]     # co-design: best validation (J, k, Delta) and its policy
    cur = out_dir / "actor_current.pt"
    base = C.TRAIN_SEED0 + 100_000 * seed + 50_000 * stage + int(10 * delta_init) * 1_000
    if mode == "ppo":     # same traffic for every start (common random numbers across starts)
        base = C.TRAIN_SEED0 + 100_000 * seed + 200_000
    with make_pool(scenario, workers) as pool:
        for k in range(iters + 1):
            zk = float(zeta.detach())
            beta = max(beta_min, beta0 * beta_anneal ** k) if (mode == "envpg" or entropy_reg) else 0.0
            if mode == "ppo" and actor_anneal:
                for gp in opt_a.param_groups:
                    gp["lr"] = lr_actor * max(0.0, 1.0 - k / iters)
            ent_k = ppo_ent * (beta / beta0 if (ent_anneal and beta0 > 0) else 1.0)
            path = save_actor(actor, cur)
            rec = {"k": k, "delta": zk, "beta": beta, "wall_s": time.time() - t0,
                   "lr_actor": opt_a.param_groups[0]["lr"], "ppo_ent": ent_k}
            if k % val_every == 0 or k == iters:
                jv = evaluate(pool, path, zk, C.VAL_SEEDS[:n_val])
                rec["val_J"], rec["val_sd"] = float(jv.mean()), float(jv.std(ddof=1))
                if mode == "ppo" and rec["val_J"] < best[0]:
                    best[:] = [rec["val_J"], k, zk]
                    save_actor(actor, out_dir / "actor_best.pt")
            if (fd_every and k % fd_every == 0) or k == iters:
                rec["fd"] = fd_gradient(pool, path, zk, fd_h, C.FD_SEEDS[:n_fd])
            if k == iters:
                hist.append(rec)
                break
            # 1. perturbed episodes for the critic (none for the fixed-Delta oracle)
            losses = []
            use_fd = design_grad == "fd"
            if fixed_design or use_fd:
                eps_c = []
            else:
                eps_c = pool.map(policy_episode, [{"actor_path": path, "delta": zk, "sigma": sigma, "eps": eps,
                                                   "traffic_seed": base + k * 100 + i,
                                                   "policy_seed": 800_000 + base + k * 100 + i} for i in range(M)])
                buf = (buf + [_transitions(eps_c)])[-window:]
                data = {key: torch.cat([b[key] for b in buf]) for key in buf[0]}
                n = len(data["a"])
                if critic_reset:
                    critic = TwoCopyCritic()
                    target = copy.deepcopy(critic)
                    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic)
                # 2. critic (TD target bootstraps at the baseline zeta_k)
                for _ in range(critic_steps):
                    idx = torch.randint(0, n, (min(batch, n),))
                    g, v, g2, v2 = data["g"][idx], data["v"][idx], data["g2"][idx], data["v2"][idx]
                    a, c, d, zp = data["a"][idx], data["c"][idx], data["d"][idx], data["z"][idx]
                    zb = torch.full((len(idx),), zk)
                    with torch.no_grad():
                        if critic_target == "mc":
                            y = data["rtg"][idx]
                        else:
                            v_next = (actor.probs(g2, v2, zb) * target(g2, v2, zb, zb)).sum(-1)
                            y = c + (1 - d) * v_next
                        if beta > 0:
                            y = y + beta * COST_SCALE * torch.log(actor.probs(g, v, zb).gather(1, a[:, None]).squeeze(1) + 1e-12)
                    q = critic(g, v, zp, zb).gather(1, a[:, None]).squeeze(1)
                    loss = F.mse_loss(q, y)
                    opt_c.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_c.step()
                    with torch.no_grad():
                        for pt, pc in zip(target.parameters(), critic.parameters()):
                            pt.mul_(polyak).add_((1 - polyak) * pc)
                    losses.append(float(loss))
            # 3. unperturbed episodes at zeta_k: visited states, J estimate, design gradient
            eps_n = pool.map(policy_episode, [{"actor_path": path, "delta": zk, "traffic_seed": base + k * 100 + 50 + i,
                                               "policy_seed": 700_000 + base + k * 100 + i} for i in range(N)])
            grids = np.concatenate([e["grid"][:-1] for e in eps_n])
            vecs = np.concatenate([e["vec"][:-1] for e in eps_n])
            fd_step = use_fd and not fixed_design and k >= warmup and (k - warmup) % fd_design_every == 0
            if fd_step:          # paired FD on fresh training traffic (not the FD/validation/test seeds)
                rec["fd"] = fd_gradient(pool, path, zk, fd_h, [base + 500_000 + k * 100 + i for i in range(n_fd)])
                grad = rec["fd"]["grad"]
            elif fixed_design or use_fd:
                grad = 0.0
            else:
                grad = design_gradient(actor, critic, grids, vecs, zk, N, beta)
            rec.update({"grad": grad, "grad_abs": abs(grad), "critic_loss": float(np.mean(losses)) if losses else float("nan"),
                        "train_J": float(np.mean([e["metrics"]["J_Q"] for e in eps_n]))})
            # 4. actor (Stage 3 only)
            if mode == "ppo":
                ppo_update(actor, value, opt_a, opt_v, eps_n, np.full(len(eps_n), zk), ent=ent_k)
            if mode == "envpg":
                g, v = torch.as_tensor(grids), torch.as_tensor(vecs)
                zc = torch.full((len(g),), zk)
                with torch.no_grad():
                    q = critic(g, v, zc, zc)
                    adv = q - (actor.probs(g, v, zc) * q).sum(-1, keepdim=True)
                for _ in range(actor_steps):
                    p = actor.probs(g, v, zc)
                    loss_a = (p * (adv + beta * COST_SCALE * torch.log(p + 1e-12))).sum(-1).mean()
                    opt_a.zero_grad(); loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); opt_a.step()
            # 5. design step after warm-up (projected Adam)
            rec["design_step"] = k >= warmup and not fixed_design and (fd_step or not use_fd)
            if rec["design_step"]:
                if zeta_decay:
                    for gp in opt_z.param_groups:
                        gp["lr"] = lr_zeta * zeta_decay / (zeta_decay + k - warmup)
                    rec["lr_zeta"] = opt_z.param_groups[0]["lr"]
                if zeta_opt == "sgd":
                    alpha = opt_z.param_groups[0]["lr"] if zeta_decay else lr_zeta   # zeta_decay now also applies here
                    if step_decay:
                        alpha = lr_zeta / (1.0 + n_design / step_decay)
                    rec["alpha"] = alpha
                    n_design += 1
                    with torch.no_grad():
                        step = -alpha * grad
                        if step_clip:
                            step = float(np.clip(step, -step_clip, step_clip))
                        zeta.add_(step)
                        zeta.clamp_(lo, hi)
                opt_z.zero_grad()
                zeta.grad = torch.tensor([grad])
                if zeta_opt != "sgd":
                    opt_z.step()
                with torch.no_grad():
                    zeta.clamp_(lo, hi)
            rec["step"] = float(zeta.detach()) - zk
            hist.append(rec)
            print(f"[EnvPG {mode} S{stage} {scenario} start{delta_init:g} s{seed}] k {k:3d}  Delta {zk:6.3f}  grad {grad:+8.3f}"
                  f"  J {rec['train_J']:7.3f}  closs {rec['critic_loss']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
            (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    save_actor(actor, out_dir / "actor_final.pt")
    torch.save(critic.state_dict(), out_dir / "critic_final.pt")
    summary = convergence_summary(hist)
    if mode == "ppo":   # selection on validation seeds only (test seeds untouched)
        summary.update(best_val_J=best[0], best_k=best[1], best_delta=best[2])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    return summary


def convergence_summary(hist, window=10, tol_move=0.1):
    """Declared rule: Delta moved < tol_move s over the last `window` iterations AND the final
    finite-difference gradient's 95% CI contains 0 (or points outward at a bound)."""
    deltas = [h["delta"] for h in hist]
    moved = max(deltas[-window:]) - min(deltas[-window:]) if len(deltas) >= window else float("inf")
    fd = hist[-1].get("fd", {})
    lo, hi = C.DELTA_BOUNDS
    g, ci, d = fd.get("grad", np.nan), fd.get("ci_half", np.nan), deltas[-1]
    stationary = bool((abs(g) <= ci) or (d <= lo + 1e-6 and g > 0) or (d >= hi - 1e-6 and g < 0))
    grads = [h["grad"] for h in hist if "grad" in h and h.get("design_step", True)]
    return {"final_delta": d, "moved_last_window": moved, "fd_grad_final": g, "fd_ci_final": ci,
            "final_val_J": hist[-1].get("val_J"), "mean_abs_grad_last_window": float(np.mean(np.abs(grads[-window:]))) if grads else None,
            "converged": bool(moved < tol_move and stationary)}
