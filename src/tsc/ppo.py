"""Stage 1 (and the oracle): PPO for the signal policy.   [Manuscript Sec. IV-B]

Minimises J_Q (reward = -cost), gamma = 1, GAE(lambda), clipped surrogate.
delta_mode = a number  -> design fixed at that Delta (oracle runs, one per Delta).
delta_mode = "uniform" -> Delta ~ U[1, 15] in each episode (design-conditioned policy pi(a|s,zeta),
                          needed so that Stage 2 can move the design under a frozen policy);
                          validated on the grid VAL_DELTAS (the policy must be good for every Delta).
Convergence rule: at least `min_updates` updates, and the last 5 validation means (paired seeds,
every `val_every` updates) lie within 2 % of each other.  (A pilot with 3 means at Delta_0 only
stopped at update 170 while the training cost was still falling, so the rule was tightened.)
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .models import Actor, ValueNet
from .rollout import dagger_episode, evaluate, make_pool, policy_episode, save_actor, tracker_episode

COST_SCALE = 0.1


def gae(cost, values, lam):
    r = -cost * COST_SCALE
    adv, last = np.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        v_next = values[t + 1] if t + 1 < len(r) else 0.0
        last = r[t] + v_next - values[t] + lam * last
        adv[t] = last
    return adv, adv + values[: len(r)]


def ppo_update(actor, value, opt_a, opt_v, eps, deltas, epochs=4, minibatch=64, clip=0.2, lam=0.95, ent=0.01,
               train_actor=True):
    """One PPO update from a batch of episodes; deltas[i] is the design used in episode i.
    train_actor=False trains only the value net (critic warm-up after the behaviour-cloning start)."""
    Gs, Vs, Zs, A, LP, ADV, RET = [], [], [], [], [], [], []
    for ep, d in zip(eps, deltas):
        g = torch.from_numpy(ep["grid"][:-1]); v = torch.from_numpy(ep["vec"][:-1])
        z = torch.full((len(g),), float(d))
        with torch.no_grad():
            val = value(g, v, z).numpy()
        adv, ret = gae(ep["cost"], val, lam)
        Gs.append(g); Vs.append(v); Zs.append(z); A.append(torch.from_numpy(ep["act"]))
        LP.append(torch.from_numpy(ep["logp"]).float())
        ADV.append(torch.from_numpy(adv).float()); RET.append(torch.from_numpy(ret).float())
    g, v, z, a, lp, adv, ret = map(torch.cat, (Gs, Vs, Zs, A, LP, ADV, RET))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        for idx in torch.randperm(len(a)).split(minibatch):
            if train_actor:
                dist = torch.distributions.Categorical(logits=actor(g[idx], v[idx], z[idx]))
                ratio = torch.exp(dist.log_prob(a[idx]) - lp[idx])
                surr = torch.min(ratio * adv[idx], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[idx])
                loss = -surr.mean() - ent * dist.entropy().mean()
                opt_a.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); opt_a.step()
            lv = F.mse_loss(value(g[idx], v[idx], z[idx]), ret[idx])
            opt_v.zero_grad(); lv.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5); opt_v.step()


def converged(vals, window=5, tol=0.02):
    if len(vals) < window:
        return False
    v = np.array(vals[-window:])
    return bool((v.max() - v.min()) / v.mean() <= tol)


def bc_pretrain(actor, pool, delta_mode, seed, out_dir: Path, n_eps=160, dagger_rounds=3, dagger_eps=80,
                epochs=None, lr=1e-3, batch=128):
    """Warm start: imitate the Webster tracker (same action set), then DAgger rounds.
    Why: from a random start PPO explores large Delta steps that drive greens to 0 (phase skipped,
    queues explode), learns to only increase greens, and its entropy collapses (pilot runs).
    Plain cloning (v1) reached only ~80 % accuracy and its mistakes compound along an episode, so
    each DAgger round lets the cloned policy drive, labels the states it visits with the tracker's
    action, adds them to the data set and refits (Ross et al., 2011)."""
    lo, hi = C.DELTA_BOUNDS
    rng = np.random.default_rng(50_000 + seed)
    nxt = [5_000_000 + 10_000 * seed]

    def tasks(n, extra=None):
        ds = rng.uniform(lo, hi, n) if delta_mode == "uniform" else np.full(n, float(delta_mode))
        out = [{"delta": float(d), "traffic_seed": nxt[0] + i, **(extra or {})} for i, d in enumerate(ds)]
        nxt[0] += n
        return out

    def stack(eps):
        return (torch.from_numpy(np.concatenate([e["grid"] for e in eps]).astype(np.float16)),
                torch.from_numpy(np.concatenate([e["vec"] for e in eps])),
                torch.from_numpy(np.concatenate([np.full(len(e["act"]), e["delta"], np.float32) for e in eps])),
                torch.from_numpy(np.concatenate([e["act"] for e in eps])).long())

    def acc(d):
        with torch.no_grad():
            hits = [(actor(d[0][i].float(), d[1][i], d[2][i]).argmax(-1) == d[3][i]).float().sum()
                    for i in torch.arange(len(d[3])).split(512)]
        return float(sum(hits) / len(d[3]))

    epochs = epochs or (200 if C.NET == "mlp" else 40)
    demo = pool.map(tracker_episode, tasks(n_eps))
    hold, train = stack(demo[-16:]), demo[:-16]
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    rounds = []
    for r in range(dagger_rounds + 1):
        row = {"round": r}
        if r > 0:
            path = save_actor(actor, out_dir / "actor_bc.pt")
            new = pool.map(dagger_episode, tasks(dagger_eps, {"actor_path": path}))
            row["policy_J_before_refit"] = float(np.mean([e["metrics"]["J_Q"] for e in new]))
            train += new
        tr = stack(train)
        for _ in range(epochs):
            for idx in torch.randperm(len(tr[3]), generator=gen).split(batch):
                loss = F.cross_entropy(actor(tr[0][idx].float(), tr[1][idx], tr[2][idx]), tr[3][idx])
                opt.zero_grad(); loss.backward(); opt.step()
        row.update(samples=int(len(tr[3])), train_acc=acc(tr), holdout_acc=acc(hold))
        rounds.append(row)
        print(f"[BC/DAgger] {row}", flush=True)
    save_actor(actor, out_dir / "actor_bc.pt")
    return {"bc_rounds": rounds, "tracker_J_mean": float(np.mean([e["metrics"]["J_Q"] for e in demo]))}


def train_ppo(scenario, delta_mode, seed, out_dir: Path, updates=800, min_updates=300, episodes=8,
              epochs=4, minibatch=64, lr_actor=1e-4, lr_value=1e-4, clip=0.2, lam=0.95, ent=0.01,
              val_every=10, n_val=10, workers=2, init="bc", critic_warmup=20, lr_actor_ft=3e-5):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(scenario=scenario, delta_mode=delta_mode, seed=seed, updates=updates, min_updates=min_updates,
               episodes=episodes, epochs=epochs, minibatch=minibatch, lr_actor=lr_actor, lr_value=lr_value,
               clip=clip, lam=lam, ent=ent, init=init, critic_warmup=critic_warmup if init == "bc" else 0,
               lr_actor_finetune=lr_actor_ft if init == "bc" else None, val_every=val_every, n_val=n_val, val_deltas=list(C.VAL_DELTAS) if delta_mode == "uniform" else [float(delta_mode)], sat_flow=C.saturation_flows(), net=C.NET)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, value = Actor(), ValueNet()
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    opt_v = torch.optim.Adam(value.parameters(), lr=lr_value)
    if delta_mode == "uniform":
        val_plan = [(d, C.VAL_SEEDS[:max(1, n_val // 2)]) for d in C.VAL_DELTAS]
    else:
        val_plan = [(float(delta_mode), C.VAL_SEEDS[:n_val])]
    hist, val_means, t0 = [], [], time.time()
    cur = out_dir / "actor_current.pt"
    warm, best = 0, [np.inf, -1]
    with make_pool(scenario, workers) as pool:
        if init == "bc":
            cfg.update(bc_pretrain(actor, pool, delta_mode, seed, out_dir))
            (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
            for gp in opt_a.param_groups:
                gp["lr"] = lr_actor_ft
            warm = critic_warmup
        for u in range(updates + 1):
            path = save_actor(actor, cur)
            if u % val_every == 0:
                parts = [evaluate(pool, path, d, sd) for d, sd in val_plan]
                jv = np.concatenate(parts)
                val_means.append(float(jv.mean()))
                if jv.mean() < best[0]:
                    best[:] = [float(jv.mean()), u]
                    save_actor(actor, out_dir / "actor_best.pt")
                save_actor(actor, out_dir / f"actor_u{u:04d}.pt")
                ok = converged(val_means) and u >= min_updates
                hist.append({"update": u, "episodes": u * episodes, "val_J": float(jv.mean()),
                             "val_sd": float(jv.std(ddof=1)), "val_per_seed": jv.tolist(),
                             "val_by_delta": {str(d): float(p.mean()) for (d, _), p in zip(val_plan, parts)},
                             "converged": ok, "wall_s": time.time() - t0})
                by_d = "  ".join(f"D{d:g}:{p.mean():.1f}" for (d, _), p in zip(val_plan, parts)) if len(parts) > 1 else ""
                print(f"[PPO {scenario} {delta_mode} s{seed}] update {u:4d}  val J_Q {jv.mean():7.3f}  {by_d}"
                      f"  converged={ok}  ({time.time() - t0:.0f} s)", flush=True)
                (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
                if ok or u == updates:
                    break
            lo, hi = C.DELTA_BOUNDS
            deltas = rng.uniform(lo, hi, episodes) if delta_mode == "uniform" else np.full(episodes, float(delta_mode))
            base = C.TRAIN_SEED0 + 100_000 * seed + u * episodes
            eps = pool.map(policy_episode, [{"actor_path": path, "delta": float(deltas[i]),
                                             "traffic_seed": base + i, "policy_seed": 900_000 + base + i}
                                            for i in range(episodes)])
            ppo_update(actor, value, opt_a, opt_v, eps, deltas, epochs, minibatch, clip, lam, ent, train_actor=u >= warm)
            hist[-1].setdefault("train_J", []).append(float(np.mean([e["metrics"]["J_Q"] for e in eps])))
    # Stage-1 policy = best validation checkpoint (validation seeds only; test seeds untouched)
    save_actor(actor, out_dir / "actor_last.pt")
    shutil.copyfile(out_dir / "actor_best.pt", out_dir / "actor_final.pt")
    torch.save(value.state_dict(), out_dir / "value_final.pt")
    cfg.update(best_update=best[1], best_val_J=best[0])
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[PPO {scenario} {delta_mode} s{seed}] Stage-1 policy = update {best[1]} (val J_Q {best[0]:.3f})", flush=True)
    return hist
