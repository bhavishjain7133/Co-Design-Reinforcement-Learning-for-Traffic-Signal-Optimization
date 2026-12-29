"""Single entry point for every experiment of the paper. Run from the repository folder.

Scenarios (Liang et al. 2019 demand): normal, rush, nrn (normal -> rush -> normal, 20 min each).
The commands behind the paper's results (README.md gives the full list with the values used):

    python run.py test                                         # environment tests
    python run.py p0                                           # saturation flow for Webster's formula
    python run.py baselines  --scenario nrn                    # fixed-time and Webster plans, test seeds
    python run.py stage1     --scenario nrn                    # starting policy (cloning, DAgger, PPO)
    python run.py oracle2    --scenario nrn --delta 8          # PPO at a fixed Delta: J*(Delta)
    python run.py codesign3  --scenario nrn --start 2          # co-design, EnvPG design gradient
    python run.py codesignfd2 --scenario nrn --start 2         # co-design, paired-FD gradient, decreasing step
    python run.py gradcheck2 --scenario nrn --delta 11         # EnvPG gradient vs FD, frozen policy
    python run.py soprofile  --scenario nrn --delta 11         # stop-line setback profile
    python run.py lanecheck  --scenario nrn --lanes 2 --scale 0.5   # lane-count study (also with
                                                               # stage1, oracle2, codesignfd2, final)
    python run.py final      --scenario nrn                    # held-out evaluation, 50 test seeds
    python run.py final      --scenario nrn --only codesignfd2 # evaluate one folder, keep the other rows
    python run.py paperfigs                                    # paper figures from saved results

Other commands (smoke, p1, check, oracle, profile, gradcheck, fdsplit, stage2, stage3, codesign,
codesign2, codesignfd (constant design step), sf, report) belong to earlier stages of the study.
Add --workers N to use N CPU cores (default 2).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["smoke", "test", "p0", "p1", "baselines", "stage1", "check", "gradcheck", "fdsplit", "oracle", "profile",
                                   "stage2", "stage3", "codesign", "codesign2", "codesign3", "codesignfd", "codesignfd2", "oracle2", "gradcheck2", "soprofile", "lanecheck", "paperfigs", "sf", "final", "report"])
    p.add_argument("--scenario", default="nrn")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--delta", type=float, default=5.0)
    p.add_argument("--start", type=float, default=5.0)
    p.add_argument("--fd-every", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--updates", type=int, default=None, help="max PPO updates (default 800)")
    p.add_argument("--iters", type=int, default=None, help="EnvPG iterations (default 60; gradcheck 15)")
    p.add_argument("--sigma", type=float, default=None, help="EnvPG design perturbation std (default 1)")
    p.add_argument("--M", type=int, default=None, help="EnvPG critic episodes per iteration (default 8)")
    p.add_argument("--critic", choices=["td", "mc"], default=None, help="EnvPG critic target (default td)")
    p.add_argument("--critic-steps", type=int, default=None, help="EnvPG critic steps per iteration (default 100)")
    p.add_argument("--lr-critic", type=float, default=None, help="EnvPG critic learning rate (default 1e-4)")
    p.add_argument("--window", type=int, default=None, help="EnvPG critic replay window in iterations (default 3)")
    p.add_argument("--polyak", type=float, default=None, help="EnvPG target-network Polyak rate (default 0.995)")
    p.add_argument("--critic-reset", action="store_true", help="EnvPG: fresh critic every iteration")
    p.add_argument("--test", action="store_true", help="soprofile: 50 test seeds and setbacks 0, 2, 4 m")
    p.add_argument("--lanes", type=int, choices=[1, 2, 3], default=None, help="lane-count study: lanes per approach")
    p.add_argument("--scale", type=float, default=None, help="lane-count study: demand scale (main study 0.7)")
    p.add_argument("--init", choices=["bc", "scratch"], default="bc", help="Stage-1 start: Webster-tracker cloning or random")
    p.add_argument("--only", default=None, help="final: evaluate only this run folder (e.g. codesignfd2) and update its rows")
    a = p.parse_args()

    if a.cmd == "smoke":
        os.environ["TSC_RUNS"] = "runs_smoke"           # must be set before tsc is imported
    elif a.lanes is not None or a.scale is not None:      # lane-count study: own network, demand and folder
        lanes, scale = a.lanes or 3, 0.7 if a.scale is None else a.scale
        os.environ["TSC_LANES"], os.environ["TSC_SCALE"] = str(lanes), repr(scale)
        os.environ["TSC_RUNS"] = f"runs_lanes/L{lanes}_x{scale:g}"
    if a.cmd == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")]))

    from tsc import config as C
    from tsc import pilots, final, report
    from tsc.ppo import train_ppo
    from tsc.envpg import run_envpg
    from tsc.sf import run_sf

    sc, w = a.scenario, a.workers
    s1 = C.RUNS / "stage1" / f"{sc}_s{a.seed}" / "actor_final.pt"
    tag = f"{sc}_start{a.start:g}_s{a.seed}"

    if a.cmd == "smoke":
        sc, tag = "nrn", "nrn_start8_s1"
        print("== smoke: unit tests"); subprocess.check_call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")])
        print("== smoke: stage 1"); train_ppo(sc, "uniform", 1, C.RUNS / "stage1" / "nrn_s1", updates=2, min_updates=2,
                                             episodes=2, val_every=1, n_val=2, workers=w)
        s1 = C.RUNS / "stage1" / "nrn_s1" / "actor_final.pt"
        print("== smoke: oracle"); train_ppo(sc, 5.0, 1, C.RUNS / "oracle" / "nrn_d5_s1", updates=1, min_updates=1,
                                            episodes=2, val_every=1, n_val=2, workers=w)
        for st in (2, 3):
            print(f"== smoke: stage {st}")
            run_envpg(sc, st, 8.0, 1, C.RUNS / f"stage{st}" / tag, s1, iters=3, warmup=1, M=2, N=2, critic_steps=5,
                      val_every=1, n_val=2, fd_every=2, n_fd=2, workers=w)
        print("== smoke: SF"); run_sf(sc, 8.0, 1, C.RUNS / "sf" / tag, s1, iters=2, episodes=2, val_every=1, n_val=2,
                                     n_fd=2, workers=w)
        print("== smoke: profile"); final.profile_run(sc, 1, w, n_seeds=2)
        print("== smoke: final"); final.final_eval(sc, w, n_test=2)
        print("== smoke: report"); report.all_outputs()
        print("\nSMOKE TEST PASSED. Outputs in", C.RUNS)
    elif a.cmd == "p0":
        pilots.p0(w)
    elif a.cmd == "p1":
        pilots.p1(w)
    elif a.cmd == "baselines":
        pilots.baselines(sc, w)
    elif a.cmd == "stage1":
        train_ppo(sc, "uniform", a.seed, C.RUNS / "stage1" / f"{sc}_s{a.seed}", workers=w, init=a.init, **({} if a.updates is None else {"updates": a.updates}))
    elif a.cmd == "gradcheck":
        # EnvPG gradient at a FIXED design (no design steps) vs finite differences (paper Fig. 2c)
        it = a.iters or 15
        kw = {k: v for k, v in (("sigma", a.sigma), ("M", a.M), ("critic_target", a.critic)) if v is not None}
        out = C.RUNS / "gradcheck" / (f"{sc}_d{a.start:g}_sig{kw.get('sigma', 1.0):g}_M{kw.get('M', 8)}"
                                      f"{'_mc' if a.critic == 'mc' else ''}_s{a.seed}")
        run_envpg(sc, 2, a.start, a.seed, out, s1, iters=it, warmup=it + 1, fd_every=it, workers=w, **kw)
    elif a.cmd == "paperfigs":
        # paper figures from the saved results (no simulation): manuscript/figures/paper_fig1..5
        from tsc import paperfigs
        paperfigs.make_all()
    elif a.cmd == "lanecheck":
        # capacity check of a lane layout: Webster flow ratios per demand period, then the baselines on test seeds
        import numpy as np
        from tsc.controllers import flow_ratios, webster_greens
        from tsc.demand import LANES
        from tsc.env import N_PHASES
        prof = C.profile(sc)
        print(f"lanes {LANES}, demand scale {C.DEMAND_SCALE:g}, scenario {sc}, {N_PHASES} phases")
        t0 = 0.0
        for dur, _ in prof.periods:
            y = flow_ratios(prof, t0)
            cyc, g, X = webster_greens(y)
            print(f"  period {t0:6.0f}-{t0 + dur:6.0f} s: y = {np.round(y, 3)}  Y = {y.sum():.3f}  Webster C0 = {cyc:.0f} s"
                  f"  greens = {np.round(g, 1)}")
            t0 += dur
        pilots.baselines(sc, w)
    elif a.cmd == "soprofile":
        # J_Q vs a uniform stop-line setback d (all four approaches), policy = oracle2 policy trained at --delta,
        # 20 validation seeds, paired (same traffic and policy streams at every d)
        import json
        import numpy as np
        from tsc.fd import ci_half
        from tsc.network import ensure_network
        from tsc.rollout import evaluate, make_pool
        pol = C.RUNS / "oracle2" / f"{sc}_d{a.delta:g}_s{a.seed}" / "actor_final.pt"
        grid = [0.0, 2.0, 4.0] if a.test else [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        for d in grid:
            ensure_network(d)                  # build every network once, before the workers start
        seeds = C.TEST_SEEDS[:50] if a.test else C.VAL_SEEDS[:20]
        with make_pool(sc, w) as pool:
            J = {d: evaluate(pool, str(pol), a.delta, seeds, setback=d) for d in grid}
        res = {"scenario": sc, "delta": a.delta, "policy": str(pol), "seeds": list(seeds), "grid": grid,
               "mean": [float(J[d].mean()) for d in grid], "per_seed": {str(d): J[d].tolist() for d in grid},
               "diff_vs_0": [float((J[d] - J[0.0]).mean()) for d in grid],
               "diff_ci": [float(ci_half(J[d] - J[0.0])) if d > 0 else 0.0 for d in grid]}
        out = C.RUNS / "soprofile"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{sc}_d{a.delta:g}_s{a.seed}{'_test' if a.test else ''}.json").write_text(json.dumps(res, indent=1))
        print(f"\nStop-line setback profile: {sc}, Delta = {a.delta:g}, oracle2 policy, "
              f"{'50 test' if a.test else '20 validation'} seeds")
        for d, m, df, ci in zip(grid, res["mean"], res["diff_vs_0"], res["diff_ci"]):
            print(f"  setback {d:5.1f} m   J_Q {m:7.2f}   change vs 0 m {df:+6.2f} +- {ci:.2f}")
    elif a.cmd == "gradcheck2":
        # EnvPG gradient at a FIXED Delta with the converged oracle2 policy (policy and design both frozen) vs FD:
        # separates the bias of the estimator itself from the bias caused by a policy that moves under the critic
        it = a.iters or 30
        cs = a.critic_steps or 100
        pol = C.RUNS / "oracle2" / f"{sc}_d{a.delta:g}_s{a.seed}" / "actor_final.pt"
        kw = {k: v for k, v in (("sigma", a.sigma), ("M", a.M), ("critic_target", a.critic), ("lr_critic", a.lr_critic),
                                ("window", a.window), ("polyak", a.polyak), ("critic_reset", a.critic_reset or None)) if v is not None}
        extra = "".join(f"_{n}{kw[k]:g}" for k, n in (("lr_critic", "lr"), ("window", "w"), ("polyak", "pk")) if k in kw)
        out = C.RUNS / "gradcheck2" / (f"{sc}_d{a.delta:g}_sig{kw.get('sigma', 1.0):g}_M{kw.get('M', 8)}_cs{cs}{extra}"
                                       f"{'_mc' if a.critic == 'mc' else ''}{'_reset' if a.critic_reset else ''}_s{a.seed}")
        run_envpg(sc, 2, a.delta, a.seed, out, pol, iters=it, warmup=it + 1, fd_every=it, workers=w, critic_steps=cs, **kw)
    elif a.cmd == "fdsplit":
        import json
        from tsc.fd import fd_split
        from tsc.rollout import make_pool
        with make_pool(sc, w) as pool:
            r = fd_split(pool, str(s1), a.start, 1.0)
        out = C.RUNS / "fdsplit"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{sc}_d{a.start:g}_s{a.seed}.json").write_text(json.dumps(r, indent=1))
        print(f"FD split at Delta = {a.start:g}: " + "  ".join(f"{k} {r[k]['grad']:+.3f} +- {r[k]['ci_half']:.3f}"
                                                         for k in ("total", "env_only", "policy_only")))
    elif a.cmd == "check":
        final.check_stage1(sc, a.seed, w)
    elif a.cmd == "oracle":
        train_ppo(sc, a.delta, a.seed, C.RUNS / "oracle" / f"{sc}_d{a.delta:g}_s{a.seed}", workers=w, init=a.init, **({} if a.updates is None else {"updates": a.updates}))
    elif a.cmd == "profile":
        final.profile_run(sc, a.seed, w)
    elif a.cmd == "codesign":
        # PPO updates the policy while EnvPG updates Delta, in every iteration; same seeds for every start
        run_envpg(sc, 2, a.start, a.seed, C.RUNS / "codesign" / tag, s1, iters=a.iters or 80,
                  fd_every=a.fd_every or 20, workers=w, policy="ppo", zeta_decay=20.0, N=8)
    elif a.cmd == "codesign2":
        # as in the EnvPG paper: plain gradient step on Delta (no forced decay), entropy-regularised objective
        run_envpg(sc, 2, a.start, a.seed, C.RUNS / "codesign2" / tag, s1, iters=a.iters or 120,
                  fd_every=a.fd_every or 20, workers=w, policy="ppo", N=8, zeta_opt="sgd", lr_zeta=0.05,
                  step_clip=0.5, entropy_reg=True, ppo_ent=0.05, beta0=0.05, beta_anneal=0.98)
    elif a.cmd in ("codesignfd", "codesignfd2"):
        # as codesign3 (same PPO learner, seeds, budget), but the design step uses the paired finite-difference
        # gradient of the current policy (20 fresh traffic seeds, every 5 iterations) instead of the EnvPG critic.
        # codesignfd2: the same with a decreasing design step 0.5 / (1 + j/2), j = design steps taken (paper)
        run_envpg(sc, 2, a.start, a.seed, C.RUNS / a.cmd / tag, s1, iters=a.iters or 120, fd_every=0,
                  workers=w, policy="ppo", N=8, zeta_opt="sgd", lr_zeta=0.5, step_clip=1.0, entropy_reg=True,
                  ppo_ent=0.05, beta0=0.05, beta_anneal=0.98, actor_anneal=True, ent_anneal=True,
                  design_grad="fd", fd_design_every=5, step_decay=2.0 if a.cmd == "codesignfd2" else None)
    elif a.cmd in ("codesign3", "oracle2"):
        # codesign3: as codesign2, with the policy step and entropy annealed so that the policy iterate settles.
        # oracle2:   the same learner, budget and seeds at a fixed Delta (no design step): J*(Delta).
        fixed = a.cmd == "oracle2"
        out = C.RUNS / a.cmd / (f"{sc}_d{a.delta:g}_s{a.seed}" if fixed else tag)
        run_envpg(sc, 2, a.delta if fixed else a.start, a.seed, out, s1, iters=a.iters or 120,
                  fd_every=0 if fixed else (a.fd_every or 20), workers=w, policy="ppo", N=8, zeta_opt="sgd",
                  lr_zeta=0.05, step_clip=0.5, entropy_reg=True, ppo_ent=0.05, beta0=0.05, beta_anneal=0.98,
                  fixed_design=fixed, actor_anneal=True, ent_anneal=True)
    elif a.cmd in ("stage2", "stage3"):
        kw = {k: v for k, v in (("sigma", a.sigma), ("M", a.M), ("iters", a.iters), ("critic_target", a.critic))
              if v is not None}
        run_envpg(sc, int(a.cmd[-1]), a.start, a.seed, C.RUNS / a.cmd / tag, s1, fd_every=a.fd_every, workers=w, **kw)
    elif a.cmd == "sf":
        run_sf(sc, a.start, a.seed, C.RUNS / "sf" / tag, s1, workers=w)
    elif a.cmd == "final":
        final.final_eval(sc, w, only=a.only)
    elif a.cmd == "report":
        report.all_outputs()


if __name__ == "__main__":
    main()
