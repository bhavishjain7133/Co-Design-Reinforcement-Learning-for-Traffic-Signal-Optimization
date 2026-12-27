"""All manuscript figures (PDF) and tables (LaTeX), built only from files in runs/.
Outputs whose runs do not exist yet are not drawn; they are listed once at the end with the command that makes them.
Figures mirror EnvPG v3 Fig. 2: (a) design trajectories, (b) J vs iteration,
(c) estimated vs reference gradient, (d) gradient norm vs iteration.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .fd import ci_half

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "figure.dpi": 150})
W1, W2 = 3.5, 7.16      # IEEE single / double column width (inches)


def _save(fig, name):
    for ext in ("pdf", "png"):                       # one sub-folder per format
        (C.FIG_DIR / ext).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "pdf" / f"{name}.pdf")
    fig.savefig(C.FIG_DIR / "png" / f"{name}.png", dpi=200)
    plt.close(fig)
    print("figure:", C.FIG_DIR / "pdf" / f"{name}.pdf")


def _table(name, body: str):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    (C.TAB_DIR / f"{name}.tex").write_text(body)
    print("table: ", C.TAB_DIR / f"{name}.tex")


_PENDING: dict = {}


def _skip(what: str, cmd: str):
    """Record an output that cannot be drawn yet (its runs do not exist)."""
    _PENDING.setdefault(what, cmd)


def _hist(d: Path):
    f = d / "history.json"
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------- P0, P1
def fig_p0():
    f = C.RUNS / "P0" / "capacity_check.csv"
    if not f.exists():
        return _skip("P0 capacity figure and tables", "python run.py p0")
    df, cal = pd.read_csv(f), json.loads((C.RUNS / "P0" / "calibration.json").read_text())
    sw = df[df.scenario == C.MAIN_SCENARIO]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for plan, g in sw.groupby("plan"):
        s = g.groupby("scale")
        ax[0].errorbar(s["J_Q"].mean().index, s["J_Q"].mean(), yerr=s["J_Q"].agg(ci_half), marker="o", ms=3,
                       capsize=2, label=plan)
        ax[1].plot(s["pending_end"].mean().index, s["pending_end"].mean(), marker="o", ms=3, label=plan)
    for a in ax:
        a.axvline(C.DEMAND_SCALE, ls="--", c="grey", lw=0.8)
        a.set_xlabel("demand / Liang et al. demand")
    ax[0].set_ylabel(r"$J_Q$ (veh)"); ax[1].set_ylabel("pending at $t=H$ (veh)"); ax[0].legend()
    _save(fig, "fig_p0_capacity")
    sat = cal["sat_flow_vph"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Scenario, period & $Y$ & $C_0$ (s) & $X$ & greens (s) \\",
             r"\midrule"]
    for r in cal["webster_liang_demand"]:
        lines.append(rf"{r['scenario']}, {r['period']} & {r['Y']:.3f} & {r['cycle_s']:.1f} & {r['X']:.3f} & "
                     + ", ".join(f"{x:.1f}" for x in r["greens_s"]) + r" \\")
    lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{Saturation flow (veh/h): lane 0 {sat['lane0']:.0f}, "
              rf"lane 1 {sat['lane1']:.0f}, lane 2 {sat['lane2']:.0f}}} \\", r"\bottomrule", r"\end{tabular}"]
    _table("tab_calibration", "\n".join(lines))
    base = df[df.scale == C.DEMAND_SCALE].groupby(["scenario", "plan"])[["J_Q", "pending_end"]].mean()
    lines = [r"\begin{tabular}{llrr}", r"\toprule", r"Scenario & Plan & $J_Q$ (veh) & pending at $H$ \\", r"\midrule"]
    lines += [rf"{sc} & {pl.replace('_', ' ')} & {v.J_Q:.2f} & {v.pending_end:.1f} \\" for (sc, pl), v in base.iterrows()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    _table("tab_p0_baselines", "\n".join(lines))


def fig_p1():
    f = C.RUNS / "P1" / "results.csv"
    if not f.exists():
        return _skip("P1 Delta pilot figure", "python run.py p1")
    df = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for sc, g in df.groupby("scenario"):
        piv = g.pivot(index="seed", columns="delta", values="J_Q")
        best = piv.mean().idxmin()
        ax.errorbar(piv.columns, piv.mean(), yerr=[ci_half(piv[d] - piv[best]) if d != best else 0 for d in piv.columns],
                    marker="o", ms=3, capsize=2, label=sc)
    ax.set_xlabel(r"green increment $\Delta$ (s)"); ax.set_ylabel(r"$J_Q$ (veh)"); ax.legend()
    _save(fig, "fig_p1_delta_pilot")


# ---------------------------------------------------------------- Stage 1
def fig_stage1(scenario=C.MAIN_SCENARIO):
    runs = sorted((C.RUNS / "stage1").glob(f"{scenario}_s*"))
    if not runs:
        return _skip(f"Stage 1 curve ({scenario})", f"python run.py stage1 --scenario {scenario} --seed 1")
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for d in runs:
        h = _hist(d)
        ax.errorbar([r["episodes"] for r in h], [r["val_J"] for r in h],
                    yerr=[1.96 * r["val_sd"] / np.sqrt(len(r["val_per_seed"])) for r in h], ms=2, marker="o",
                    capsize=1.5, label=d.name.split("_")[-1])
    b = C.RUNS / "baselines" / f"{scenario}.csv"
    if b.exists():
        bl = pd.read_csv(b).groupby("method")["J_Q"].mean()
        for m, ls in (("webster_tod", "--"), ("fixed30", ":")):
            ax.axhline(bl[m], ls=ls, c="k", lw=0.8, label=m.replace("_", " "))
    ax.set_xlabel("training episodes"); ax.set_ylabel(r"validation $J_Q$ (veh)"); ax.legend()
    _save(fig, f"fig_stage1_{scenario}")


# ---------------------------------------------------------------- Stage 2 / 3 (paper Fig. 2 layout)
def fig_envpg(stage: str, scenario=C.MAIN_SCENARIO):
    runs = sorted((C.RUNS / stage).glob(f"{scenario}_start*_s*"))
    runs = [d for d in runs if _hist(d)]
    if not runs:
        return _skip(f"{stage} figure ({scenario})", f"python run.py {stage} --scenario {scenario}")
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.0))
    agree, rows = [], []
    for d in runs:
        h = _hist(d)
        lab = d.name.replace(f"{scenario}_", "")
        k = [r["k"] for r in h]
        ax[0].plot(k, [r["delta"] for r in h], lw=1, label=lab)
        kv = [r["k"] for r in h if "val_J" in r]
        ax[1].plot(kv, [r["val_J"] for r in h if "val_J" in r], lw=1, marker="o", ms=2)
        g = np.array([r.get("grad", np.nan) for r in h])
        ma = pd.Series(np.abs(g)).rolling(10, min_periods=1).mean()
        ax[3].plot(k, ma, lw=1)
        for r in h:
            if "fd" in r and "grad" in r:
                ax[2].errorbar(r["fd"]["grad"], r["grad"], xerr=r["fd"]["ci_half"], fmt="o", ms=2.5, capsize=1.5, c="C0")
                agree.append(np.sign(r["fd"]["grad"]) == np.sign(r["grad"]))
                rows.append((lab, r["k"], r["delta"], r["grad"], r["fd"]["grad"], r["fd"]["ci_half"]))
    lims = ax[2].get_xlim()
    ax[2].plot(lims, lims, "k--", lw=0.6); ax[2].axhline(0, c="grey", lw=0.5); ax[2].axvline(0, c="grey", lw=0.5)
    ax[0].set(xlabel="iteration $k$", ylabel=r"$\Delta_k$ (s)", title="(a) design")
    ax[1].set(xlabel="iteration $k$", ylabel=r"validation $J_Q$ (veh)", title=r"(b) $J(\theta_k,\Delta_k)$")
    ax[2].set(xlabel="FD gradient (veh/s)", ylabel="EnvPG gradient (veh/s)",
              title=f"(c) sign agreement {np.mean(agree):.0%}" if agree else "(c) gradient check")
    ax[3].set(xlabel="iteration $k$", ylabel=r"$|\hat g_k|$ (10-it. mean)", title="(d) gradient norm")
    ax[0].legend(fontsize=5, ncol=2)
    _save(fig, f"fig_{stage}_{scenario}")
    if rows:
        lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Run & $k$ & $\Delta_k$ (s) & EnvPG $\hat g$ & FD $g$ $\pm$ 95\% CI \\", r"\midrule"]
        lines += [rf"{a.replace('_', ' ')} & {k} & {dl:.2f} & {g:+.3f} & {f:+.3f} $\pm$ {c:.3f} \\" for a, k, dl, g, f, c in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
        _table(f"tab_gradcheck_{stage}_{scenario}", "\n".join(lines))
    conv = [r"\begin{tabular}{lrrrc}", r"\toprule",
            r"Run & final $\Delta$ (s) & move, last 10 it. & FD $g$ $\pm$ CI & converged \\", r"\midrule"]
    for d in runs:
        s = d / "summary.json"
        if s.exists():
            v = json.loads(s.read_text())
            conv.append(rf"{d.name.replace(scenario + '_', '').replace('_', ' ')} & {v['final_delta']:.2f} & "
                        rf"{v['moved_last_window']:.3f} & {v['fd_grad_final']:+.3f} $\pm$ {v['fd_ci_final']:.3f} & "
                        rf"{'yes' if v['converged'] else 'no'} \\")
    conv += [r"\bottomrule", r"\end{tabular}"]
    _table(f"tab_convergence_{stage}_{scenario}", "\n".join(conv))


# ---------------------------------------------------------------- landscape
def fig_landscape(scenario=C.MAIN_SCENARIO):
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    pf = C.RUNS / "profile" / f"{scenario}_s1.json"
    if pf.exists():
        p = json.loads(pf.read_text())
        ax.errorbar(p["grid"], p["mean"], yerr=[ci_half(p["per_seed"][str(float(d))]) for d in p["grid"]],
                    marker="s", ms=2.5, capsize=1.5, label=r"frozen $\theta_1$: $J(\theta_1,\Delta)$")
    fin = C.RUNS / "final" / f"{scenario}.csv"
    if fin.exists():
        df = pd.read_csv(fin)
        o = df[df.method == "oracle"].groupby("delta")["J_Q"]
        if len(o):
            ax.errorbar(o.mean().index, o.mean(), yerr=o.agg(ci_half), marker="o", ms=3, capsize=1.5,
                        label=r"oracle $J^*(\Delta)$ (PPO per $\Delta$)")
        for m, lab, mk in (("oracle2_last", r"oracle $J^*(\Delta)$, same learner (last)", "D"),):
            o = df[df.method == m].groupby("delta")["J_Q"]
            if len(o):
                ax.errorbar(o.mean().index, o.mean(), yerr=o.agg(ci_half), marker=mk, ms=3, capsize=1.5, label=lab)
        for m, mk, col, lab in (("codesign3_last", "*", "crimson", "PPO + EnvPG final (6 starts)"),
                                ("codesignfd_last", "P", "navy", "PPO + FD final (6 starts)")):
            s = df[df.method == m].groupby(["start", "seed"]).agg(delta=("delta", "first"), J=("J_Q", "mean"))
            if len(s):
                ax.scatter(s["delta"], s["J"], marker=mk, s=40, color=col, zorder=6, label=lab)
        for m, mk in (("stage2", "v"), ("stage3", "^"), ("sf", "x")):
            s = df[df.method == m].groupby(["start", "seed"]).agg(delta=("delta", "first"), J=("J_Q", "mean"))
            if len(s):
                ax.scatter(s["delta"], s["J"], marker=mk, s=14, zorder=5, label=m)
    if not ax.get_legend_handles_labels()[0]:
        plt.close(fig)
        return _skip(f"landscape ({scenario})", f"python run.py profile --scenario {scenario}  and  python run.py final --scenario {scenario}")
    ax.set_xlabel(r"$\Delta$ (s)"); ax.set_ylabel(r"test / validation $J_Q$ (veh)"); ax.legend(fontsize=6)
    _save(fig, f"fig_landscape_{scenario}")


# ---------------------------------------------------------------- final table (paper Table I)
def _oracle_val(scenario, folder="oracle"):
    """Oracle J*(Delta): the policy trained at each fixed Delta; best validation J of each run (same validation seeds)."""
    out = {}
    for d in (C.RUNS / folder).glob(f"{scenario}_d*_s1"):
        f = d / ("summary.json" if folder == "oracle2" else "config.json")
        if f.exists():
            c = json.loads(f.read_text())
            if "best_val_J" in c:
                out[float(d.name.split("_d")[1].split("_s")[0])] = float(c["best_val_J"])
    return dict(sorted(out.items()))


def fig_codesign(scenario=C.MAIN_SCENARIO, folder="codesign"):
    """PPO (policy) + EnvPG (Delta) together: (a) Delta_k, (b) |Delta step|, (c) validation J, (d) FD gradient."""
    runs = [d for d in sorted((C.RUNS / folder).glob(f"{scenario}_start*_s*"), key=lambda d: float(d.name.split("start")[1].split("_")[0]))
            if (d / "summary.json").exists()]
    if not runs:
        return _skip(f"{folder} figure ({scenario})", f"python run.py {folder} --scenario {scenario} --start 2")
    cols = plt.cm.viridis(np.linspace(0, 0.88, len(runs)))
    fig, ax = plt.subplots(2, 2, figsize=(W2, 5.2))
    rows = []
    for d, cc in zip(runs, cols):
        h, sm = _hist(d), json.loads((d / "summary.json").read_text())
        st = d.name.split("start")[1].split("_")[0]
        dl = [r["delta"] for r in h]
        ax[0, 0].plot(range(len(dl)), dl, color=cc, lw=1.3, label=f"start {st}")
        ds = [r for r in h if "step" in r and r["k"] >= 10 and r.get("design_step", True)]
        ax[0, 1].plot([r["k"] for r in ds], [abs(r["step"]) + 1e-4 for r in ds], color=cc, lw=0.9)
        v = [(r["k"], r["val_J"]) for r in h if "val_J" in r]
        ax[1, 0].plot(*zip(*v), "-o", ms=2.5, color=cc, lw=1.0)
        f = [(r["k"], r["fd"]["grad"], r["fd"]["ci_half"]) for r in h if "fd" in r]
        i = list(runs).index(d)
        ax[1, 1].errorbar([x + (i - len(runs) / 2) * 1.3 for x, _, _ in f], [g for _, g, _ in f], yerr=[c for _, _, c in f],
                          fmt="o", ms=3, color=cc, capsize=1.5, lw=0.9)
        last = [abs(r["step"]) for r in h if "step" in r and r.get("design_step", True)][-10:]
        rows.append((st, dl[-1], float(np.mean(last)), sm["fd_grad_final"], sm["fd_ci_final"], v[0][1], v[-1][1],
                     sm["best_delta"], sm["best_val_J"]))
    w = 10
    kk = np.arange(w, max(len(_hist(d)) for d in runs))
    if folder == "codesign":
        ax[0, 1].plot(kk, 0.25 * 20 / (20 + kk - w), "k--", lw=1.0, label=r"step-size limit $\eta_k$")
    orc = _oracle_val(scenario, "oracle2" if folder in ("codesign3", "codesignfd") else "oracle")
    if orc:
        dstar = min(orc, key=orc.get)
        ax[0, 0].axhline(dstar, ls=":", color="k", lw=0.8)
        ax[1, 0].axhline(orc[dstar], ls=":", color="k", lw=0.8, label=rf"oracle $J^*$ ($\Delta$={dstar:g})")
        ax[1, 0].legend(fontsize=6)
    ax[0, 0].axvspan(0, w, color="0.92", lw=0)
    ax[0, 0].set(xlabel="iteration $k$", ylabel=r"design $\Delta_k$ (s)", title="(a) design")
    ax[0, 0].legend(fontsize=6, ncol=2)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_ylim(1e-4, 0.6)
    if folder == "codesign":
        ax[0, 1].legend(fontsize=6)
    ax[0, 1].set(xlabel="iteration $k$", ylabel=r"$|\Delta_{k+1}-\Delta_k|$ (s)", title="(b) design step")
    ax[1, 0].set(xlabel="iteration $k$", ylabel=r"validation $J_Q$ (veh)", title="(c) queue")
    ax[1, 1].axhline(0, color="0.5", lw=0.7)
    ax[1, 1].set(xlabel="iteration $k$", ylabel=r"FD $dJ_Q/d\Delta$", title=r"(d) true gradient at $\Delta_k$")
    _save(fig, f"fig_{folder}_{scenario}")
    lines = [r"\begin{tabular}{ccccccc}", r"\toprule",
             r"$\Delta_0$ & final $\Delta$ & mean $|$step$|$, last 10 & FD at final $\Delta$ & $J_Q$ start & $J_Q$ end & best val.\ ($\Delta$, $J_Q$) \\", r"\midrule"]
    lines += [rf"{a} & {b:.2f} & {c:.3f} & ${e:+.2f}\pm{f:.2f}$ & {g:.2f} & {hh:.2f} & {bd:.2f}, {bj:.2f} \\"
              for a, b, c, e, f, g, hh, bd, bj in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    _table(f"tab_{folder}_{scenario}", "\n".join(lines))


def tab_final():
    cols, cells = [], {}
    for sc in C.SCENARIOS:
        f = C.RUNS / "final" / f"{sc}.csv"
        if not f.exists():
            continue
        cols.append(sc)
        df = pd.read_csv(f)
        b = C.RUNS / "baselines" / f"{sc}.csv"
        if b.exists():
            bl = pd.read_csv(b)
            for m in ("fixed30", "fixed40", "webster_flat", "webster_tod"):
                cells[(m, sc)] = f"{bl[bl.method == m].J_Q.mean():.2f}"
        orc = df[df.method == "oracle"].groupby("delta")["J_Q"].mean()
        best = orc.min() if len(orc) else np.nan
        if len(orc):
            cells[("oracle", sc)] = f"{best:.2f} ($\\Delta$={orc.idxmin():g})"
        for om in ("oracle2", "oracle2_last"):
            o2 = df[df.method == om].groupby("delta")["J_Q"].mean()
            if len(o2):
                cells[(om, sc)] = f"{o2.min():.2f} ($\\Delta$={o2.idxmin():g})"
        o2 = df[df.method == "oracle2_last"].groupby("delta")["J_Q"].mean()
        if len(o2):
            best = o2.min()        # gap reference: the oracle with the same learner and budget
        for m in ("stage1", "frozen_best", "codesign", "codesign_last", "codesign2", "codesign2_last",
                  "codesign3", "codesign3_last", "codesignfd", "codesignfd_last", "stage2", "stage3", "sf"):
            runs = df[df.method == m].groupby(["start", "seed"], dropna=False)["J_Q"].mean()
            if len(runs):
                gap = f", {100 * (runs.mean() - best) / best:+.1f}\\%" if np.isfinite(best) else ""
                sd = f" $\\pm$ {runs.std(ddof=1):.2f}" if len(runs) > 1 else ""   # +- = sd over the starts
                cells[(m, sc)] = f"{runs.mean():.2f}{sd}{gap}"
    if not cols:
        return _skip("final table (Table I)", "python run.py final --scenario nrn")
    names = {"fixed30": "Fixed time 30 s", "fixed40": "Fixed time 40 s", "webster_flat": "Webster (one plan)", "webster_tod": "Webster (per period)",
             "stage1": r"Stage 1: PPO at $\Delta_0$", "frozen_best": r"Stage-1 policy at best $\Delta$ (grid)",
             "codesign": r"PPO + EnvPG (best val.)", "codesign_last": r"PPO + EnvPG (last iterate)",
             "codesign2": r"PPO + EnvPG, $J_H$ (best val.)", "codesign2_last": r"PPO + EnvPG, $J_H$ (last iterate)",
             "codesign3": r"PPO + EnvPG, $J_H$, annealed (best val.)", "codesign3_last": r"PPO + EnvPG, $J_H$, annealed (last iterate)",
             "codesignfd": r"PPO + FD design gradient (best val.)", "codesignfd_last": r"PPO + FD design gradient (last iterate)",
             "stage2": "EnvPG, frozen policy (earlier Stage 2)",
             "stage3": "Stage 3: EnvPG, joint", "sf": "SF co-design", "oracle": r"Oracle (best $\Delta$)",
             "oracle2": r"Oracle, same learner (best val., best $\Delta$)", "oracle2_last": r"Oracle, same learner (last iterate, best $\Delta$)"}
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(cols) + r" \\", r"\midrule"]
    for m, nm in names.items():
        if not any((m, c) in cells for c in cols):     # leave out methods that were not run
            continue
        lines.append(nm + " & " + " & ".join(cells.get((m, c), "--") for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _table("tab_final", "\n".join(lines))


def all_outputs():
    fig_p0(); fig_p1()
    for sc in C.SCENARIOS:
        fig_stage1(sc); fig_codesign(sc); fig_codesign(sc, "codesign2"); fig_codesign(sc, "codesign3"); fig_codesign(sc, "codesignfd"); fig_envpg("stage2", sc); fig_envpg("stage3", sc); fig_envpg("sf", sc)
        fig_landscape(sc)
    tab_final()
    if _PENDING:
        print("\nNot drawn yet (their runs do not exist):")
        for what, cmd in _PENDING.items():
            print(f"  {what:32s} <- {cmd}")
