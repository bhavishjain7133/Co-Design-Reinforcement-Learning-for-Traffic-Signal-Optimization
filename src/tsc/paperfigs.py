"""Paper figures for an IEEE Transactions manuscript, drawn with matplotlib from the saved results only.

  Fig. 1  Oracle landscape J*(Delta) per scenario, with the final designs of FD (filled = converged) and EnvPG co-design.
  Fig. 2  PPO + FD co-design: design trajectories Delta_k and the FD gradient at each design step.
  Fig. 3  EnvPG design gradient against paired finite differences (fixed converged policy).
  Fig. 4  Stop-line setback: change of J_Q against d = 0 (validation profile, test check).
  Fig. 5  Lane-count study (demand 0.5x): J*(Delta) for 3 and 2 lanes, and the queue level per layout.

IEEE format: double-column width 7.16 in (figure*), Times serif text and math, 8 pt labels, 7 pt ticks and
legends, sub-figure labels "(a) ..." below each panel, no titles inside the figure (the caption carries them),
opaque colours only (print safe); vector PDF and EPS plus a 600 dpi PNG, saved to figures/pdf, figures/eps, figures/png.

python run.py paperfigs   (no simulation; reads runs/, runs_lanes/)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C

SCEN = ("nrn", "rush", "normal")
FD = "codesignfd2"      # FD co-design with the decreasing design step (paper); "codesignfd" = constant step
NAME = {"nrn": "Normal-rush-normal", "rush": "Rush", "normal": "Normal"}
SHORT = {"nrn": "N-R-N", "rush": "Rush", "normal": "Normal"}
COL = {"fd": "#1f4e9c", "envpg": "#c0392b", "oracle": "#333333", "ref": "#8c8c8c"}
START_SHADE = {2: 0.35, 4: 0.48, 6: 0.61, 8: 0.74, 10: 0.87, 12: 1.0}
IEEE_W2 = 7.16      # in, IEEE double-column (figure*) width; one column is 3.5 in


def _style():
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 3, "ytick.major.size": 3,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
                         "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.0})


def _shade(hex_color: str, a: float) -> str:
    """Opaque tint of a colour (blend with white), so EPS and print need no transparency."""
    h = hex_color.lstrip("#")
    return "#" + "".join(f"{round(255 - a * (255 - int(h[i:i + 2], 16))):02x}" for i in (0, 2, 4))


def _sub(ax, text: str, below_label: bool = True):
    """IEEE sub-figure label, e.g. '(a) Rush', centred under the panel's x-axis (tick labels and x-label)."""
    ax.annotate(text, xy=(0.5, 0), xycoords=lambda r: ax.xaxis.get_tightbbox(r) or ax.get_window_extent(r), xytext=(0, -3),
                textcoords="offset points", ha="center", va="top", fontsize=8)


def _ci(x) -> float:
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def _save(fig, out: Path, name: str):
    """One sub-folder per format: figures/pdf, figures/eps, figures/png."""
    for ext in ("pdf", "eps", "png"):
        (out / ext).mkdir(parents=True, exist_ok=True)
        fig.savefig(out / ext / f"{name}.{ext}")
    plt.close(fig)
    print(f"figure: {out / 'pdf' / name}.pdf")


def _final(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _curve(df, method="oracle2_last"):
    o = df[df.method == method].groupby("delta")["J_Q"]
    return o.mean(), o.agg(_ci)


def _finals(df, method):
    return df[df.method == method].groupby("start").agg(delta=("delta", "first"), J=("J_Q", "mean")).reset_index()


def _converged(run_root: Path, sc: str, starts) -> np.ndarray:
    """Convergence flag of each co-design run (summary.json, rule of Remark 1), in the order of starts."""
    out = []
    for st in starts:
        f = run_root / f"{sc}_start{int(st)}_s1" / "summary.json"
        out.append(bool(json.loads(f.read_text())["converged"]) if f.exists() else False)
    return np.array(out, bool)


def _scatter_fd(ax, fd, conv):
    """Final FD co-design designs: filled = converged run, open = not converged."""
    ax.scatter(fd.delta[conv], fd.J[conv], marker="o", s=20, color=COL["fd"], lw=0.9, zorder=6,
               label="FD co-design, converged")
    ax.scatter(fd.delta[~conv], fd.J[~conv], marker="o", s=20, facecolor="white", edgecolor=COL["fd"], lw=0.9,
               zorder=6, label="FD co-design, not converged")


def fig_landscape(root: Path, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(IEEE_W2, 2.35))
    for ax, sc, let in zip(axs, SCEN, "abc"):
        df = _final(root / "runs" / "final" / f"{sc}.csv")
        if df.empty:
            continue
        m, ci = _curve(df)
        ax.errorbar(m.index, m.values, yerr=ci.values, color=COL["oracle"], marker="o", ms=2.8, capsize=1.5,
                    lw=0.9, elinewidth=0.6, label=r"Oracle $J^*(\Delta)$")
        b = _final(root / "runs" / "baselines" / f"{sc}.csv")
        if not b.empty:
            w = b[b.method == "webster_tod"]["J_Q"].mean()
            ax.axhline(w, color=COL["ref"], ls="--", lw=0.8, label="Webster (time of day)")
        ev, fd = _finals(df, "codesign3_last"), _finals(df, FD + "_last")
        ax.scatter(ev.delta, ev.J, marker="x", s=20, color=COL["envpg"], lw=0.9, zorder=5,
                   label="EnvPG co-design (final)")
        _scatter_fd(ax, fd, _converged(root / "runs" / FD, sc, fd.start))
        ax.set_xlabel(r"Green step $\Delta$ (s)")
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
        ax.margins(x=0.04, y=0.08)
        _sub(ax, f"({let}) {NAME[sc]}")
    axs[0].set_ylabel(r"Time-average queue $J_Q$ (veh)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, columnspacing=1.4)
    _save(fig, out, "paper_fig1_landscape")


def _hist(root: Path, folder: str, sc: str):
    runs = {}
    for d in sorted((root / "runs" / folder).glob(f"{sc}_start*_s1")):
        f = d / "history.json"
        if f.exists():
            runs[int(float(d.name.split("start")[1].split("_")[0]))] = json.loads(f.read_text())
    return dict(sorted(runs.items()))


def fig_trajectories(root: Path, out: Path):
    fig, axs = plt.subplots(2, 3, figsize=(IEEE_W2, 4.1), sharex=True)
    for j, sc in enumerate(SCEN):
        runs = _hist(root, FD, sc)
        df = _final(root / "runs" / "final" / f"{sc}.csv")
        m, _ = _curve(df) if not df.empty else (pd.Series(dtype=float), None)
        if len(m):
            axs[0, j].axhline(m.idxmin(), color=COL["oracle"], ls="--", lw=0.8,
                              label=r"Oracle best $\Delta$" if j == 0 else None)
        for st, h in runs.items():
            c = _shade(COL["fd"], START_SHADE.get(st, 0.7))
            axs[0, j].plot([r["k"] for r in h], [r["delta"] for r in h], color=c, lw=0.9)
            pts = [(r["k"], r["fd"]["grad"]) for r in h if "fd" in r]
            if pts:
                k, g = zip(*pts)
                axs[1, j].plot(k, g, "o", ms=2.0, color=c, mec="none")
        axs[1, j].axhline(0, color=COL["ref"], lw=0.7)
        axs[1, j].set_ylim(-5.5, 5.5)
        axs[0, j].set_ylim(0.5, 15.5)
        axs[0, j].set_yticks([2, 4, 6, 8, 10, 12, 14])
        axs[0, j].set_xlim(-3, 124)
        axs[1, j].set_xlabel("Iteration $k$")
        _sub(axs[0, j], rf"({'abc'[j]}) {NAME[sc]}: design $\Delta_k$", below_label=False)
        _sub(axs[1, j], f"({'def'[j]}) {NAME[sc]}: FD gradient")
    axs[0, 0].set_ylabel(r"Design $\Delta_k$ (s)")
    axs[1, 0].set_ylabel(r"$\hat{g}_{\mathrm{FD}} = \partial J_Q/\partial\Delta$ (veh/s)")
    axs[0, 0].legend(loc="upper right", handlelength=1.6)
    fig.tight_layout(h_pad=2.2, w_pad=1.0)
    _save(fig, out, "paper_fig2_fd_codesign")


GRADCHECK = (  # (label, folder name pattern without the trailing _s1)
    ("default critic", "sig1_M8_cs100"),
    ("larger critic", "sig1_M16_cs300"),
    ("slow critic", "sig1_M16_cs300_lr3e-05_w10_pk0.999"),
    ("fresh critic", "sig1_M16_cs300_w1_reset"),
)
CHECKS = (("nrn", 3), ("nrn", 4), ("nrn", 8), ("nrn", 11), ("rush", 8))


def fig_gradcheck(root: Path, out: Path):
    gc = root / "runs" / "gradcheck2"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(IEEE_W2, 2.55), gridspec_kw={"width_ratios": [1.35, 1]})
    shades = np.linspace(0.35, 1.0, len(GRADCHECK))
    for i, (sc, d) in enumerate(CHECKS):
        fd = None
        for j, (lab, pat) in enumerate(GRADCHECK):
            f = gc / f"{sc}_d{d}_{pat}_s1" / "history.json"
            if not f.exists():
                continue
            h = json.loads(f.read_text())
            g = np.array([r["grad"] for r in h if "grad" in r])
            fd = fd or [r["fd"] for r in h if "fd" in r][-1]
            ax.errorbar(i + 0.12 * (j + 1), g.mean(), yerr=_ci(g), fmt="s", ms=2.8, capsize=1.5, elinewidth=0.6,
                        color=_shade(COL["envpg"], shades[j]), label=f"EnvPG, {lab}" if i == 3 else None)
        if fd:
            ax.errorbar(i - 0.12, fd["grad"], yerr=fd["ci_half"], fmt="o", ms=3.5, capsize=2, elinewidth=0.6,
                        color="k", label="Paired FD (reference)" if i == 0 else None)
    ax.axhline(0, color=COL["ref"], lw=0.7)
    ax.set_xticks(range(len(CHECKS)))
    ax.set_xticklabels([f"{SHORT[sc]}\n$\\Delta={d}$ s" for sc, d in CHECKS])
    ax.set_ylabel(r"Design gradient $\partial J_Q/\partial\Delta$ (veh/s)")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.3)
    _sub(ax, "(a) EnvPG estimate (mean of 30 iterations) against paired FD", below_label=False)
    fdv = None
    for j, (lab, pat) in enumerate(GRADCHECK):
        f = gc / f"nrn_d11_{pat}_s1" / "history.json"
        if f.exists():
            h = json.loads(f.read_text())
            bx.plot([r["k"] for r in h if "grad" in r], [r["grad"] for r in h if "grad" in r],
                    color=_shade(COL["envpg"], shades[j]), lw=0.9)
            fdv = fdv or [r["fd"] for r in h if "fd" in r][-1]
    if fdv:
        bx.axhspan(fdv["grad"] - fdv["ci_half"], fdv["grad"] + fdv["ci_half"], color="#dddddd", lw=0, zorder=0,
                   label="Paired FD, 95% interval")
        bx.legend(loc="upper left")
    bx.axhline(0, color=COL["ref"], lw=0.7)
    bx.set_xlabel(r"Iteration (policy and $\Delta$ fixed)")
    bx.set_ylabel(r"EnvPG estimate (veh/s)")
    _sub(bx, r"(b) Drift of the estimate, normal-rush-normal, $\Delta=11$ s")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out, "paper_fig3_gradcheck")


def fig_setback(root: Path, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(IEEE_W2, 2.2), sharey=True)
    for ax, (sc, d), let in zip(axs, (("nrn", 11), ("rush", 8), ("normal", 13)), "abc"):
        v = root / "runs" / "soprofile" / f"{sc}_d{d}_s1.json"
        t = root / "runs" / "soprofile" / f"{sc}_d{d}_s1_test.json"
        if v.exists():
            r = json.loads(v.read_text())
            ax.errorbar(r["grid"], r["diff_vs_0"], yerr=r["diff_ci"], color=COL["oracle"], marker="o", ms=2.8,
                        capsize=1.5, lw=0.9, elinewidth=0.6, label="Validation (20 seeds)")
        if t.exists():
            r = json.loads(t.read_text())
            ax.errorbar(np.array(r["grid"]) + 0.25, r["diff_vs_0"], yerr=r["diff_ci"], fmt="s", ms=3.2,
                        capsize=1.5, elinewidth=0.6, color=COL["fd"], label="Test (50 seeds)")
        ax.axhline(0, color=COL["ref"], lw=0.7)
        ax.set_xlabel("Stop-line setback $d$ (m)")
        _sub(ax, f"({let}) {NAME[sc]}, $\\Delta={d}$ s")
    axs[0].set_ylabel(r"$J_Q(d) - J_Q(0)$ (veh)")
    axs[0].legend(loc="lower left")
    fig.tight_layout(w_pad=1.0)
    _save(fig, out, "paper_fig4_setback")


def _best_webster(b: pd.DataFrame) -> float:
    """Lowest mean J_Q over the Webster plans only (flat and time-of-day); fixed-cycle plans excluded."""
    w = b[b.method.str.startswith("webster")]
    return w.groupby("method")["J_Q"].mean().min() if not w.empty else np.nan


def fig_lanes(root: Path, out: Path, scale: str = "0.5"):
    fig, axs = plt.subplots(1, 3, figsize=(IEEE_W2, 2.35), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    level = {}
    for ax, L, let in zip(axs[:2], (3, 2), "ab"):
        base = root / "runs_lanes" / f"L{L}_x{scale}"
        df = _final(base / "final" / "nrn.csv")
        if df.empty:
            continue
        m, ci = _curve(df)
        ax.errorbar(m.index, m.values, yerr=ci.values, color=COL["oracle"], marker="o", ms=2.8, capsize=1.5,
                    lw=0.9, elinewidth=0.6, label=r"Oracle $J^*(\Delta)$")
        b = _final(base / "baselines" / "nrn.csv")
        w = _best_webster(b)
        ax.axhline(w, color=COL["ref"], ls="--", lw=0.8, label="Best Webster plan")
        fd = _finals(df, FD + "_last")
        _scatter_fd(ax, fd, _converged(base / FD, "nrn", fd.start))
        level[L] = (w, m.min())
        ax.set_xlabel(r"Green step $\Delta$ (s)")
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
        ax.margins(x=0.04, y=0.08)
        _sub(ax, f"({let}) {L} lanes per approach")
    axs[0].set_ylabel(r"Time-average queue $J_Q$ (veh)")
    b1 = _final(root / "runs_lanes" / f"L1_x{scale}" / "baselines" / "nrn.csv")
    if not b1.empty:
        level[1] = (_best_webster(b1), np.nan)
    cx = axs[2]
    for L, (w, o) in sorted(level.items()):
        cx.plot(L, w, "s", ms=3.5, color=COL["ref"], label="Best Webster plan" if L == 1 else None)
        if not np.isnan(o):
            cx.plot(L, o, "o", ms=3.5, color=COL["oracle"], label=r"Oracle, best $\Delta$" if L == 3 else None)
    cx.set_yscale("log")
    cx.set_xticks([1, 2, 3])
    cx.set_xlim(0.5, 3.5)
    cx.set_ylim(10, 800)
    cx.set_xlabel("Lanes per approach")
    cx.set_ylabel(r"$J_Q$ (veh, log scale)")
    if 1 in level:
        cx.text(1.15, level[1][0] * 0.8, "over capacity", fontsize=7, va="top")
    cx.legend(loc="center right")
    _sub(cx, "(c) Queue level by layout")
    fig.tight_layout(w_pad=1.0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.36, 1.0), handletextpad=0.4, columnspacing=1.2)
    _save(fig, out, "paper_fig5_lanes")


def make_all(root: Path | None = None, out: Path | None = None):
    _style()
    root, out = Path(root or C.ROOT), Path(out or C.FIG_DIR)
    for f in (fig_landscape, fig_trajectories, fig_gradcheck, fig_setback, fig_lanes):
        try:
            f(root, out)
        except Exception as e:      # one missing result must not stop the other figures
            print(f"{f.__name__}: skipped ({type(e).__name__}: {e})")
