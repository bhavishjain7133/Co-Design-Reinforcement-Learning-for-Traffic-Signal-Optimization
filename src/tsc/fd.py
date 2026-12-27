"""Reference quantities computed directly from the simulator (no learned model).   [Sec. IV-E]

frozen_profile : J(theta, Delta) of a fixed policy on a grid of Delta (paired seeds).
fd_gradient    : paired central finite difference dJ/dDelta at one Delta.
These play the role of the exact model-based quantities in the EnvPG paper (Fig. 2c, 2d).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import config as C
from .rollout import evaluate


def ci_half(x) -> float:
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def frozen_profile(pool, actor_path, grid, seeds=C.VAL_SEEDS) -> dict:
    per = {float(d): evaluate(pool, actor_path, float(d), seeds) for d in grid}
    return {"grid": [float(d) for d in grid], "mean": [float(per[d].mean()) for d in per],
            "per_seed": {str(d): per[d].tolist() for d in per}}


def fd_gradient(pool, actor_path, delta: float, h: float = 1.0, seeds=C.FD_SEEDS) -> dict:
    """[J(D+h) - J(D-h)] / (2h) per seed with common traffic and policy streams; one-sided at a bound."""
    lo, hi = C.DELTA_BOUNDS
    d_plus, d_minus = min(delta + h, hi), max(delta - h, lo)
    jp = evaluate(pool, actor_path, d_plus, seeds)
    jm = evaluate(pool, actor_path, d_minus, seeds)
    g = (jp - jm) / (d_plus - d_minus)
    return {"delta": float(delta), "h_plus": d_plus - delta, "h_minus": delta - d_minus,
            "grad": float(g.mean()), "ci_half": ci_half(g), "per_seed": g.tolist()}


def fd_split(pool, actor_path, delta: float, h: float = 1.0, seeds=C.FD_SEEDS) -> dict:
    """Splits dJ/dDelta into the part through the environment (greens move by +-Delta; policy told
    Delta fixed) and the part through the policy's input (policy told Delta +- h; environment fixed).
    For small h, total = env + policy.  EnvPG estimates the first part with its critic and the second
    with the score term sum_a dpi/dzeta * Q, which vanishes when the policy is near-deterministic."""
    lo, hi = C.DELTA_BOUNDS
    dp, dm = min(delta + h, hi), max(delta - h, lo)
    out = {"delta": float(delta), "h_plus": dp - delta, "h_minus": delta - dm}
    for name, kw_p, kw_m in (("total", dict(delta=dp), dict(delta=dm)),
                             ("env_only", dict(delta=dp, delta_policy=delta), dict(delta=dm, delta_policy=delta)),
                             ("policy_only", dict(delta=delta, delta_policy=dp), dict(delta=delta, delta_policy=dm))):
        g = (evaluate(pool, actor_path, seeds=seeds, **kw_p) - evaluate(pool, actor_path, seeds=seeds, **kw_m)) / (dp - dm)
        out[name] = {"grad": float(g.mean()), "ci_half": ci_half(g), "per_seed": g.tolist()}
    return out
