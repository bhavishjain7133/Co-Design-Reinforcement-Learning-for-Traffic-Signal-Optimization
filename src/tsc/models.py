"""Networks with Liang et al.'s (2019) convolutional encoder (Sec. VI-A, Fig. 4).   [Manuscript Sec. IV]

Encoder: 60x60x2 grid -> conv 32 (4x4, stride 2) -> 30x30x32 -> conv 64 (2x2, stride 2) -> 15x15x64
         -> conv 128 (2x2, stride 1) -> 15x15x128 -> fully connected 128; leaky ReLU (0.01).
After the encoder the vector part (greens, t/H, pending, queue per phase) and the design are appended.
config.NET = "mlp" drops the grid encoder and uses a 2x128 MLP on the vector part (see config.py):
  Actor          pi_theta(a | s, zeta)                       (policy takes the design, as in EnvPG v3)
  ValueNet       V(s, zeta)                                  (PPO baseline)
  TwoCopyCritic  Q_phi(s, a, zeta, xi) with Liang's dueling head: Q = V + A - mean(A)
                 zeta = current-step copy, xi = future-rollout copy (EnvPG Def. 3.1)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C
from .env import N_ACTIONS, VEC_DIM


def znorm(z: torch.Tensor) -> torch.Tensor:
    """Maps Delta in [1, 15] s to [-1, 1]."""
    lo, hi = C.DELTA_BOUNDS
    return (2.0 * z - (lo + hi)) / (hi - lo)


class LiangEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        act = nn.LeakyReLU(0.01)
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 4, stride=2, padding=1), act,          # 60 -> 30
            nn.Conv2d(32, 64, 2, stride=2), act,                    # 30 -> 15
            nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(64, 128, 2, stride=1), act,   # 15 -> 15
            nn.Flatten(), nn.Linear(128 * 15 * 15, 128), act)

    def forward(self, grid):
        return self.net(grid)


def _head(n_in, n_out):
    if C.NET == "mlp":
        a = nn.LeakyReLU(0.01)
        return nn.Sequential(nn.Linear(n_in, 128), a, nn.Linear(128, 128), a, nn.Linear(128, n_out))
    return nn.Sequential(nn.Linear(n_in, 64), nn.LeakyReLU(0.01), nn.Linear(64, n_out))


class _Features(nn.Module):
    """[grid encoder (cnn only), vector state, normalised design copies]."""
    def __init__(self):
        super().__init__()
        self.enc = LiangEncoder() if C.NET == "cnn" else None
        self.n_grid = 128 if self.enc is not None else 0

    def forward(self, grid, vec, *zs):
        parts = ([self.enc(grid)] if self.enc is not None else []) + [vec] + [znorm(z).unsqueeze(-1) for z in zs]
        return torch.cat(parts, dim=-1)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = _Features()
        self.head = _head(self.feat.n_grid + VEC_DIM + 1, N_ACTIONS)

    def forward(self, grid, vec, z):
        return self.head(self.feat(grid, vec, z))

    def probs(self, grid, vec, z):
        return torch.softmax(self.forward(grid, vec, z), dim=-1)


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = _Features()
        self.head = _head(self.feat.n_grid + VEC_DIM + 1, 1)

    def forward(self, grid, vec, z):
        return self.head(self.feat(grid, vec, z)).squeeze(-1)


class TwoCopyCritic(nn.Module):
    """Q_phi(s, ., zeta, xi) for all 9 actions (dueling head as in Liang Fig. 4)."""
    def __init__(self):
        super().__init__()
        self.feat = _Features()
        n = self.feat.n_grid + VEC_DIM + 2
        self.value, self.adv = _head(n, 1), _head(n, N_ACTIONS)

    def forward(self, grid, vec, z_cur, z_fut):
        h = self.feat(grid, vec, z_cur, z_fut)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)
