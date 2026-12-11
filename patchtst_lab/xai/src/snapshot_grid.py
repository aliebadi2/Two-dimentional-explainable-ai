"""ContraLSP-S snapshot grid: 1 x 42, the last row of the 48-day window."""
from __future__ import annotations

import numpy as np
import torch


class SnapshotGrid42:
    def __init__(self, adapter):
        self.adapter = adapter
        self.n_price = len(adapter.feature_cols)
        self.n_aux = 0
        self.n_spectral = self.n_price
        self.aux_excluded = []

    def windows(self, adapter, ctx):
        ctx = np.asarray(ctx, dtype=int)
        snap = adapter.cont[ctx][:, :, -1]          # (N, C) last row
        return torch.from_numpy(snap[:, None, :].copy())  # (N, 1, C)


def make_score_fn(adapter):
    def score_fn(W, idx):
        idx = np.asarray(idx, dtype=int) if not torch.is_tensor(idx) else idx.detach().cpu().numpy()
        if len(idx) == 1 and len(W) > 1:
            idx = np.full(len(W), int(idx[0]), dtype=int)
        w = W if torch.is_tensor(W) else torch.as_tensor(W, dtype=torch.float32)
        cont = adapter.cont_t[idx].clone()          # gradient-preserving
        cont[:, :, -1] = w[:, 0, :]
        return adapter.score_grad(cont, adapter.disc_t[idx], idx)
    return score_fn
