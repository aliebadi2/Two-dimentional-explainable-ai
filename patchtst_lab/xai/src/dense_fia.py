"""Per-day dense FIA: same SpectralX deletion operator, full region score per day."""
from __future__ import annotations

import numpy as np
import torch


def dense_fia_day(sx, ctx, direction, day, P=4000, R=1, seed=0, background=None,
                  Z=None, Zbg=None):
    """Return a full deletion score for every region for one explained day."""
    ctx = np.asarray(ctx, dtype=int)
    if Z is None:
        W = sx.channels.windows(sx.adapter, ctx)
        Z = sx._stft(W)
    if Zbg is None:
        Zbg = (sx._stft(torch.as_tensor(background, dtype=torch.float32))
               if background is not None else sx._rbp(Z)[0])
    rng = np.random.default_rng(seed + int(day))
    pool = np.arange(sx.nregions)
    masks = sx._sample_masks(rng, P, R, pool, [])
    M = torch.zeros(P, sx.nregions, dtype=torch.float32)
    M[np.arange(P)[:, None], masks] = 1.0
    Mcell = M.index_select(1, sx.region_of_cell)
    Zf = Z[day].reshape(-1)
    Bf = Zbg[day].reshape(-1)
    Zp = Zf.unsqueeze(0) + Mcell * (Bf - Zf).unsqueeze(0)
    Wp = sx._istft(Zp.reshape(P, sx.C, sx.F, sx.T))
    s = direction[day] * sx._score(Wp, int(ctx[day]))
    pf, counts = sx._aggregate(M, s)
    pf[counts == 0] = np.inf
    return pf, counts


def topk_from_scores(sx, pf, k=8):
    """Drivers: regions whose deletion most decreases the signed score."""
    order = np.argsort(pf)
    return [int(r) for r in order[:k] if np.isfinite(pf[r])]
