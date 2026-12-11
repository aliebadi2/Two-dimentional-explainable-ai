"""Absolute dense FIA: rank regions by |masked - base|, the general importance map."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adapter import Adapter
from spectralx import SpectralX
from dense_fia import dense_fia_day
from metrics import aup, topk_overlap, spearman
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "artifacts" / "cv_fold10.pt"


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    keys = np.load(OUT / "keys100.npz", allow_pickle=True)
    ctx = keys["ctx"][:days]
    eff = keys["stft16_8_3x1"][:days]
    N, C, Fb, Tb = eff.shape
    key_flat = eff.reshape(N, -1)
    ch_key = np.abs(eff).sum(axis=(2, 3))
    ad = Adapter(CKPT)
    base = ad.score(ad.cont[ctx], ad.disc[ctx], ctx)
    direction = np.sign(base); direction[direction == 0] = 1.0
    cfg = {"stft": {"nperseg": 16, "noverlap": 8},
           "fia": {"region_shape": [3, 1], "num_perturbations": P,
                   "selected_regions": 1, "topk": 8, "insertion_weight": 0.2,
                   "deletion_weight": 0.8, "seed": 0}}
    sx = SpectralX(ad, cfg)
    W = sx.channels.windows(ad, ctx)
    Z = sx._stft(W)
    Zbg = sx._stft(torch.zeros_like(W))
    rows = []
    for i in range(N):
        pf, counts = dense_fia_day(sx, ctx, direction, i, P=P, R=1, seed=0, Z=Z, Zbg=Zbg)
        imp = np.abs(pf - base[i])
        imp[~np.isfinite(imp)] = -np.inf
        sel = np.argsort(-imp)[:8]
        s = np.zeros(len(imp))
        for rank, r in enumerate(sel):
            s[r] = 8 - rank
        rows.append({"aup": aup(s, key_flat[i], top_k=8),
                     "top8": topk_overlap(s, key_flat[i], 8),
                     "rho": spearman(s, key_flat[i]),
                     "ch1": int(np.argmax(np.bincount(sel // (Fb * Tb), minlength=C))
                                == np.argmax(ch_key[i])),
                     "ch3": len(set((sel // (Fb * Tb))[:3]) & set(np.argsort(-ch_key[i])[:3])) / 3})
    print("absolute dense FIA", {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in rows[0]})
    print("aup median/min/max", round(float(np.median([r['aup'] for r in rows])), 4),
          round(float(np.min([r['aup'] for r in rows])), 4),
          round(float(np.max([r['aup'] for r in rows])), 4))
    print("fraction aup>0.5", round(float(np.mean([r['aup'] > 0.5 for r in rows])), 3))


if __name__ == "__main__":
    main()
