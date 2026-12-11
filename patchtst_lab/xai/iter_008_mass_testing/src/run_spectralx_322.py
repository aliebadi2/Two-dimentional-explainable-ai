"""Absolute dense SpectralX on the full 322-day key cache."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adapter import Adapter
from spectralx import SpectralX
from dense_fia import dense_fia_day
from metrics import aup, topk_overlap, spearman

OUT = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "artifacts" / "cv_fold10.pt"

SPECS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, shape=(3, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, shape=(1, 7)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, shape=(5, 1)),
}


def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "std": float(np.std(x)), "p5": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)),
            "win": float(np.mean(x > 0))}


def main():
    fe = sys.argv[1] if len(sys.argv) > 1 else "stft16_8_3x1"
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    keys = np.load(OUT / "keys322.npz", allow_pickle=True)
    ctx = keys["ctx"]
    eff = keys[fe]
    N, C, Fb, Tb = eff.shape
    key_flat = eff.reshape(N, -1)
    ch_key = np.abs(eff).sum(axis=(2, 3))
    ad = Adapter(CKPT)
    base = ad.score(ad.cont[ctx], ad.disc[ctx], ctx)
    spec = SPECS[fe]
    cfg = {"stft": {"nperseg": spec["n_fft"],
                    "noverlap": spec["n_fft"] - spec["hop"]},
           "fia": {"region_shape": list(spec["shape"]),
                   "num_perturbations": P, "selected_regions": 1,
                   "topk": 8, "insertion_weight": 0.2,
                   "deletion_weight": 0.8, "seed": seed}}
    sx = SpectralX(ad, cfg)
    W = sx.channels.windows(ad, ctx)
    Z = sx._stft(W)
    Zbg = sx._stft(torch.zeros_like(W))
    rows = []
    t0 = time.time()
    for i in range(N):
        pf, counts = dense_fia_day(sx, ctx, np.sign(base), i, P=P, R=1,
                                   seed=seed, Z=Z, Zbg=Zbg)
        imp = np.abs(pf - base[i])
        imp[~np.isfinite(imp)] = -np.inf
        sel = np.argsort(-imp)[:8]
        s = np.zeros(len(imp))
        for rank, r in enumerate(sel):
            s[r] = 8 - rank
        cs = np.zeros(C)
        for rank, r in enumerate(sel):
            cs[r // (Fb * Tb)] += 8 - rank
        rows.append({"aup": aup(s, key_flat[i], top_k=8),
                     "top8": topk_overlap(s, key_flat[i], 8),
                     "rho": spearman(s, key_flat[i]),
                     "ch_aup": aup(cs, ch_key[i], top_k=3),
                     "ch_top1": int(np.argmax(cs) == np.argmax(ch_key[i])),
                     "ch_top3": len(set(np.argsort(-cs)[:3]) &
                                   set(np.argsort(-ch_key[i])[:3])) / 3,
                     "ch_rho": spearmanr(cs, ch_key[i]).statistic})
        if (i + 1) % 50 == 0:
            print(f"{fe} {i+1}/{N} {time.time()-t0:.0f}s", flush=True)
    summary = {k: stats([r[k] for r in rows]) for k in rows[0]}
    rec = {"frontend": fe, "P": P, "seed": seed, "n_days": int(N), **summary,
           "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(rec, indent=2), flush=True)
    (OUT / f"spectralx322_{fe}_P{P}_s{seed}.json").write_text(
        json.dumps(rec, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / f"spectralx322_{fe}_P{P}_s{seed}.npz",
                        **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})


if __name__ == "__main__":
    main()
