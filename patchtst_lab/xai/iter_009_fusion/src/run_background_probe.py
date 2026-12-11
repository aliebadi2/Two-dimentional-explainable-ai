"""Does SpectralX's channel anti-correlation depend on the deletion background?"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "src"))
from adapter import Adapter  # noqa: E402
from spectralx import SpectralX  # noqa: E402
from dense_fia import dense_fia_day  # noqa: E402
from metrics import aup, topk_overlap, spearman  # noqa: E402


def main():
    days = 100
    P = 2000
    ad = Adapter(XAI / "artifacts" / "cv_fold10.pt")
    ctx = np.asarray(ad.test_idx[:days], dtype=int)
    keys = np.load(SX / "keys322.npz", allow_pickle=True)
    pos = {int(c): i for i, c in enumerate(keys["ctx"])}
    take = np.asarray([pos[int(c)] for c in ctx])
    ch_key = np.asarray(keys["channel"])[take]
    cfg = {"stft": {"nperseg": 8, "noverlap": 4},
           "fia": {"region_shape": [5, 1], "num_perturbations": P,
                   "selected_regions": 1, "topk": 8, "insertion_weight": 0.2,
                   "deletion_weight": 0.8, "seed": 0}}
    sx = SpectralX(ad, cfg)
    W = sx.channels.windows(ad, ctx)
    Z = sx._stft(W)
    bg = {
        "zero": sx._stft(torch.zeros_like(W)),
        "rbp": sx._rbp(Z)[0],
        "sample_mean": sx._stft(torch.from_numpy(
            np.repeat(W.numpy().mean(axis=2, keepdims=True), W.shape[2], axis=2))),
    }
    base = ad.score(ad.cont[ctx], ad.disc[ctx], ctx)
    direction = np.sign(base); direction[direction == 0] = 1.0
    out = {"ctx": ctx.tolist(), "P": P, "days": days, "backgrounds": {}}
    for name, Zbg in bg.items():
        t0 = time.time()
        rows = []
        for i in range(days):
            pf, counts = dense_fia_day(sx, ctx, direction, i, P=P, R=1,
                                       seed=0, Z=Z, Zbg=Zbg)
            mag = np.abs(pf - base[i])
            sampled = np.isfinite(mag) & (counts > 0)
            mag[~sampled] = 0.0
            cs = mag.reshape(sx.C, -1).sum(axis=1)
            rows.append({
                "ch_aup": aup(cs, ch_key[i], top_k=3),
                "ch_top1": float(np.argmax(cs) == np.argmax(ch_key[i])),
                "ch_top3": topk_overlap(cs, ch_key[i], k=3),
                "ch_rho": spearman(cs, ch_key[i]),
                "region_aup": aup(mag, np.asarray(keys["stft8_4_5x1"])[take][i], top_k=8),
            })
            if (i + 1) % 25 == 0:
                print(name, i + 1, f"{time.time()-t0:.0f}s", flush=True)
        out["backgrounds"][name] = {
            m: {"mean": float(np.nanmean([r[m] for r in rows])),
                "median": float(np.nanmedian([r[m] for r in rows]))}
            for m in rows[0]}
        out["backgrounds"][name]["wall_s"] = round(time.time() - t0, 1)
        print(name, out["backgrounds"][name], flush=True)
    (HERE / "results" / "background_probe.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
