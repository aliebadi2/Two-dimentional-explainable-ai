"""SpectralX front-end / background / budget sweep on the 100-day key cache."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adapter import Adapter
from spectralx import SpectralX
from dense_fia import dense_fia_day, topk_from_scores
from test_spectralx import grade
from test_dense_fia import channel_grade

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)
CKPT = ROOT / "artifacts" / "cv_fold10.pt"

FRONTENDS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, shape=(3, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, shape=(1, 7)),
    "stft16_6_3x3": dict(n_fft=16, hop=6, shape=(3, 3)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, shape=(5, 1)),
    "stft32_16_1x4": dict(n_fft=32, hop=16, shape=(1, 4)),
}


def grade_many(selected, key_flat, k=8):
    rows = []
    for i in range(len(key_flat)):
        s = np.zeros(key_flat.shape[1])
        for rank, r in enumerate(selected[i]):
            s[r] = k - rank
        rows.append({"aup": __import__("metrics").aup(s, key_flat[i], top_k=k),
                     "topk": __import__("metrics").topk_overlap(s, key_flat[i], k=k),
                     "rho": __import__("metrics").spearman(s, key_flat[i])})
    return {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "std": float(np.std(x)), "p5": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)),
            "win": float(np.mean(x > 0))}


def main():
    keys = np.load(OUT / "keys100.npz", allow_pickle=True)
    ctx = keys["ctx"]
    names = keys["names"]
    ad = Adapter(CKPT)
    base = ad.score(ad.cont[ctx], ad.disc[ctx], ctx)
    direction = np.sign(base); direction[direction == 0] = 1.0
    N = len(ctx)
    print(f"days={N}", flush=True)

    summary = {}
    perday = {}
    for fe, spec in FRONTENDS.items():
        eff = keys[fe]
        Nk, C, Fb, Tb = eff.shape
        key_flat = eff.reshape(Nk, -1)
        ch_key = np.abs(eff).sum(axis=(2, 3))
        for bg_name in ("zero", "rbp"):
            cfg = {"stft": {"nperseg": spec["n_fft"],
                            "noverlap": spec["n_fft"] - spec["hop"]},
                   "fia": {"region_shape": list(spec["shape"]),
                           "num_perturbations": 4000, "selected_regions": 1,
                           "topk": 8, "insertion_weight": 0.2,
                           "deletion_weight": 0.8, "seed": 0}}
            sx = SpectralX(ad, cfg)
            W = sx.channels.windows(ad, ctx)
            Z = sx._stft(W)
            Zbg = (sx._rbp(Z)[0] if bg_name == "rbp"
                   else sx._stft(__import__("torch").zeros_like(W)))
            selected = []
            t0 = time.time()
            for i in range(N):
                pf, counts = dense_fia_day(sx, ctx, direction, i, P=4000, R=1,
                                           seed=0, Z=Z, Zbg=Zbg)
                imp = np.abs(pf - base[i])
                imp[~np.isfinite(imp)] = -np.inf
                selected.append(np.argsort(-imp)[:8].tolist())
            g = grade_many(selected, key_flat, k=8)
            cg = channel_grade(selected, eff, k=8)
            # per-day arrays
            aup = []; topk = []; rho = []; ch1 = []; ch3 = []; chr_ = []
            from metrics import aup as maup, topk_overlap, spearman
            from scipy.stats import spearmanr
            for i in range(N):
                s = np.zeros(key_flat.shape[1])
                for rank, r in enumerate(selected[i]):
                    s[r] = 8 - rank
                aup.append(maup(s, key_flat[i], top_k=8))
                topk.append(topk_overlap(s, key_flat[i], k=8))
                rho.append(spearman(s, key_flat[i]))
                cs = np.zeros(C)
                for rank, r in enumerate(selected[i]):
                    cs[r // (Fb * Tb)] += 8 - rank
                ch1.append(int(np.argmax(cs) == np.argmax(ch_key[i])))
                ch3.append(len(set(np.argsort(-cs)[:3]) & set(np.argsort(-ch_key[i])[:3])) / 3)
                chr_.append(spearmanr(cs, ch_key[i]).statistic)
            tag = f"{fe}__{bg_name}"
            summary[tag] = {
                "frontend": fe, "background": bg_name, "n_days": int(N),
                "n_regions": int(key_flat.shape[1]),
                "region_aup": stats(aup), "region_top8": stats(topk),
                "region_rho": stats(rho),
                "channel_top1": float(np.mean(ch1)), "channel_top3": float(np.mean(ch3)),
                "channel_rho": stats(chr_), "wall_s": round(time.time() - t0, 1),
            }
            perday[tag + "__aup"] = np.asarray(aup)
            perday[tag + "__top8"] = np.asarray(topk)
            perday[tag + "__rho"] = np.asarray(rho)
            perday[tag + "__ch1"] = np.asarray(ch1)
            perday[tag + "__ch3"] = np.asarray(ch3)
            print(tag, json.dumps({k: (round(v["mean"], 3) if isinstance(v, dict) else round(v, 3))
                                   for k, v in summary[tag].items()
                                   if isinstance(v, (dict, float))}), flush=True)

    (OUT / "spectralx_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "spectralx_perday.npz", **perday)
    print("saved", OUT / "spectralx_sweep.json")


if __name__ == "__main__":
    main()
