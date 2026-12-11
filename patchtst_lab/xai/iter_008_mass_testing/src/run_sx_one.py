"""One absolute dense-FIA SpectralX run on a cached key set."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import ckpt_path, load_keys, save_run, stats, bootstrap_ci  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from adapter import Adapter  # noqa: E402
from spectralx import SpectralX  # noqa: E402
from dense_fia import dense_fia_day  # noqa: E402
from metrics import aup, topk_overlap, spearman  # noqa: E402

SPECS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, shape=(3, 1)),
    "stft16_8_9x1": dict(n_fft=16, hop=8, shape=(9, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, shape=(1, 7)),
    "stft16_6_3x3": dict(n_fft=16, hop=6, shape=(3, 3)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, shape=(5, 1)),
    "stft8_4_1x13": dict(n_fft=8, hop=4, shape=(1, 13)),
    "stft32_16_17x1": dict(n_fft=32, hop=16, shape=(17, 1)),
    "stft32_16_1x4": dict(n_fft=32, hop=16, shape=(1, 4)),
}


def region_to_patch(imp, sx, n_patch=12, patch_len=4):
    """Project region importance onto 4-day patches using STFT frame centres."""
    C, Fb, Tb = imp.reshape(sx.C, sx.n_band_blocks, sx.n_time_blocks).shape
    frame_imp = imp.reshape(C, Fb, Tb).sum(axis=1)          # (C, T)
    out = np.zeros((n_patch, C), dtype=np.float32)
    for t in range(Tb):
        centre = int(round((sx.hop * (t - (Tb - 1) / 2)) + (sx.L - 1) / 2))
        p = min(max(centre // patch_len, 0), n_patch - 1)
        out[p] += frame_imp[:, t]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="cv_fold10")
    ap.add_argument("--fe", default="stft8_4_5x1")
    ap.add_argument("--P", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    name = f"sx_{args.ckpt}_{args.fe}_{args.P}_s{args.seed}"
    from campaign_lib import RESULTS
    if (RESULTS / f"{name}.json").exists() and not args.force:
        print(f"[skip] {name}", flush=True)
        return

    keys = load_keys(args.ckpt)
    ctx = np.asarray(keys["ctx"], dtype=int)
    if args.max_days:
        ctx = ctx[: args.max_days]
    base = np.asarray(keys["base"])[: len(ctx)]
    eff = np.asarray(keys[args.fe])[: len(ctx)]
    channel_key = np.asarray(keys["channel"])[: len(ctx)]
    patch_key = np.asarray(keys["patch"])[: len(ctx)]
    N, C, Fb, Tb = eff.shape
    key_flat = eff.reshape(N, -1)
    ch_key = channel_key                       # exact channel occlusion key
    spec = SPECS[args.fe]
    cfg = {"stft": {"nperseg": spec["n_fft"],
                    "noverlap": spec["n_fft"] - spec["hop"]},
           "fia": {"region_shape": list(spec["shape"]),
                   "num_perturbations": args.P, "selected_regions": 1,
                   "topk": 8, "insertion_weight": 0.2,
                   "deletion_weight": 0.8, "seed": args.seed}}
    ad = Adapter(ckpt_path(args.ckpt))
    sx = SpectralX(ad, cfg)
    W = sx.channels.windows(ad, ctx)
    Z = sx._stft(W)
    Zbg = sx._stft(torch.zeros_like(W))
    direction = np.sign(base)
    direction[direction == 0] = 1.0

    rows, imp_all, sel_all, cs_all, csv_all, ps_all, cov_all = [], [], [], [], [], [], []
    t0 = time.time()
    for i in range(N):
        pf, counts = dense_fia_day(sx, ctx, direction, i, P=args.P, R=1,
                                   seed=args.seed, Z=Z, Zbg=Zbg)
        mag = np.abs(pf - base[i])
        sampled = np.isfinite(mag) & (counts > 0)
        cov_all.append(float(sampled.mean()))
        mag[~sampled] = 0.0
        imp_rank = mag.copy()
        imp_rank[~sampled] = -np.inf
        sel = np.argsort(-imp_rank)[:8]
        s = np.zeros(len(imp_rank), dtype=np.float32)
        for rank, r in enumerate(sel):
            s[r] = 8 - rank
        cs = mag.reshape(C, Fb, Tb).sum(axis=(1, 2))
        cs_vote = np.zeros(C, dtype=np.float32)
        for rank, r in enumerate(sel):
            cs_vote[int(r) // int(sx.regions_per_channel)] += 8 - rank
        patch_score = region_to_patch(mag, sx, n_patch=patch_key.shape[2])
        rows.append({
            "aup": aup(s, key_flat[i], top_k=8),
            "top8": topk_overlap(s, key_flat[i], k=8),
            "rho": spearman(s, key_flat[i]),
            "ch_aup": aup(cs, ch_key[i], top_k=3),
            "ch_top1": float(int(np.argmax(cs)) == int(np.argmax(ch_key[i]))),
            "ch_top3": topk_overlap(cs, ch_key[i], k=3),
            "ch_rho": float(spearmanr(cs, ch_key[i]).statistic),
            "chv_aup": aup(cs_vote, ch_key[i], top_k=3),
            "chv_top1": float(int(np.argmax(cs_vote)) == int(np.argmax(ch_key[i]))),
            "chv_top3": topk_overlap(cs_vote, ch_key[i], k=3),
            "chv_rho": float(spearmanr(cs_vote, ch_key[i]).statistic),
            "pa_aup": aup(patch_score.reshape(-1), patch_key[i].transpose(1, 0).reshape(-1), top_k=3),
            "pa_top3": topk_overlap(patch_score.reshape(-1), patch_key[i].transpose(1, 0).reshape(-1), k=3),
        })
        imp_all.append(mag.astype(np.float32))
        sel_all.append(sel)
        cs_all.append(cs.astype(np.float32))
        csv_all.append(cs_vote)
        ps_all.append(patch_score)
        if (i + 1) % 50 == 0:
            print(f"{name} {i+1}/{N} {time.time()-t0:.0f}s cov={np.mean(cov_all):.3f}",
                  flush=True)

    summary = {m: {**stats([r[m] for r in rows]),
                   "ci95": bootstrap_ci([r[m] for r in rows])} for m in rows[0]}
    summary.update({"ckpt": args.ckpt, "fe": args.fe, "P": args.P, "seed": args.seed,
                    "n_days": int(N), "n_regions": int(key_flat.shape[1]),
                    "shape": [int(C), int(Fb), int(Tb)],
                    "coverage": stats(cov_all),
                    "wall_s": round(time.time() - t0, 1)})
    vi = ad.feature_cols.index("p_vol20") if "p_vol20" in ad.feature_cols else 0
    arrays = dict(ctx=ctx, dates=np.asarray(ad.dates)[ctx], y=np.asarray(ad.target)[ctx],
                  vol=np.asarray(ad.cont[ctx, vi, -1]), base=base,
                  imp=np.asarray(imp_all, dtype=np.float32),
                  sel=np.asarray(sel_all, dtype=np.int16), ch_score=np.asarray(cs_all),
                  ch_vote=np.asarray(csv_all, dtype=np.float32),
                  patch_score=np.asarray(ps_all, dtype=np.float32),
                  channel_key=channel_key, patch_key=patch_key, region_key=eff,
                  coverage=np.asarray(cov_all),
                  **{f"perday_{m}": np.asarray([r[m] for r in rows]) for m in rows[0]})
    save_run(name, summary, arrays)
    print({m: round(summary[m]["mean"], 4) for m in rows[0]}, flush=True)


if __name__ == "__main__":
    main()
