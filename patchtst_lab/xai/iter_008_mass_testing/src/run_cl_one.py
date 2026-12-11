"""One faithful ContraLSP run (snapshot, last patch, or tail scope)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS, ckpt_path, load_keys, save_run, stats, bootstrap_ci  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from adapter import Adapter  # noqa: E402
from contralsp_fast import FastContraLSP as ContraLSP  # noqa: E402
from snapshot_grid import SnapshotGrid42, make_score_fn  # noqa: E402
from test_snapshot_arms import PatchGrid42, make_patch_score_fn  # noqa: E402
from metrics import aup, topk_overlap, spearman  # noqa: E402


class TailGrid:
    def __init__(self, adapter, days):
        self.adapter = adapter
        self.days = days

    def windows(self, adapter, ctx):
        x = adapter.cont[np.asarray(ctx, dtype=int)][:, :, -self.days:]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1)))


def make_tail_score_fn(adapter, days):
    def score_fn(W, idx):
        idx = (idx.detach().cpu().numpy() if torch.is_tensor(idx)
               else np.asarray(idx, dtype=int))
        if len(idx) == 1 and len(W) > 1:
            idx = np.full(len(W), int(idx[0]), dtype=int)
        w = W if torch.is_tensor(W) else torch.as_tensor(W, dtype=torch.float32)
        cont = adapter.cont_t[idx].clone()
        cont[:, :, -days:] = w.permute(0, 2, 1)
        return adapter.score_grad(cont, adapter.disc_t[idx], idx)
    return score_fn


def slug(args):
    extra = ""
    if args.nec_weight != 1.0:
        extra += f"_nec{args.nec_weight}"
    if args.tau_nec != 0.5:
        extra += f"_tau{args.tau_nec}"
    return (f"cl_{args.ckpt}_{args.mode}{args.days if args.mode == 'scope' else ''}"
            f"_a{args.alpha}_b{args.beta}_d{args.delta}_m{args.margin}"
            f"_lr{args.lr}_ep{args.epochs}_h{args.hidden}_mu{args.mu_init}"
            f"{extra}_s{args.seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="cv_fold10")
    ap.add_argument("--mode", choices=["snapshot", "lastpatch", "scope"], default="scope")
    ap.add_argument("--days", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--mu_init", type=float, default=0.5)
    ap.add_argument("--nec_weight", type=float, default=1.0)
    ap.add_argument("--tau_nec", type=float, default=0.5)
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

    name = slug(args)
    if (RESULTS / f"{name}.json").exists() and not args.force:
        print(f"[skip] {name}", flush=True)
        return

    keys = load_keys(args.ckpt)
    ctx = np.asarray(keys["ctx"], dtype=int)
    if args.max_days:
        ctx = ctx[: args.max_days]
    channel_key = np.asarray(keys["channel"])[: len(ctx)]
    ad = Adapter(ckpt_path(args.ckpt))

    if args.mode == "snapshot":
        grid = SnapshotGrid42(ad)
        score_fn = make_score_fn(ad)
        key = np.asarray(keys["snapshot"])[: len(ctx)]
        n_patch = 1
    elif args.mode == "lastpatch":
        grid = PatchGrid42(ad)
        score_fn = make_patch_score_fn(ad)
        key = np.asarray(keys["last_patch"])[: len(ctx)]
        n_patch = 4
    else:
        grid = TailGrid(ad, args.days)
        score_fn = make_tail_score_fn(ad, args.days)
        patch_key = np.asarray(keys["patch"])[: len(ctx)]
        n_patch = args.days // 4
        key = patch_key[:, :, -n_patch:].transpose(0, 2, 1)   # (N, n_patch, C)

    print(f"{name}: days={len(ctx)} mode={args.mode}", flush=True)
    cl = ContraLSP(ad, {}, channels=grid, score_fn=score_fn)
    t0 = time.time()
    out = cl.fit(ctx, epochs=args.epochs, lr=args.lr, alpha=args.alpha,
                 beta=args.beta, delta=args.delta, margin=args.margin,
                 hidden=args.hidden, mu_init=args.mu_init,
                 nec_weight=args.nec_weight, tau_nec=args.tau_nec,
                 seed=args.seed, tag=f":{name}", verbose=False)
    mask = np.asarray(out["mask"])
    m = {k: v for k, v in out["metrics"].items() if k != "history"}

    # Scores: mask is (N, T, C) for scope, (N, 1, C) for snapshot,
    # (N, 4, C) for last patch.
    ch_score = mask.mean(axis=1)                            # (N, C)
    per = mask.shape[1] // n_patch
    patch_score = mask.reshape(len(ctx), n_patch, per, -1).sum(axis=2)  # (N, P, C)
    flat_k = 3 if args.mode == "snapshot" else min(3, n_patch)
    rows = []
    for i in range(len(ctx)):
        kflat = np.asarray(key[i]).reshape(-1)
        pflat = patch_score[i].reshape(-1)
        if args.mode == "snapshot":
            aup5 = aup(pflat, kflat, top_k=5)
            aup21 = float("nan")
            time_aup = float("nan")
            time_top3 = float("nan")
        elif args.mode == "lastpatch":
            aup5 = aup(pflat, kflat, top_k=5)
            aup21 = aup(pflat, kflat, top_k=21)
            time_aup = float("nan")
            time_top3 = float("nan")
        else:
            aup5 = float("nan")
            aup21 = float("nan")
            ts = patch_score[i].sum(axis=1)
            tk = np.asarray(key[i]).sum(axis=1)
            time_aup = aup(ts, tk, top_k=min(3, n_patch))
            time_top3 = topk_overlap(ts, tk, k=min(3, n_patch))
        rows.append({
            "aup": aup(pflat, kflat, top_k=flat_k),
            "aup5": aup5,
            "aup21": aup21,
            "time_aup": time_aup,
            "time_top3": time_top3,
            "topk": topk_overlap(pflat, kflat, k=flat_k),
            "rho": spearman(pflat, kflat),
            "ch_aup": aup(ch_score[i], channel_key[i], top_k=3),
            "ch_top1": float(int(np.argmax(ch_score[i])) == int(np.argmax(channel_key[i]))),
            "ch_top3": topk_overlap(ch_score[i], channel_key[i], k=3),
            "ch_rho": float(spearmanr(ch_score[i], channel_key[i]).statistic),
            "pa_aup": aup(pflat, kflat, top_k=flat_k),
            "pa_top3": topk_overlap(pflat, kflat, k=flat_k),
        })
    summary = {mname: {**stats([r[mname] for r in rows]),
                       "ci95": bootstrap_ci([r[mname] for r in rows])}
               for mname in rows[0]}
    summary.update({"ckpt": args.ckpt, "mode": args.mode, "days": args.days,
                    "seed": args.seed,
                    "n_days": int(len(ctx)), "mask_mean": m["mask_mean"],
                    "kept_per_day": m["mask_kept_cells_per_day"],
                    "preservation": m["preservation_rmse"],
                    "necessity_gap": m["necessity_gap"], "blank_gap": m["blank_gap"],
                    "response_std": m["response_std"],
                    "cfg": {k: v for k, v in vars(args).items()
                            if k not in ("force", "threads", "max_days")},
                    "wall_s": round(time.time() - t0, 1)})
    vi = ad.feature_cols.index("p_vol20") if "p_vol20" in ad.feature_cols else 0
    arrays = dict(ctx=ctx, dates=np.asarray(ad.dates)[ctx], y=np.asarray(ad.target)[ctx],
                  vol=np.asarray(ad.cont[ctx, vi, -1]),
                  mask=mask.astype(np.float32), ch_score=ch_score.astype(np.float32),
                  patch_score=patch_score.astype(np.float32),
                  channel_key=channel_key, patch_key=np.asarray(keys["patch"])[: len(ctx)],
                  key=key.astype(np.float32),
                  **{f"perday_{mname}": np.asarray([r[mname] for r in rows])
                     for mname in rows[0]})
    save_run(name, summary, arrays)
    print({mname: round(summary[mname]["mean"], 4) for mname in rows[0]}, flush=True)


if __name__ == "__main__":
    main()
