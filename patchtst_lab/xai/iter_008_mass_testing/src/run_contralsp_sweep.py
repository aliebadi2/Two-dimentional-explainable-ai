"""ContraLSP hyperparameter and scope sweep on 100 days."""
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
from contralsp import ContraLSP, ChannelSpace42
from metrics import aup, topk_overlap, spearman

OUT = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "artifacts" / "cv_fold10.pt"


class TailGrid:
    def __init__(self, adapter, days):
        self.adapter = adapter
        self.days = days
        self.n_price = len(adapter.feature_cols)
        self.n_aux = 0
        self.n_spectral = self.n_price
        self.aux_excluded = []

    def windows(self, adapter, ctx):
        x = adapter.cont[np.asarray(ctx, dtype=int)][:, :, -self.days:]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1)))


def make_tail_score_fn(adapter, days):
    def score_fn(W, idx):
        idx = np.asarray(idx, dtype=int) if not torch.is_tensor(idx) else idx.detach().cpu().numpy()
        if len(idx) == 1 and len(W) > 1:
            idx = np.full(len(W), int(idx[0]), dtype=int)
        w = W if torch.is_tensor(W) else torch.as_tensor(W, dtype=torch.float32)
        cont = adapter.cont_t[idx].clone()          # gradient-preserving
        cont[:, :, -days:] = w.permute(0, 2, 1)
        return adapter.score_grad(cont, adapter.disc_t[idx], idx)
    return score_fn


def grade(mask, ch_key, pa_key, days):
    N = len(mask)
    nb = days // 4
    ch = mask.mean(axis=1)
    pa = mask.reshape(N, nb, 4, -1).sum(axis=(2, 3))
    pk = pa_key[:, :, -nb:].sum(axis=1)
    rows = []
    for i in range(N):
        rows.append({
            "ch_aup": aup(ch[i], ch_key[i], top_k=3),
            "ch_top3": topk_overlap(ch[i], ch_key[i], 3),
            "ch_rho": spearman(ch[i], ch_key[i]),
            "pa_aup": aup(pa[i], pk[i], top_k=min(3, nb)),
            "pa_top3": topk_overlap(pa[i], pk[i], min(3, nb)),
            "pa_rho": spearman(pa[i], pk[i]),
        })
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}, rows


def main():
    keys = np.load(OUT / "keys100.npz", allow_pickle=True)
    ctx = keys["ctx"]
    ch_key = keys["channel"]
    pa_key = keys["patch"]
    ad = Adapter(CKPT)
    N = len(ctx)

    base = dict(alpha=1.0, beta=1.0, delta=0.5, margin=1.0, lr=0.01,
                epochs=200, hidden=64, mu_init=0.5)
    runs = [("baseline", {}, 48)]
    for name, key, vals in [
        ("alpha", "alpha", [0.5, 2.0]), ("beta", "beta", [0.5, 2.0]),
        ("delta", "delta", [0.1, 1.0]), ("margin", "margin", [0.5, 2.0]),
        ("lr", "lr", [0.005, 0.02]), ("epochs", "epochs", [100, 400]),
        ("hidden", "hidden", [32, 128]), ("mu", "mu_init", [2.0]),
    ]:
        for v in vals:
            runs.append((f"{name}={v}", {key: v}, 48))
    for d in (4, 8, 16, 32):
        runs.append((f"scope={d}", {}, d))

    summary, perday = {}, {}
    for name, over, days in runs:
        cfg = dict(base); cfg.update(over)
        print(f"\n=== {name} {cfg} days={days}", flush=True)
        t0 = time.time()
        cl = ContraLSP(ad, {}, channels=TailGrid(ad, days),
                       score_fn=make_tail_score_fn(ad, days))
        out = cl.fit(ctx, epochs=int(cfg["epochs"]), lr=float(cfg["lr"]),
                     alpha=float(cfg["alpha"]), beta=float(cfg["beta"]),
                     delta=float(cfg["delta"]), margin=float(cfg["margin"]),
                     hidden=int(cfg["hidden"]), mu_init=float(cfg["mu_init"]),
                     nec_weight=1.0, tau_nec=0.5, seed=0, tag=f":{name}", verbose=False)
        m = out["metrics"]
        g, rows = grade(out["mask"], ch_key, pa_key, days)
        summary[name] = {"cfg": cfg, "days": days,
                         "mask_mean": m["mask_mean"],
                         "kept_per_day": m["mask_kept_cells_per_day"],
                         "preservation": m["preservation_rmse"],
                         "nec_gap": m["necessity_gap"],
                         "wall_s": round(time.time() - t0, 1), **g}
        for k in ["ch_aup", "ch_top3", "ch_rho", "pa_aup", "pa_top3", "pa_rho"]:
            perday[f"{name}__{k}"] = np.asarray([r[k] for r in rows])
        print(name, {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in summary[name].items() if k != "cfg"}, flush=True)

    (OUT / "contralsp_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "contralsp_perday.npz", **perday)
    print("saved", OUT / "contralsp_sweep.json")


if __name__ == "__main__":
    main()
