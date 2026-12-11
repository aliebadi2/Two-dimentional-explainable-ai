"""Joint channel x band scoring rules for the hierarchy."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "src"))
from metrics import aup, topk_overlap  # noqa: E402

CL = {
    "snapshot": "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "4-day": "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "8-day": "cl_cv_fold10_scope8_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "16-day": "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "32-day": "cl_cv_fold10_scope32_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "48-day": "cl_cv_fold10_scope48_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
}
W = {"snapshot": 0.2663923934179096, "4-day": 0.12863751013602473,
     "8-day": 0.13440331235192235, "16-day": 0.1770293604337445,
     "32-day": 0.10453910996335151, "48-day": 0.18899831369704723}


def cell_metrics(score, key, key_ch):
    """score: (N,C,B); key: region key; key_ch: exact channel key."""
    N, C, B = score.shape
    rows = []
    for i in range(N):
        s = score[i].reshape(-1); k = np.abs(key[i]).reshape(-1)
        top = np.argsort(-s)[:3]
        true = np.argsort(-k)[:3]
        c_true = int(np.argmax(key_ch[i]))
        b_true = int(np.argmax(np.abs(key[i, c_true])))
        c_top = int(top[0] // B)
        b_top = int(top[0] % B)
        band_in_true = score[i, c_true]
        rows.append({
            "cell_top1": float(top[0] == true[0]),
            "cell_top3": len(set(top.tolist()) & set(true.tolist())) / 3,
            "cell_aup": aup(s, k, top_k=3),
            "channel_top1": float(c_top == c_true),
            "channel_top3": len(set((top // B).tolist()) & set(np.argsort(-key_ch[i])[:3].tolist())) / 3,
            "band_given_channel": float(np.argmax(band_in_true) == b_true),
        })
    return {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}


def hierarchy_baseline(ch_score, imp, key, key_ch):
    N, C, B = imp.shape
    rows = []
    for i in range(N):
        c_true = int(np.argmax(key_ch[i]))
        c_sel = int(np.argmax(ch_score[i]))
        b_true = int(np.argmax(np.abs(key[i, c_true])))
        b_sel = int(np.argmax(imp[i, c_sel]))
        rows.append({"cell_top1": float(c_sel == c_true and b_sel == b_true),
                     "channel_top1": float(c_sel == c_true),
                     "band_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan})
    return {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    N, C = key_ch.shape
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp = np.asarray(sx["imp"]).reshape(N, C, 17)
    key = np.asarray(sx["region_key"]).reshape(N, C, 17)

    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    ch_rank = np.vstack([rankdata(fused[i]) / C for i in range(N)])   # 0..1, high good
    bd_rank = np.stack([np.argsort(np.argsort(imp[i], axis=1), axis=1) / 16.0
                        for i in range(N)])                             # 0..1 within channel

    rules = {}
    eps = 1e-9
    rules["product"] = ch_rank[:, :, None] * bd_rank
    rules["rank_sum"] = ch_rank[:, :, None] + bd_rank
    rules["harmonic"] = (2 * ch_rank[:, :, None] * bd_rank /
                         (ch_rank[:, :, None] + bd_rank + eps))
    rules["min"] = np.minimum(ch_rank[:, :, None], bd_rank)
    for a in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75):
        rules[f"weighted_product_a{a}"] = (ch_rank[:, :, None] ** a) * (bd_rank ** (1 - a))
        rules[f"weighted_sum_a{a}"] = a * ch_rank[:, :, None] + (1 - a) * bd_rank
    # Borda using raw ranks (channel 1..42, band 1..17), both higher is better
    ch_borda = np.stack([rankdata(fused[i]) for i in range(N)])
    bd_borda = np.stack([np.argsort(np.argsort(imp[i], axis=1), axis=1) + 1
                         for i in range(N)])
    rules["borda"] = ch_borda[:, :, None] + bd_borda

    out = {"hierarchy_baseline": hierarchy_baseline(fused, imp, key, key_ch),
           "sx_alone": cell_metrics(imp, key, key_ch),
           "rules": {}}
    for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
        out["hierarchy_baseline"][split] = hierarchy_baseline(fused[mask], imp[mask], key[mask], key_ch[mask])
        out["sx_alone"][split] = cell_metrics(imp[mask], key[mask], key_ch[mask])
    for name, sc in rules.items():
        rec = {"all": cell_metrics(sc, key, key_ch)}
        rec["2026"] = cell_metrics(sc[years == 2026], key[years == 2026], key_ch[years == 2026])
        out["rules"][name] = rec
        print(name, {k: round(v, 3) for k, v in rec["all"].items()
                     if k in ("cell_top1", "cell_top3", "cell_aup", "channel_top1")}, flush=True)
    (HERE / "results" / "joint_score_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("hierarchy", out["hierarchy_baseline"])
    print("sx alone", out["sx_alone"])


if __name__ == "__main__":
    main()
