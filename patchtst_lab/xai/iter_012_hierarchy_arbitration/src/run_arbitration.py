"""Candidate pools with exact occlusion arbitration for the hierarchy."""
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


def metrics(score, key):
    rows = [{"aup": aup(score[i], key[i], 3),
             "top1": float(np.argmax(score[i]) == np.argmax(key[i])),
             "top3": topk_overlap(score[i], key[i], 3)} for i in range(len(key))]
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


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

    out = {"grid": [], "baselines": {}}
    # Baselines
    out["baselines"]["hierarchy"] = {}
    out["baselines"]["sx_alone"] = {}
    for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
        h_rows, s_rows = [], []
        for i in np.where(mask)[0]:
            c_true = int(np.argmax(key_ch[i]))
            c_sel = int(np.argmax(fused[i]))
            b_true = int(np.argmax(np.abs(key[i, c_true])))
            b_sel = int(np.argmax(imp[i, c_sel]))
            h_rows.append({"triple": float(c_sel == c_true and b_sel == b_true),
                           "channel_top1": float(c_sel == c_true),
                           "band_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan})
            s_rows.append({"region_top1": float(int(np.argmax(imp[i].reshape(-1))) ==
                                                int(np.argmax(np.abs(key[i]).reshape(-1)))),
                           "region_top3": topk_overlap(imp[i].reshape(-1),
                                                       np.abs(key[i]).reshape(-1), 3)})
        out["baselines"]["hierarchy"][split] = {
            m: float(np.nanmean([r[m] for r in h_rows])) for m in h_rows[0]}
        out["baselines"]["sx_alone"][split] = {
            m: float(np.nanmean([r[m] for r in s_rows])) for m in s_rows[0]}

    # Candidate pools
    for k in (1, 2, 3, 5):
        for m in (1, 2, 3, 5):
            rows = []
            for i in range(N):
                c_true = int(np.argmax(key_ch[i]))
                b_true = int(np.argmax(np.abs(key[i, c_true])))
                chans = np.argsort(-fused[i])[:k]
                pool = []
                for c in chans:
                    bands = np.argsort(-imp[i, c])[:m]
                    pool.extend((int(c), int(b)) for b in bands)
                pool = list(dict.fromkeys(pool))
                vals = [abs(key[i, c, b]) for c, b in pool]
                order = np.argsort(-np.asarray(vals))
                sel = pool[order[0]] if len(order) else (int(chans[0]), int(np.argmax(imp[i, chans[0]])))
                c_sel, b_sel = sel
                global_top = int(np.argmax(np.abs(key[i]).reshape(-1)))
                rows.append({
                    "triple": float(c_sel == c_true and b_sel == b_true),
                    "region_top1": float(int(c_sel * 17 + b_sel) == global_top),
                    "region_top3": (
                        len(set([c * 17 + b for c, b in [pool[j] for j in order[:3]]]) &
                            set(np.argsort(-np.abs(key[i]).reshape(-1))[:3].tolist())) / 3),
                    "channel_top1": float(c_sel == c_true),
                    "band_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan,
                    "pool_size": float(len(pool)),
                })
            rec = {"k": k, "m": m, "pool": int(np.mean([r["pool_size"] for r in rows]))}
            for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
                rec[split] = {mm: float(np.nanmean([r[mm] for r, keep in zip(rows, mask) if keep]))
                              for mm in rows[0] if mm != "pool_size"}
            out["grid"].append(rec)
            print(f"k={k} m={m} pool={rec['pool']}", 
                  {mm: round(rec['all'][mm], 3) for mm in rec['all']}, flush=True)
    (HERE / "results" / "arbitration_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("hierarchy", out["baselines"]["hierarchy"])
    print("sx alone", out["baselines"]["sx_alone"])


if __name__ == "__main__":
    main()
