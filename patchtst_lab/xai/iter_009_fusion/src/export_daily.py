"""Export one row per day for the final hierarchy."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    N = len(key)
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    base = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp = np.asarray(sx["imp"]).reshape(N, 42, 17)
    k32 = np.asarray(sx["region_key"]).reshape(N, 42, 17)
    rows = []
    for i in range(N):
        c_true = int(np.argmax(key[i])); c_sel = int(np.argmax(fused[i]))
        b_true = int(np.argmax(np.abs(k32[i, c_true])))
        b_sel = int(np.argmax(imp[i, c_sel]))
        rows.append({
            "date": str(dates[i])[:10],
            "y_bp": float(z["snapshot"]["y"][i]) * 1e4,
            "base_bp": float(base[i]) * 1e4,
            "true_channel": names[c_true],
            "selected_channel": names[c_sel],
            "channel_top1": int(c_sel == c_true),
            "channel_top3": int(c_true in np.argsort(-fused[i])[:3]),
            "true_band": b_true,
            "selected_band": b_sel,
            "band_top1": int(b_sel == b_true),
            "triple": int(c_sel == c_true and b_sel == b_true),
            "ch_aup": aup(fused[i], key[i], 3),
            "ch_top3_overlap": topk_overlap(fused[i], key[i], 3),
            **{f"cl_{k}_top1": names[int(np.argmax(v["ch_score"][i]))] for k, v in z.items()},
        })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results" / "daily_final.csv", index=False)
    print(df.shape)
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
