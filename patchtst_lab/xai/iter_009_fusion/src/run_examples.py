"""Qualitative examples for the final hierarchy."""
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
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    N = len(key)
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp = np.asarray(sx["imp"]).reshape(N, 42, 17)
    key32 = np.asarray(sx["region_key"]).reshape(N, 42, 17)
    best, cl_wrong, sx_wrong = [], [], []
    for i in range(N):
        c_true = int(np.argmax(key[i]))
        c_sel = int(np.argmax(fused[i]))
        b_sel = int(np.argmax(imp[i, c_sel]))
        b_true = int(np.argmax(np.abs(key32[i, c_true])))
        rec = {"date": str(dates[i])[:10], "true_channel": names[c_true],
               "selected_channel": names[c_sel], "true_band": b_true,
               "selected_band": b_sel}
        if c_sel == c_true and b_sel == b_true:
            best.append(rec)
        elif c_sel != c_true and b_sel == int(np.argmax(np.abs(key32[i, c_sel]))):
            cl_wrong.append(rec)
        elif c_sel == c_true and b_sel != b_true:
            sx_wrong.append(rec)
    out = {"best": best[:3], "cl_wrong_local_ok": cl_wrong[:2],
           "selector_ok_local_wrong": sx_wrong[:2]}
    (HERE / "results" / "examples.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
