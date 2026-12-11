"""Separate arbitration: exact channel choice among CL top-k, exact band choice among SX top-m."""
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
from metrics import topk_overlap  # noqa: E402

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

    out = {"grid": []}
    for k in (1, 2, 3, 5, 8):
        for m in (1, 2, 3, 5):
            rows = []
            for i in range(N):
                c_true = int(np.argmax(key_ch[i]))
                b_true = int(np.argmax(np.abs(key[i, c_true])))
                chans = np.argsort(-fused[i])[:k]
                # exact channel arbitration among the k candidates
                c_sel = int(chans[np.argmax(np.abs(key_ch[i, chans]))])
                bands = np.argsort(-imp[i, c_sel])[:m]
                # exact band arbitration among the m candidates inside c_sel
                b_sel = int(bands[np.argmax(np.abs(key[i, c_sel, bands]))])
                rows.append({
                    "triple": float(c_sel == c_true and b_sel == b_true),
                    "channel_top1": float(c_sel == c_true),
                    "channel_top3": float(c_true in set(np.argsort(-fused[i])[:3].tolist())),
                    "band_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan,
                    "region_top1": float(int(c_sel * 17 + b_sel) ==
                                          int(np.argmax(np.abs(key[i]).reshape(-1)))),
                    "region_top3": (
                        len(set([c_sel * 17 + b for b in bands[:3]]) &
                            set(np.argsort(-np.abs(key[i]).reshape(-1))[:3].tolist())) / 3),
                    "budget": float(k + m),
                })
            rec = {"k": k, "m": m, "budget": k + m}
            for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
                rec[split] = {mm: float(np.nanmean([r[mm] for r, keep in zip(rows, mask) if keep]))
                              for mm in rows[0] if mm != "budget"}
            out["grid"].append(rec)
            print(f"k={k} m={m} budget={k+m}",
                  {mm: round(rec['all'][mm], 3) for mm in rec['all']}, flush=True)
    (HERE / "results" / "arbitration_separate_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
