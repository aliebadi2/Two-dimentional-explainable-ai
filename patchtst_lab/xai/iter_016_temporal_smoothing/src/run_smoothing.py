"""Temporal smoothing of the CL channel selector."""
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


def metrics(score, key):
    rows = [{"aup": aup(score[i], key[i], 3),
             "top1": float(np.argmax(score[i]) == np.argmax(key[i])),
             "top3": topk_overlap(score[i], key[i], 3)} for i in range(len(key))]
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


def hierarchy(score, imp, key, key_ch):
    N, C = score.shape
    rows = []
    for i in range(N):
        c_true = int(np.argmax(key_ch[i])); c_sel = int(np.argmax(score[i]))
        b_true = int(np.argmax(np.abs(key[i, c_true])))
        b_sel = int(np.argmax(imp[i, c_sel]))
        rows.append({"triple": float(c_sel == c_true and b_sel == b_true),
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

    df = pd.DataFrame(fused)
    out = {"arms": {}}
    # trailing moving average
    for w in (1, 2, 3, 5, 7):
        sm = df.rolling(window=w, min_periods=1).mean().to_numpy()
        rec = {"channel": {}, "hierarchy": {}}
        for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
            rec["channel"][split] = metrics(sm[mask], key_ch[mask])
            rec["hierarchy"][split] = hierarchy(sm[mask], imp[mask], key[mask], key_ch[mask])
        out["arms"][f"ma{w}"] = rec
        print(f"ma{w}", {k: round(v, 3) for k, v in rec["channel"]["all"].items()},
              "triple", round(rec["hierarchy"]["all"]["triple"], 3), flush=True)
    # exponential smoothing
    for a in (0.5, 0.7, 0.9):
        sm = df.ewm(alpha=a, adjust=False).mean().to_numpy()
        rec = {"channel": {}, "hierarchy": {}}
        for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
            rec["channel"][split] = metrics(sm[mask], key_ch[mask])
            rec["hierarchy"][split] = hierarchy(sm[mask], imp[mask], key[mask], key_ch[mask])
        out["arms"][f"ewm{a}"] = rec
        print(f"ewm{a}", {k: round(v, 3) for k, v in rec["channel"]["all"].items()},
              "triple", round(rec["hierarchy"]["all"]["triple"], 3), flush=True)
    (HERE / "results" / "smoothing_results.json").write_text(json.dumps(out, indent=2),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
