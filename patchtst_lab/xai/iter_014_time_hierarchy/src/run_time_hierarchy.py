"""Channel x time hierarchy with separate exact arbitration."""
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


def arbitrate(fused, imp, key, key_ch, k, m):
    N = len(fused)
    rows = []
    for i in range(N):
        c_true = int(np.argmax(key_ch[i]))
        t_true = int(np.argmax(np.abs(key[i, c_true])))
        chans = np.argsort(-fused[i])[:k]
        c_sel = int(chans[np.argmax(np.abs(key_ch[i, chans]))])
        times = np.argsort(-imp[i, c_sel])[:m]
        t_sel = int(times[np.argmax(np.abs(key[i, c_sel, times]))])
        rows.append({
            "triple": float(c_sel == c_true and t_sel == t_true),
            "channel_top1": float(c_sel == c_true),
            "time_given_channel": float(t_sel == t_true) if c_sel == c_true else np.nan,
            "budget": float(k + m),
        })
    return {mm: float(np.nanmean([r[mm] for r in rows])) for mm in rows[0]}


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    N, C = key_ch.shape
    sx = np.load(SX / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz", allow_pickle=True)
    imp = np.asarray(sx["imp"]).reshape(N, C, 13)
    key = np.asarray(sx["region_key"]).reshape(N, C, 13)
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)

    out = {"grid": []}
    for k in (1, 2, 3, 5, 8):
        for m in (1, 2, 3):
            rec = {"k": k, "m": m, "budget": k + m}
            for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
                rec[split] = arbitrate(fused[mask], imp[mask], key[mask],
                                       key_ch[mask], k, m)
            out["grid"].append(rec)
            print(f"k={k} m={m} budget={k+m}",
                  {mm: round(rec['all'][mm], 3) for mm in rec['all']}, flush=True)
    (HERE / "results" / "time_hierarchy_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
