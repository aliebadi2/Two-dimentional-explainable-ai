"""Regime breakdown of the final fused selector + SX hierarchy."""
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


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    N = len(key)
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp = np.asarray(sx["imp"]).reshape(N, 42, 17)
    key32 = np.asarray(sx["region_key"]).reshape(N, 42, 17)
    base = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    vol = np.asarray(z["snapshot"]["vol"])
    rows = []
    for i in range(N):
        c_true = int(np.argmax(key[i])); c_sel = int(np.argmax(fused[i]))
        b_sel = int(np.argmax(imp[i, c_sel])); b_true = int(np.argmax(np.abs(key32[i, c_true])))
        rows.append({"ch_aup": aup(fused[i], key[i], 3),
                     "ch_top1": float(c_sel == c_true),
                     "ch_top3": topk_overlap(fused[i], key[i], 3),
                     "triple": float(c_sel == c_true and b_sel == b_true),
                     "loc": float(b_sel == b_true) if c_sel == c_true else np.nan})
    r = {m: np.asarray([x[m] for x in rows]) for m in rows[0]}
    qv = np.quantile(vol, [1/3, 2/3]); qb = np.quantile(np.abs(base), [1/3, 2/3])
    groups = {"all": np.ones(N, bool), "2025": years == 2025, "2026": years == 2026,
              "pred_up": base > 0, "pred_down": base <= 0,
              "vol_low": vol <= qv[0], "vol_high": vol >= qv[1],
              "conf_low": np.abs(base) <= qb[0], "conf_high": np.abs(base) >= qb[1]}
    out = {}
    for g, mask in groups.items():
        out[g] = {"n": int(mask.sum())}
        for m in r:
            x = r[m][mask]; x = x[np.isfinite(x)]
            out[g][m] = float(np.mean(x)) if len(x) else float("nan")
    (HERE / "results" / "final_regimes.json").write_text(json.dumps(out, indent=2),
                                                          encoding="utf-8")
    for g, v in out.items():
        print(g, {m: round(v[m], 3) for m in ("ch_aup", "ch_top1", "triple", "loc")})


if __name__ == "__main__":
    main()
