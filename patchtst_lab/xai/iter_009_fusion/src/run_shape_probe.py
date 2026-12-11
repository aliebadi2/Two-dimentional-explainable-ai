"""Can SX's within-channel shape sharpen the CL channel selector?"""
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

CL_FILES = {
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
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL_FILES.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    m25, m26 = years == 2025, years == 2026
    N = len(key)
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    cl = sum(W[k] * ranks[k] for k in W)
    out = {"beta": {}, "shape_corr": {}}
    for sx_name in ("sx8", "sx32"):
        sx = np.load(SX / f"{'sx_cv_fold10_stft8_4_5x1_4000_s0' if sx_name == 'sx8' else 'sx_cv_fold10_stft32_16_1x4_4000_s0'}.npz",
                     allow_pickle=True)
        imp = np.asarray(sx["imp"]).reshape(N, 42, -1)
        p = imp / (imp.sum(axis=2, keepdims=True) + 1e-12)
        max_share = p.max(axis=2)
        entropy = -(p * np.log(p + 1e-12)).sum(axis=2) / np.log(imp.shape[2])
        for shape_name, shape in (("max_share", max_share), ("neg_entropy", -entropy)):
            sr = np.vstack([rankdata(shape[i]) for i in range(N)])
            out["shape_corr"][f"{sx_name}|{shape_name}"] = float(np.mean(
                [np.corrcoef(sr[i], key[i])[0, 1] for i in range(N)]))
            for beta in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
                comb = cl + beta * sr
                out["beta"][f"{sx_name}|{shape_name}|b{beta}"] = {
                    "2025": metrics(comb[m25], key[m25]),
                    "2026": metrics(comb[m26], key[m26]),
                }
    (HERE / "results" / "shape_probe.json").write_text(json.dumps(out, indent=2),
                                                       encoding="utf-8")
    for k, v in out["beta"].items():
        if k.endswith("b0.0"):
            continue
        print(k, "2026", {m: round(v["2026"][m], 3) for m in ("aup", "top1", "top3")},
              "2025", {m: round(v["2025"][m], 3) for m in ("aup", "top1", "top3")})
    print("shape corr", out["shape_corr"])


if __name__ == "__main__":
    main()
