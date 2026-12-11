"""Confidence and oracle checks for the multi-scope CL selector."""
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

FILES = {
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
    return {"aup": aup(score, key, top_k=3),
            "top1": float(np.argmax(score) == np.argmax(key)),
            "top3": topk_overlap(score, key, k=3)}


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in FILES.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    N = len(key)
    sc = {k: np.asarray(v["ch_score"]) for k, v in z.items()}
    ranks = {k: np.vstack([rankdata(v[i]) for i in range(N)]) for k, v in sc.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    out = {"agreement": {}, "oracle": {}, "median": {}}
    top1 = np.stack([np.argmax(sc[k], axis=1) for k in FILES], axis=1)
    agree = np.array([np.max(np.bincount(top1[i], minlength=42)) for i in range(N)])
    for a in range(1, 7):
        m = agree == a
        if not m.any():
            continue
        out["agreement"][f"agree_{a}"] = {
            "n": int(m.sum()),
            "snapshot": {k: float(np.mean([metrics(sc["snapshot"][i], key[i])[k] for i in np.where(m)[0]])) for k in ("aup", "top1", "top3")},
            "fused": {k: float(np.mean([metrics(fused[i], key[i])[k] for i in np.where(m)[0]])) for k in ("aup", "top1", "top3")},
        }
    # oracle: per day choose the individual CL scope with best AUP
    oracle_rows = []
    for i in range(N):
        vals = [metrics(sc[k][i], key[i]) for k in FILES]
        best = max(vals, key=lambda r: r["aup"])
        oracle_rows.append(best)
    out["oracle"] = {k: float(np.mean([r[k] for r in oracle_rows])) for k in oracle_rows[0]}
    # median rank ensemble
    med = np.median(np.stack([ranks[k] for k in FILES], axis=2), axis=2)
    out["median"] = {"all": {k: float(np.mean([metrics(med[i], key[i])[k] for i in range(N)])) for k in ("aup", "top1", "top3")}}
    for split, mask in (("2025", years == 2025), ("2026", years == 2026)):
        out["median"][split] = {k: float(np.mean([metrics(med[i], key[i])[k] for i in np.where(mask)[0]])) for k in ("aup", "top1", "top3")}
    (HERE / "results" / "selector_confidence.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
