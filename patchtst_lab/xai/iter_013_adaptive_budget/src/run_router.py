"""Confidence-routed exact-occlusion budget for the hierarchy."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, entropy as sentropy
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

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
FEATURES = ["agreement", "abs_base", "vol", "top1_margin", "top3_margin", "rank_entropy"]


def arbitrate(fused, imp, key, key_ch, ks, m=1):
    """ks: per-day k. Returns triple, channel top1, band, budget."""
    N = len(ks)
    rows = []
    for i in range(N):
        k = int(ks[i])
        c_true = int(np.argmax(key_ch[i]))
        b_true = int(np.argmax(np.abs(key[i, c_true])))
        chans = np.argsort(-fused[i])[:k]
        c_sel = int(chans[np.argmax(np.abs(key_ch[i, chans]))])
        bands = np.argsort(-imp[i, c_sel])[:m]
        b_sel = int(bands[np.argmax(np.abs(key[i, c_sel, bands]))])
        rows.append({
            "triple": float(c_sel == c_true and b_sel == b_true),
            "channel_top1": float(c_sel == c_true),
            "band_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan,
            "budget": float(k + m),
        })
    return {mm: float(np.nanmean([r[mm] for r in rows])) for mm in rows[0]}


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
    base = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    vol = np.asarray(z["snapshot"]["vol"])

    # features
    agree = np.zeros(N)
    top1_margin = np.zeros(N)
    top3_margin = np.zeros(N)
    rank_ent = np.zeros(N)
    for i in range(N):
        tops = [int(np.argmax(np.asarray(z[k]["ch_score"])[i])) for k in CL]
        agree[i] = np.max(np.bincount(tops, minlength=C))
        s = np.sort(fused[i])[::-1]
        top1_margin[i] = s[0] - s[1]
        top3_margin[i] = s[0] - s[2]
        p = fused[i] / (fused[i].sum() + 1e-12)
        rank_ent[i] = sentropy(p)
    X = np.stack([agree, np.abs(base), vol, top1_margin, top3_margin, rank_ent], axis=1)
    y = np.array([int(np.argmax(fused[i]) == np.argmax(key_ch[i])) for i in range(N)])
    m25, m26 = years == 2025, years == 2026

    out = {"features": FEATURES, "fixed": {}, "routers": {}, "oracle": {}}
    for k in (1, 2, 3, 5, 8):
        ks = np.full(N, k)
        out["fixed"][f"k{k}"] = {
            "all": arbitrate(fused, imp, key, key_ch, ks),
            "2026": arbitrate(fused[m26], imp[m26], key[m26], key_ch[m26], ks[m26])}
    # oracle: smallest k containing the exact channel
    oracle_ks = np.ones(N, dtype=int)
    for i in range(N):
        c_true = int(np.argmax(key_ch[i]))
        order = np.argsort(-fused[i])
        pos = int(np.where(order == c_true)[0][0]) + 1
        oracle_ks[i] = min(max(pos, 1), 8)
    out["oracle"] = {
        "all": arbitrate(fused, imp, key, key_ch, oracle_ks),
        "2026": arbitrate(fused[m26], imp[m26], key[m26], key_ch[m26], oracle_ks[m26]),
        "mean_k": float(np.mean(oracle_ks)),
        "mean_k_2026": float(np.mean(oracle_ks[m26]))}

    # learned routers
    for name, clf in (("logistic", LogisticRegression(C=0.5, max_iter=2000)),
                      ("tree", DecisionTreeClassifier(max_depth=3, random_state=0))):
        clf.fit(X[m25], y[m25])
        p = clf.predict_proba(X)[:, 1]
        for qname, qs in (("quartile", [0.75, 0.5, 0.25]),
                          ("tertile", [2/3, 1/3])):
            th = np.quantile(p[m25], qs)
            ks = np.full(N, 8, dtype=int)
            ks[p >= th[0]] = 1
            ks[(p >= th[1]) & (p < th[0])] = 3
            if qname == "quartile":
                ks[(p >= th[2]) & (p < th[1])] = 5
            out["routers"][f"{name}|{qname}"] = {
                "all": arbitrate(fused, imp, key, key_ch, ks),
                "2026": arbitrate(fused[m26], imp[m26], key[m26], key_ch[m26], ks[m26]),
                "mean_budget": float(np.mean(ks) + 1),
                "mean_budget_2026": float(np.mean(ks[m26]) + 1)}
            print(name, qname, out["routers"][f"{name}|{qname}"], flush=True)
    (HERE / "results" / "router_results.json").write_text(json.dumps(out, indent=2),
                                                          encoding="utf-8")
    print("fixed k1", out["fixed"]["k1"])
    print("fixed k8", out["fixed"]["k8"])
    print("oracle", out["oracle"])


if __name__ == "__main__":
    main()
