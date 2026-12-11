"""Learned channel selector: stack ContraLLP scopes + SpectralX readouts."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge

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
W09 = {"snapshot": 0.2663923934179096, "4-day": 0.12863751013602473,
       "8-day": 0.13440331235192235, "16-day": 0.1770293604337445,
       "32-day": 0.10453910996335151, "48-day": 0.18899831369704723}

FEATURES = ["cl_snap", "cl_4", "cl_8", "cl_16", "cl_32", "cl_48", "cl_top3_votes",
            "sx8_sum", "sx32_sum", "sx8_best", "sx32_best",
            "sx8_margin", "sx32_margin", "sx8_conc", "sx32_conc"]


def metrics(score, key):
    rows = [{"aup": aup(score[i], key[i], 3),
             "top1": float(np.argmax(score[i]) == np.argmax(key[i])),
             "top3": topk_overlap(score[i], key[i], 3)} for i in range(len(key))]
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


def hierarchy(score, sx, key_ch, key_region):
    rows = []
    N, C = score.shape
    imp = np.asarray(sx["imp"]).reshape(N, C, -1)
    key_r = np.asarray(key_region).reshape(N, C, -1)
    for i in range(N):
        c_true = int(np.argmax(key_ch[i])); c_sel = int(np.argmax(score[i]))
        b_sel = int(np.argmax(imp[i, c_sel])); b_true = int(np.argmax(np.abs(key_r[i, c_true])))
        rows.append({"channel_top1": float(c_sel == c_true),
                     "triple": float(c_sel == c_true and b_sel == b_true),
                     "localization": float(b_sel == b_true) if c_sel == c_true else np.nan})
    return {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]}


def build_features():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    N, C = key.shape
    sx8 = np.load(SX / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz", allow_pickle=True)
    sx32 = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)

    # CL features
    ranks = {}
    for name, v in z.items():
        ch = np.asarray(v["ch_score"])
        ranks[name] = np.vstack([rankdata(ch[i]) / (C - 1) for i in range(N)])
    top3 = np.zeros((N, C), dtype=float)
    for name, v in z.items():
        ch = np.asarray(v["ch_score"])
        for i in range(N):
            top3[i, np.argsort(-ch[i])[:3]] += 1
    top3 /= len(z)

    # SX features
    def sx_feats(sx):
        imp = np.asarray(sx["imp"]).reshape(N, C, -1)
        ch = np.asarray(sx["ch_score"])
        s = np.vstack([rankdata(ch[i]) / (C - 1) for i in range(N)])
        best = imp.max(axis=2)
        b = np.vstack([rankdata(best[i]) / (C - 1) for i in range(N)])
        srt = -np.sort(-imp, axis=2)
        margin = (srt[:, :, 0] - srt[:, :, 1]) / (srt[:, :, 0] + 1e-9)
        p = imp / (imp.sum(axis=2, keepdims=True) + 1e-12)
        ent = -(p * np.log(p + 1e-12)).sum(axis=2) / np.log(imp.shape[2])
        conc = 1.0 - ent
        return s, b, margin, conc

    s8, b8, m8, c8 = sx_feats(sx8)
    s32, b32, m32, c32 = sx_feats(sx32)

    feats = np.stack([ranks["snapshot"], ranks["4-day"], ranks["8-day"],
                      ranks["16-day"], ranks["32-day"], ranks["48-day"], top3,
                      s8, s32, b8, b32, m8, m32, c8, c32], axis=2)
    # iter_009 baseline selector
    base09 = sum(W09[k] * ranks[k] for k in W09)
    return feats, key, years, base09, sx32, np.asarray(sx32["region_key"])


def main():
    feats, key, years, base09, sx32, key_region = build_features()
    N, C, F = feats.shape
    m25, m26 = years == 2025, years == 2026
    X25 = feats[m25].reshape(-1, F); X26 = feats[m26].reshape(-1, F)
    y25_top = np.zeros((m25.sum(), C), dtype=int)
    for i, idx in enumerate(np.where(m25)[0]):
        y25_top[i, np.argmax(key[idx])] = 1
    y25_top = y25_top.reshape(-1)
    y25_cont = np.abs(key[m25]).reshape(-1)

    models = {
        "logistic": LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000),
        "rf": RandomForestClassifier(n_estimators=400, max_depth=7,
                                     class_weight="balanced_subsample",
                                     random_state=0, n_jobs=-1),
        "hgb": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05,
                                              random_state=0),
        "ridge": Ridge(alpha=10.0),
    }
    out = {"features": FEATURES, "models": {}, "baseline_iter009": {}}
    for split, mask in (("all", np.ones(N, bool)), ("2025", m25), ("2026", m26)):
        out["baseline_iter009"][split] = metrics(base09[mask], key[mask])
    for name, model in models.items():
        t0 = time.time()
        if name == "ridge":
            model.fit(X25, y25_cont)
            pred = model.predict(feats.reshape(-1, F)).reshape(N, C)
        else:
            model.fit(X25, y25_top)
            prob = model.predict_proba(feats.reshape(-1, F))[:, 1].reshape(N, C)
            pred = prob
        rec = {}
        for split, mask in (("all", np.ones(N, bool)), ("2025", m25), ("2026", m26)):
            rec[split] = metrics(pred[mask], key[mask])
        rec["hierarchy"] = hierarchy(pred, sx32, key, key_region)
        rec["wall_s"] = round(time.time() - t0, 1)
        out["models"][name] = rec
        print(name, rec, flush=True)
    # feature importance for the tree models
    for name in ("rf",):
        model = models[name]
        out["feature_importance"] = dict(zip(FEATURES, model.feature_importances_.tolist()))
    # simple average of best stack and iter_009 baseline
    best_name = max(out["models"], key=lambda k: out["models"][k]["2026"]["aup"])
    if best_name != "ridge":
        pred = out["models"][best_name].get("pred")
    else:
        pred = None
    if pred is None:
        # recompute quickly for the best model
        model = models[best_name]
        if best_name == "ridge":
            model.fit(X25, y25_cont)
            pred = model.predict(feats.reshape(-1, F)).reshape(N, C)
        else:
            model.fit(X25, y25_top)
            pred = model.predict_proba(feats.reshape(-1, F))[:, 1].reshape(N, C)
    blend = 0.5 * pred + 0.5 * base09
    out["blend_with_iter009"] = {
        split: metrics(blend[mask], key[mask]) for split, mask in
        (("all", np.ones(N, bool)), ("2025", m25), ("2026", m26))}
    out["blend_with_iter009"]["hierarchy"] = hierarchy(blend, sx32, key, key_region)
    (HERE / "results" / "stack_results.json").write_text(json.dumps(out, indent=2),
                                                         encoding="utf-8")
    print("baseline", out["baseline_iter009"])
    print("blend", out["blend_with_iter009"])


if __name__ == "__main__":
    main()
