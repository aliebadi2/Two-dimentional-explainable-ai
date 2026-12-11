"""Learn a better channel selector from multiple ContraLSP scopes.

Train on 2025, test on 2026. The test year is never used for fitting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge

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


def metrics(score, key):
    rows = []
    for i in range(len(score)):
        rows.append({"aup": aup(score[i], key[i], top_k=3),
                     "top1": float(np.argmax(score[i]) == np.argmax(key[i])),
                     "top3": topk_overlap(score[i], key[i], k=3)})
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in FILES.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    m25, m26 = years == 2025, years == 2026
    N, C = key.shape
    scores = {k: np.asarray(v["ch_score"]) for k, v in z.items()}
    ranks = {k: np.vstack([rankdata(v[i]) for i in range(N)]) for k, v in scores.items()}
    feats = np.stack([ranks[k] for k in FILES], axis=2)      # (N,C,6)

    out = {"individual": {}, "equal": {}, "random_search": {}, "learned": {}}
    for k, v in scores.items():
        out["individual"][k] = {"all": metrics(v, key),
                                "2025": metrics(v[m25], key[m25]),
                                "2026": metrics(v[m26], key[m26])}
    combos = {
        "snap+4+16": ["snapshot", "4-day", "16-day"],
        "snap+4+8+16": ["snapshot", "4-day", "8-day", "16-day"],
        "snap+4+8+16+32": ["snapshot", "4-day", "8-day", "16-day", "32-day"],
        "all": list(FILES),
    }
    for name, keys in combos.items():
        sc = sum(ranks[k] for k in keys)
        out["equal"][name] = {"2025": metrics(sc[m25], key[m25]),
                              "2026": metrics(sc[m26], key[m26])}

    # random Dirichlet search fitted on 2025, tested on 2026
    rng = np.random.default_rng(0)
    best = None
    for _ in range(3000):
        w = rng.dirichlet(np.ones(len(FILES)))
        sc = sum(w[i] * ranks[k] for i, k in enumerate(FILES))
        m = metrics(sc[m25], key[m25])
        if best is None or m["aup"] > best["2025"]["aup"]:
            best = {"w": dict(zip(FILES, w.tolist())), "2025": m,
                    "2026": metrics(sc[m26], key[m26])}
    out["random_search"] = best

    # supervised selectors, fit on 2025, test 2026
    X = feats[m25].reshape(-1, len(FILES))
    y_top1 = np.zeros((m25.sum(), C), dtype=int)
    for i, idx in enumerate(np.where(m25)[0]):
        y_top1[i, np.argmax(key[idx])] = 1
    y_cont = np.abs(key[m25]).reshape(-1)
    X26 = feats[m26].reshape(-1, len(FILES))
    key26 = key[m26]
    for name, model in (
            ("logistic", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
            ("ridge", Ridge(alpha=10.0))):
        if name == "logistic":
            model.fit(X, y_top1.ravel())
            pred = model.predict_proba(X26)[:, 1].reshape(-1, C)
        else:
            model.fit(X, y_cont)
            pred = model.predict(X26).reshape(-1, C)
        out["learned"][name] = {
            "coef": dict(zip(FILES, np.asarray(model.coef_).ravel().tolist())),
            "2026": metrics(pred, key26),
        }
        # also 2025 in-sample for reference
        X25 = feats[m25].reshape(-1, len(FILES))
        if name == "logistic":
            p25 = model.predict_proba(X25)[:, 1].reshape(-1, C)
        else:
            p25 = model.predict(X25).reshape(-1, C)
        out["learned"][name]["2025_in_sample"] = metrics(p25, key[m25])

    (HERE / "results" / "selector_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    for group in ("individual", "equal", "learned"):
        print("==", group)
        print(json.dumps(out[group], indent=2))
    print("random", out["random_search"])


if __name__ == "__main__":
    main()
