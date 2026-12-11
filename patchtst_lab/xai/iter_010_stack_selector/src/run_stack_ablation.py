"""Ablation: CL-only vs CL+SX features for the learned channel selector."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "src"))
from metrics import aup, topk_overlap  # noqa: E402
from run_stack import build_features, FEATURES, metrics, hierarchy  # noqa: E402


def main():
    feats, key, years, base09, sx32, key_region = build_features()
    N, C, F = feats.shape
    m25, m26 = years == 2025, years == 2026
    idx_cl = [FEATURES.index(f) for f in
              ["cl_snap", "cl_4", "cl_8", "cl_16", "cl_32", "cl_48", "cl_top3_votes"]]
    idx_sx = [FEATURES.index(f) for f in
              ["sx8_sum", "sx32_sum", "sx8_best", "sx32_best",
               "sx8_margin", "sx32_margin", "sx8_conc", "sx32_conc"]]
    sets = {"CL_only": idx_cl, "SX_only": idx_sx, "CL+SX": list(range(F))}
    out = {}
    for set_name, cols in sets.items():
        X = feats[:, :, cols].reshape(-1, len(cols))
        X25, X26 = X[np.repeat(m25, C)], X[np.repeat(m26, C)]
        y25 = np.zeros((m25.sum() * C,), dtype=int)
        for i, idx in enumerate(np.where(m25)[0]):
            y25[i * C + np.argmax(key[idx])] = 1
        for mname, model in (
                ("logistic", LogisticRegression(C=0.1, class_weight="balanced",
                                                max_iter=3000)),
                ("rf", RandomForestClassifier(n_estimators=300, max_depth=6,
                                              class_weight="balanced_subsample",
                                              random_state=0, n_jobs=-1))):
            model.fit(X25, y25)
            pred = model.predict_proba(X)[:, 1].reshape(N, C)
            rec = {}
            for split, mask in (("all", np.ones(N, bool)), ("2025", m25), ("2026", m26)):
                rec[split] = metrics(pred[mask], key[mask])
            out[f"{set_name}|{mname}"] = rec
            print(set_name, mname, rec, flush=True)
    (HERE / "results" / "stack_ablation.json").write_text(json.dumps(out, indent=2),
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
