"""Odd/even holdout for the multi-scope CL selector."""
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


def metrics(score, key):
    rows = [{"aup": aup(score[i], key[i], 3),
             "top1": float(np.argmax(score[i]) == np.argmax(key[i])),
             "top3": topk_overlap(score[i], key[i], 3)} for i in range(len(key))]
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}


def main():
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key = np.asarray(z["snapshot"]["channel_key"])
    N = len(key)
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    idx = np.arange(N)
    out = {}
    for name, train, test in (("odd_train", idx % 2 == 1, idx % 2 == 0),
                              ("even_train", idx % 2 == 0, idx % 2 == 1)):
        rng = np.random.default_rng(0)
        best = None
        for _ in range(2000):
            w = rng.dirichlet(np.ones(len(CL)))
            sc = sum(w[i] * ranks[k] for i, k in enumerate(CL))
            m = metrics(sc[train], key[train])
            if best is None or m["aup"] > best["train"]["aup"]:
                best = {"w": dict(zip(CL, w.tolist())), "train": m,
                        "test": metrics(sc[test], key[test])}
        equal = sum(ranks[k] for k in CL)
        best["equal_test"] = metrics(equal[test], key[test])
        out[name] = best
    (HERE / "results" / "selector_holdout.json").write_text(json.dumps(out, indent=2),
                                                            encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
