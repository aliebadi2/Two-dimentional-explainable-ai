"""Hand-crafted confidence rules for the exact-occlusion budget."""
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
from run_router import CL, W, arbitrate  # noqa: E402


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
    agree = np.zeros(N)
    margin = np.zeros(N)
    for i in range(N):
        tops = [int(np.argmax(np.asarray(z[k]["ch_score"])[i])) for k in CL]
        agree[i] = np.max(np.bincount(tops, minlength=C))
        s = np.sort(fused[i])[::-1]
        margin[i] = s[0] - s[1]
    qv = np.quantile(vol, [1/3, 2/3])
    qb = np.quantile(np.abs(base), [1/3, 2/3])
    qm = np.quantile(margin, [1/3, 2/3])
    rules = {
        "agree>=4": lambda i: 1 if agree[i] >= 4 else (3 if agree[i] == 3 else (5 if agree[i] == 2 else 8)),
        "agree>=5": lambda i: 1 if agree[i] >= 5 else (3 if agree[i] >= 4 else (5 if agree[i] >= 3 else 8)),
        "conf_high": lambda i: 1 if np.abs(base[i]) >= qb[1] else (3 if np.abs(base[i]) >= qb[0] else (5 if vol[i] <= qv[1] else 8)),
        "margin_high": lambda i: 1 if margin[i] >= qm[1] else (3 if margin[i] >= qm[0] else (5 if agree[i] >= 3 else 8)),
        "agree_or_conf": lambda i: 1 if (agree[i] >= 4 and np.abs(base[i]) >= qb[0]) else (3 if agree[i] >= 3 else (5 if np.abs(base[i]) >= qb[0] else 8)),
    }
    out = {}
    for name, fn in rules.items():
        ks = np.array([fn(i) for i in range(N)], dtype=int)
        out[name] = {
            "all": arbitrate(fused, imp, key, key_ch, ks),
            "2026": arbitrate(fused[years == 2026], imp[years == 2026],
                              key[years == 2026], key_ch[years == 2026],
                              ks[years == 2026]),
            "mean_budget": float(np.mean(ks) + 1)}
        print(name, out[name], flush=True)
    (HERE / "results" / "rule_router_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
