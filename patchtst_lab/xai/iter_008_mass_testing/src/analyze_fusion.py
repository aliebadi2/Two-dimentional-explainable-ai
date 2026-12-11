"""Fusion of channel (and last-16-day patch) scores from two methods."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS  # noqa: E402
from metrics import aup, topk_overlap  # noqa: E402


def evaluate(ch, key, ks=3):
    N = len(ch)
    vals = {"ch_aup": [], "ch_top1": [], "ch_top3": [], "ch_rho": []}
    for i in range(N):
        vals["ch_aup"].append(aup(ch[i], key[i], top_k=ks))
        vals["ch_top1"].append(float(np.argmax(ch[i]) == np.argmax(key[i])))
        vals["ch_top3"].append(topk_overlap(ch[i], key[i], k=ks))
        vals["ch_rho"].append(spearmanr(ch[i], key[i]).statistic)
    return {k: {"mean": float(np.nanmean(v)), "ci": [float(np.nanpercentile(v, 5)),
                                                     float(np.nanpercentile(v, 95))]}
            for k, v in vals.items()}


def main(sx_stem, cl_stem):
    a = np.load(RESULTS / f"{sx_stem}.npz", allow_pickle=True)
    b = np.load(RESULTS / f"{cl_stem}.npz", allow_pickle=True)
    assert np.array_equal(a["ctx"], b["ctx"]), "runs do not cover the same days"
    key = a["channel_key"]
    N = len(key)
    sx = a["ch_score"]
    cl = b["ch_score"]
    out = {"sx": sx_stem, "cl": cl_stem, "n_days": int(N), "grid": [], "rrf": []}
    for w in np.round(np.linspace(0, 1, 11), 2):
        fused = np.empty_like(sx)
        for i in range(N):
            rs = rankdata(sx[i])
            rc = rankdata(cl[i])
            fused[i] = w * rs + (1 - w) * rc
        rec = {"w_sx": float(w), **evaluate(fused, key)}
        out["grid"].append(rec)
    for k in (5, 10, 20, 60):
        fused = np.empty_like(sx)
        for i in range(N):
            rs = rankdata(-sx[i])
            rc = rankdata(-cl[i])
            fused[i] = -(1.0 / (k + rs) + 1.0 / (k + rc))
        out["rrf"].append({"k": k, **evaluate(fused, key)})
    # patch-level exploratory fusion over the last 16 days
    ps = a["patch_score"][:, -4:, :].sum(axis=1)          # (N, C)
    pc = b["patch_score"].sum(axis=1)                      # (N, C)
    pkey = a["patch_key"][:, :, -4:].sum(axis=2)           # (N, C)
    out["patch16"] = {"sx": evaluate(ps, pkey), "cl": evaluate(pc, pkey),
                      "sum": evaluate(ps / (ps.std() + 1e-9) + pc / (pc.std() + 1e-9), pkey)}
    (RESULTS / f"fusion_{sx_stem}__{cl_stem}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    best = max(out["grid"], key=lambda r: r["ch_aup"]["mean"])
    print(f"best w_sx={best['w_sx']} ch_aup={best['ch_aup']['mean']:.3f} "
          f"top1={best['ch_top1']['mean']:.3f} top3={best['ch_top3']['mean']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
