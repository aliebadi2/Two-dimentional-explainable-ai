"""CL channel prior arbitrates SpectralX's top regions."""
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
from metrics import aup  # noqa: E402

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


def region_metrics(order, key_flat, n_cells=714):
    """order: ranked candidate cell indices. Returns top1, top3 hit, AUP."""
    s = np.zeros(n_cells, dtype=float)
    for rank, idx in enumerate(order):
        s[idx] = len(order) - rank
    k = np.abs(key_flat)
    return {
        "top1": float(order[0] == int(np.argmax(k))),
        "top3_hit": float(order[0] in set(np.argsort(-k)[:3].tolist())),
        "aup": float(aup(s, k, top_k=3)),
    }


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
    ch_rank = np.vstack([rankdata(fused[i]) / C for i in range(N)])

    out = {"grid": []}
    for m in (1, 3, 5, 8, 16):
        rows = {rule: [] for rule in ("sx_top1", "cl_channel", "product", "oracle")}
        for i in range(N):
            flat = imp[i].reshape(-1)
            kflat = np.abs(key[i]).reshape(-1)
            top = np.argsort(-flat)[:m].tolist()
            chans = np.asarray(top) // 17
            # baseline: keep SpectralX order
            rows["sx_top1"].append(region_metrics(top, kflat))
            # CL channel arbitration: rank candidates by channel score
            cl_order = sorted(top, key=lambda idx: -fused[i, idx // 17])
            rows["cl_channel"].append(region_metrics(cl_order, kflat))
            # product arbitration: imp * channel rank
            prod_order = sorted(top, key=lambda idx: -(flat[idx] * ch_rank[i, idx // 17]))
            rows["product"].append(region_metrics(prod_order, kflat))
            # oracle: exact region effect among candidates
            orac_order = sorted(top, key=lambda idx: -kflat[idx])
            rows["oracle"].append(region_metrics(orac_order, kflat))
        rec = {"m": m}
        for split, mask in (("all", np.ones(N, bool)), ("2026", years == 2026)):
            rec[split] = {}
            for rule, rr in rows.items():
                rec[split][rule] = {mm: float(np.mean([x[mm] for x, keep in zip(rr, mask) if keep]))
                                    for mm in rr[0]}
        out["grid"].append(rec)
        print(f"m={m}", {rule: round(rec['all'][rule]['top1'], 3)
                        for rule in rec['all']}, flush=True)
    (HERE / "results" / "region_arbitration_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
