"""Fused CL selector + SX localizer: the end-to-end hierarchy."""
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

FILES = {
    "sx8": SX / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz",
    "sx32": SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz",
    "cl_snap": SX / "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_4": SX / "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_16": SX / "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
}
WEIGHTS = {"snapshot": 0.3, "4-day": 0.4, "16-day": 0.3}   # fit on 2025 in iter_009


def main():
    z = {k: np.load(v, allow_pickle=True) for k, v in FILES.items()}
    key_ch = np.asarray(z["cl_snap"]["channel_key"])
    dates = np.asarray(z["cl_snap"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    ch = {
        "snapshot": np.asarray(z["cl_snap"]["ch_score"]),
        "4-day": np.asarray(z["cl_4"]["ch_score"]),
        "16-day": np.asarray(z["cl_16"]["ch_score"]),
    }
    N = len(key_ch)
    ranks = {k: np.vstack([rankdata(v[i]) for i in range(N)]) for k, v in ch.items()}
    fused = sum(WEIGHTS[k] * ranks[k] for k in WEIGHTS)
    out = {"weights": WEIGHTS, "methods": {}}
    for sx_name, label in (("sx32", "band"), ("sx8", "time")):
        imp = np.asarray(z[sx_name]["imp"])
        key = np.asarray(z[sx_name]["region_key"])
        C = key.shape[1]
        imp_r = imp.reshape(N, C, -1)
        key_r = key.reshape(N, C, -1)
        rows = []
        for i in range(N):
            c_true = int(np.argmax(key_ch[i]))
            top_ch = np.argsort(-fused[i])[:3]
            c_sel = int(top_ch[0])
            b_sel = int(np.argmax(imp_r[i, c_sel]))
            b_true = int(np.argmax(np.abs(key_r[i, c_true])))
            rows.append({
                "channel_top1": float(c_sel == c_true),
                "channel_top3": float(c_true in set(top_ch.tolist())),
                "triple_top1": float(c_sel == c_true and b_sel == b_true),
                "localization_given_channel": float(b_sel == b_true) if c_sel == c_true else np.nan,
                "localization_top3": len(set(np.argsort(-imp_r[i, c_sel])[:3]) &
                                          set(np.argsort(-np.abs(key_r[i, c_true]))[:3])) / 3 if c_sel == c_true else np.nan,
            })
        for split, mask in (("all", np.ones(N, bool)), ("2025", years == 2025),
                            ("2026", years == 2026)):
            out["methods"][f"{label}|{split}"] = {
                m: float(np.nanmean([r[m] for r, keep in zip(rows, mask) if keep]))
                for m in rows[0]}
        out["methods"][f"{label}|all"]["n"] = int(N)
    out["chance"] = {"channel_top1": 1 / 42, "band_triple": 1 / (42 * 17),
                     "time_triple": 1 / (42 * 13)}
    (HERE / "results" / "hierarchy_fused_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out["methods"].items():
        print(k, {m: round(v[m], 3) for m in v})


if __name__ == "__main__":
    main()
