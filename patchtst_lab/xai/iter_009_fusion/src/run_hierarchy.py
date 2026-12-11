"""End-to-end hierarchy metrics: CL channel selection + SX within-channel localization."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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


def main():
    z = {k: np.load(v, allow_pickle=True) for k, v in FILES.items()}
    key_ch = np.asarray(z["cl_snap"]["channel_key"])
    dates = np.asarray(z["cl_snap"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    out = {"methods": {}, "n": int(len(key_ch))}
    for sx_name, label in (("sx32", "band"), ("sx8", "time")):
        imp = np.asarray(z[sx_name]["imp"])
        key = np.asarray(z[sx_name]["region_key"])
        C = key.shape[1]
        imp_r = imp.reshape(len(imp), C, -1)
        key_r = key.reshape(len(key), C, -1)
        for cl_name, ch_score in (("snapshot", np.asarray(z["cl_snap"]["ch_score"])),
                                  ("4-day", np.asarray(z["cl_4"]["ch_score"])),
                                  ("16-day", np.asarray(z["cl_16"]["ch_score"]))):
            rows = []
            for i in range(len(imp)):
                c_true = int(np.argmax(key_ch[i]))
                c_cl = int(np.argmax(ch_score[i]))
                b_cl = int(np.argmax(imp_r[i, c_cl]))
                b_true = int(np.argmax(np.abs(key_r[i, c_true])))
                top3_ch = set(np.argsort(-ch_score[i])[:3].tolist())
                top3_band = set(np.argsort(-imp_r[i, c_cl])[:3].tolist())
                rows.append({
                    "channel_top1": float(c_cl == c_true),
                    "channel_top3": float(c_true in top3_ch),
                    "triple_top1": float(c_cl == c_true and b_cl == b_true),
                    "band_given_channel": float(b_cl == b_true) if c_cl == c_true else np.nan,
                    "band_top3_given_channel": len(top3_band & set(np.argsort(-np.abs(key_r[i, c_true]))[:3].tolist())) / 3 if c_cl == c_true else np.nan,
                })
            for split, mask in (("all", np.ones(len(rows), bool)),
                                ("2025", years == 2025), ("2026", years == 2026)):
                out["methods"][f"{label}|{cl_name}|{split}"] = {
                    m: float(np.nanmean([r[m] for r, keep in zip(rows, mask) if keep]))
                    for m in rows[0]}
    out["chance"] = {"channel_top1": 1 / 42, "band_top1": 1 / 17, "time_top1": 1 / 13,
                     "band_triple": 1 / (42 * 17), "time_triple": 1 / (42 * 13)}
    (HERE / "results" / "hierarchy_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out["methods"].items():
        print(k, {m: round(v[m], 3) for m in v})


if __name__ == "__main__":
    main()
