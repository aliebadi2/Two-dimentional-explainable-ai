"""Non-circular verification: directly zero the region and the channel in the model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
sys.path.insert(0, str(XAI / "src"))
from adapter import Adapter  # noqa: E402
from spectralx import SpectralX  # noqa: E402


def main():
    ad = Adapter(XAI / "artifacts" / "cv_fold10.pt")
    keys = np.load(XAI / "iter_008_mass_testing" / "results" / "keys322.npz",
                   allow_pickle=True)
    ctx = np.asarray(keys["ctx"])
    names = [str(x) for x in keys["names"]]
    df = pd.read_csv(HERE / "results" / "daily_explanations.csv")
    cfg = {"stft": {"nperseg": 32, "noverlap": 16},
           "fia": {"region_shape": [1, 4], "num_perturbations": 100,
                   "selected_regions": 1, "topk": 8, "insertion_weight": 0.2,
                   "deletion_weight": 0.8, "seed": 0}}
    sx = SpectralX(ad, cfg)

    rng = np.random.default_rng(3)
    down = np.where(df["base"] < 0)[0]
    up = np.where(df["base"] > 0)[0]
    sample = list(rng.choice(down, size=8, replace=False)) + list(rng.choice(up, size=8, replace=False))

    cell_err, ch_err, dir_ok, time_ok = [], [], [], 0
    sx8 = np.load(XAI / "iter_008_mass_testing" / "results" /
                  "sx_cv_fold10_stft8_4_5x1_4000_s0.npz", allow_pickle=True)
    key8 = np.asarray(sx8["region_key"]).reshape(322, 42, 13)
    for i in sample:
        row = df.iloc[i]
        c = names.index(row["channel"])
        b = int(row["band"])
        # direct region zeroing
        W = sx.channels.windows(ad, ctx[i:i + 1])
        Z = sx._stft(W).clone()
        Z[0, c, b, :] = 0.0
        s_cell = float(ad.score(sx._istft(Z).numpy(), ad.disc[ctx[i:i + 1]],
                                 ctx[i:i + 1])[0])
        # direct channel zeroing
        x = torch.from_numpy(ad.cont[ctx[i:i + 1]]).clone()
        x[0, c, :] = 0.0
        s_ch = float(ad.score(x.numpy(), ad.disc[ctx[i:i + 1]], ctx[i:i + 1])[0])
        cell_err.append(abs(s_cell - row["cf_cell"]))
        ch_err.append(abs(s_ch - row["cf_ch"]))
        expect_dir = "pushes the call up" if row["push_cell"] > 0 else "pushes the call down"
        dir_ok.append(expect_dir in row["card"])
        # time line check: top frame in the selected channel vs the exact key
        t = int(row["time_frame"])
        time_ok += int(t == int(np.argmax(np.abs(key8[i, c]))))
    out = {
        "n_sampled": len(sample),
        "max_abs_cell_error_bp": float(np.max(cell_err) * 1e4),
        "max_abs_channel_error_bp": float(np.max(ch_err) * 1e4),
        "direction_phrase_correct": int(np.sum(dir_ok)),
        "time_frame_matches_key_in_selected_channel": time_ok,
    }
    print(out)
    # full-sample arithmetic: cf from the keys with sign correction
    base_all = np.asarray(keys["base"])
    key32 = np.asarray(keys["stft32_16_1x4"]).reshape(322, 42, 17)
    key_ch = np.asarray(keys["channel"])
    ok_cell, ok_ch = 0, 0
    for i, row in df.iterrows():
        c = names.index(row["channel"]); b = int(row["band"])
        d = np.sign(base_all[i])
        ok_cell += abs((base_all[i] - key32[i, c, b] * d) - row["cf_cell"]) < 1e-12
        ok_ch += abs((base_all[i] - key_ch[i, c] * d) - row["cf_ch"]) < 1e-12
    out["all_cell_cf_match_key_formula"] = int(ok_cell)
    out["all_channel_cf_match_key_formula"] = int(ok_ch)
    # v2 comparison: how wrong was v2 on down days?
    v2 = pd.read_csv(XAI / "iter_018_translator_v2" / "results" / "daily_explanations.csv")
    v2_cf = v2["counterfactual"].to_numpy()
    v3_cf = df["cf_cell"].to_numpy()
    dn = (df["base"] < 0).to_numpy()
    out["v2_down_day_cf_mean_abs_error_bp"] = float(np.mean(np.abs(v2_cf[dn] - v3_cf[dn])) * 1e4)
    out["v2_up_day_cf_mean_abs_error_bp"] = float(np.mean(np.abs(v2_cf[~dn] - v3_cf[~dn])) * 1e4)
    print(json.dumps(out, indent=2)) if False else None
    import json
    (HERE / "results" / "verify_v3.json").write_text(json.dumps(out, indent=2),
                                                     encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
