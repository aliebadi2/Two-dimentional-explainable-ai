"""Annotate iter_018 explanations with the exact top band of the true channel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(HERE / "src"))
from vocabulary import CHANNELS, band_phrase  # noqa: E402


def main():
    df = pd.read_csv(HERE / "results" / "daily_explanations.csv")
    key = np.asarray(np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz",
                             allow_pickle=True)["region_key"]).reshape(322, 42, 17)
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    rows = []
    for i, r in df.iterrows():
        c = names.index(r["true_channel"])
        b = int(np.argmax(np.abs(key[i, c])))
        rows.append(b)
    df["true_band"] = rows
    ch_ok = (df["channel"] == df["true_channel"]).to_numpy()
    band_ok = (df["band"].astype(int).to_numpy() == df["true_band"].to_numpy())
    df["band_correct"] = np.where(ch_ok, band_ok, np.nan)
    print("band correct given channel correct:",
          round(float(df.loc[ch_ok, "band_correct"].mean()), 3), "n=", int(ch_ok.sum()))
    df.to_csv(HERE / "results" / "daily_explanations.csv", index=False)


if __name__ == "__main__":
    main()
