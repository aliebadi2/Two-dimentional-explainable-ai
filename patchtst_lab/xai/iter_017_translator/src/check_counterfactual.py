"""Non-circular check of the counterfactual semantics: zero the region directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd
import torch

from adapter import Adapter
from spectralx import SpectralX

XAI = Path(__file__).resolve().parents[2]
ad = Adapter(XAI / "artifacts" / "cv_fold10.pt")
keys = np.load(XAI / "iter_008_mass_testing" / "results" / "keys322.npz",
               allow_pickle=True)
ctx = np.asarray(keys["ctx"])
base = np.asarray(keys["base"])
names = [str(x) for x in keys["names"]]
daily = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
region_key = np.asarray(keys["stft32_16_1x4"]).reshape(322, 42, 17)

cfg = {"stft": {"nperseg": 32, "noverlap": 16},
       "fia": {"region_shape": [1, 4], "num_perturbations": 100,
               "selected_regions": 1, "topk": 8, "insertion_weight": 0.2,
               "deletion_weight": 0.8, "seed": 0}}
sx = SpectralX(ad, cfg)


def zero_band_score(i, c, b):
    W = sx.channels.windows(ad, ctx[i:i + 1])
    Z = sx._stft(W).clone()
    Z[0, c, b, :] = 0.0
    Xm = sx._istft(Z)
    return float(ad.score(Xm.numpy(), ad.disc[ctx[i:i + 1]], ctx[i:i + 1])[0])


def zero_channel_score(i, c):
    x = torch.from_numpy(ad.cont[ctx[i:i + 1]]).clone()
    x[0, c, :] = 0.0
    return float(ad.score(x.numpy(), ad.disc[ctx[i:i + 1]], ctx[i:i + 1])[0])


if __name__ == "__main__":
    down = int(np.where(base < 0)[0][0])
    for i in [0, down, down + 1]:
        row = daily.iloc[i]
        c = names.index(row["selected_channel"])
        b = int(row["selected_band"])
        eff = region_key[i, c, b]
        s = zero_band_score(i, c, b)
        sc = zero_channel_score(i, c)
        direction = np.sign(base[i])
        print(f"day {row['date']} base {base[i]*1e4:+.0f}bp dir {direction:+.0f} "
              f"effect {eff*1e4:+.1f}bp")
        print(f"  direct masked(region)    = {s*1e4:+.1f}bp")
        print(f"  base - effect            = {(base[i]-eff)*1e4:+.1f}bp  <- v1/v2 card")
        print(f"  base - effect*sign(base) = {(base[i]-eff*direction)*1e4:+.1f}bp <- corrected")
        print(f"  direct masked(channel)   = {sc*1e4:+.1f}bp")
        print(f"  channel key effect       = {np.asarray(keys['channel'])[i, c]*1e4:+.1f}bp")
        print(f"  base - ch_eff*sign(base) = {(base[i]-np.asarray(keys['channel'])[i,c]*direction)*1e4:+.1f}bp")
