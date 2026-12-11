"""Cache exact keys for the full 322-day SpectralX confirmation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adapter import Adapter
from exact_keys import channel_effects, patch_effects, region_effects

OUT = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "artifacts" / "cv_fold10.pt"

FRONTENDS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, region_shape=(3, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, region_shape=(1, 7)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, region_shape=(5, 1)),
}


def main():
    ad = Adapter(CKPT)
    ctx = np.asarray(ad.test_idx, dtype=int)
    print("days", len(ctx), flush=True)
    t0 = time.time()
    ch = channel_effects(ad, ctx)
    pa = patch_effects(ad, ctx)
    print(f"channel/patch {time.time()-t0:.1f}s", flush=True)
    out = {"ctx": ctx, "channel": ch["effect"], "patch": pa["effect"],
           "base": ch["base"], "names": np.array(ad.feature_cols)}
    for name, kw in FRONTENDS.items():
        t = time.time()
        r = region_effects(ad, ctx, **kw)
        out[name] = r["effect"]
        print(f"{name} {r['effect'].shape} {time.time()-t:.1f}s", flush=True)
    np.savez_compressed(OUT / "keys322.npz", **out)
    print("saved", OUT / "keys322.npz")


if __name__ == "__main__":
    main()
