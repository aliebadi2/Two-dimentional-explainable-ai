"""Cache exact keys for the mass-testing campaign."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adapter import Adapter
from exact_keys import channel_effects, patch_effects, snapshot_effects, last_patch_effects, region_effects

CKPT = ROOT / "artifacts" / "cv_fold10.pt"
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)

FRONTENDS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, region_shape=(3, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, region_shape=(1, 7)),
    "stft16_6_3x3": dict(n_fft=16, hop=6, region_shape=(3, 3)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, region_shape=(5, 1)),
    "stft32_16_1x4": dict(n_fft=32, hop=16, region_shape=(1, 4)),
}


def main():
    ad = Adapter(CKPT)
    rng = np.random.default_rng(0)
    ctx = np.sort(rng.choice(ad.test_idx, size=100, replace=False))
    print(f"days={len(ctx)} {ad.dates[ctx[0]].date()} -> {ad.dates[ctx[-1]].date()}", flush=True)

    t0 = time.time()
    ch = channel_effects(ad, ctx)
    pa = patch_effects(ad, ctx)
    sn = snapshot_effects(ad, ctx)
    lp = last_patch_effects(ad, ctx)
    print(f"channel/patch/snapshot/lastpatch {time.time()-t0:.1f}s", flush=True)

    out = {
        "ctx": ctx,
        "channel": ch["effect"],
        "patch": pa["effect"],
        "snapshot": sn["effect"],
        "last_patch": lp["effect"],
        "base": ch["base"],
        "names": np.array(ad.feature_cols),
    }
    for name, kw in FRONTENDS.items():
        t = time.time()
        r = region_effects(ad, ctx, **kw)
        out[name] = r["effect"]
        print(f"{name}: shape={r['effect'].shape} {time.time()-t:.1f}s", flush=True)
    np.savez_compressed(OUT / "keys100.npz", **out)
    (OUT / "keys100_meta.json").write_text(json.dumps(
        {"days": len(ctx), "frontends": FRONTENDS,
         "date_start": str(ad.dates[ctx[0]].date()),
         "date_end": str(ad.dates[ctx[-1]].date())}, indent=2), encoding="utf-8")
    print(f"saved {OUT/'keys100.npz'}")


if __name__ == "__main__":
    main()
