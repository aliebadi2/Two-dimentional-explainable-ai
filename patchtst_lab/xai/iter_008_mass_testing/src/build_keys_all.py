"""Build the full exact-key cache for one checkpoint.

Adds snapshot and last-patch keys and eight time-frequency front-ends to the
campaign cache. Existing arrays are reused unless --force is given.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import ckpt_path, keys_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from adapter import Adapter  # noqa: E402
from exact_keys import (channel_effects, patch_effects, snapshot_effects,  # noqa: E402
                        last_patch_effects, region_effects)

FRONTENDS = {
    "stft16_8_3x1": dict(n_fft=16, hop=8, region_shape=(3, 1)),
    "stft16_8_9x1": dict(n_fft=16, hop=8, region_shape=(9, 1)),
    "stft16_8_1x7": dict(n_fft=16, hop=8, region_shape=(1, 7)),
    "stft16_6_3x3": dict(n_fft=16, hop=6, region_shape=(3, 3)),
    "stft8_4_5x1": dict(n_fft=8, hop=4, region_shape=(5, 1)),
    "stft8_4_1x13": dict(n_fft=8, hop=4, region_shape=(1, 13)),
    "stft32_16_17x1": dict(n_fft=32, hop=16, region_shape=(17, 1)),
    "stft32_16_1x4": dict(n_fft=32, hop=16, region_shape=(1, 4)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="cv_fold10")
    ap.add_argument("--frontends", default="all",
                    help="comma-separated front-end names, or 'all'")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_path = keys_path(args.ckpt)
    out = {}
    if out_path.exists() and not args.force:
        out = dict(np.load(out_path, allow_pickle=True))
        print(f"loaded existing {out_path} with {sorted(out)}", flush=True)

    ad = Adapter(ckpt_path(args.ckpt))
    ctx = np.asarray(ad.test_idx, dtype=int)
    print(f"{args.ckpt}: {len(ctx)} days {ad.dates[ctx[0]].date()} -> "
          f"{ad.dates[ctx[-1]].date()}", flush=True)
    out["ctx"] = ctx
    out["names"] = np.array(ad.feature_cols)

    t0 = time.time()
    if "channel" not in out or "base" not in out:
        ch = channel_effects(ad, ctx)
        out["channel"] = ch["effect"]
        out["base"] = ch["base"]
        print(f"channel {time.time()-t0:.1f}s", flush=True)
    base = out["base"]

    if "patch" not in out:
        t = time.time()
        out["patch"] = patch_effects(ad, ctx)["effect"]
        print(f"patch {time.time()-t:.1f}s", flush=True)
    if "snapshot" not in out:
        t = time.time()
        out["snapshot"] = snapshot_effects(ad, ctx)["effect"]
        print(f"snapshot {time.time()-t:.1f}s", flush=True)
    if "last_patch" not in out:
        t = time.time()
        out["last_patch"] = last_patch_effects(ad, ctx)["effect"]
        print(f"last_patch {time.time()-t:.1f}s", flush=True)

    wanted = (list(FRONTENDS) if args.frontends == "all"
              else [s.strip() for s in args.frontends.split(",") if s.strip()])
    needed = [n for n in wanted if n not in out]
    for name in needed:
        t = time.time()
        r = region_effects(ad, ctx, **FRONTENDS[name])
        out[name] = r["effect"]
        print(f"{name} {r['effect'].shape} {time.time()-t:.1f}s", flush=True)

    np.savez_compressed(out_path, **out)
    print(f"saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB) total "
          f"{time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
