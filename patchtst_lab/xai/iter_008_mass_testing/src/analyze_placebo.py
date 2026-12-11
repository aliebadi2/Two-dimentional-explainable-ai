"""Measured permutation placebos for saved campaign runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS  # noqa: E402


def aup_fast(score, key, k):
    score = np.asarray(score, dtype=float).ravel()
    key = np.asarray(key, dtype=float).ravel()
    m = np.isfinite(score) & np.isfinite(key)
    score, key = score[m], key[m]
    pos = np.argsort(-np.abs(key))[:k]
    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(score), dtype=int)
    rank[order] = np.arange(len(score))
    r = np.sort(rank[pos])
    return float(np.mean([(j + 1) / (r[j] + 1) for j in range(len(r))]))


def placebo_run(stem: str, B=200, seed=0):
    z = np.load(RESULTS / f"{stem}.npz", allow_pickle=True)
    rng = np.random.default_rng(seed)
    N = len(z["y"])
    regions = z["region_key"].reshape(N, -1) if "region_key" in z.files else None
    patch_key = z["patch_key"]
    channel_key = z["channel_key"]
    out = {"run": stem, "B": B, "days": int(N), "levels": {}}

    if "sel" in z.files and regions is not None:      # SpectralX
        obs_flat, obs_ch = [], []
        null_flat, null_ch = [], []
        sel = z["sel"]
        nreg = regions.shape[1]
        for i in range(N):
            s = np.zeros(nreg, dtype=np.float32)
            for rank, r in enumerate(sel[i]):
                s[r] = 8 - rank
            obs_flat.append(aup_fast(s, regions[i], 8))
            ds = rng.permutation(s)
            null_flat.append([aup_fast(ds, regions[i], 8) for _ in range(B)])
            cs = z["ch_score"][i]
            obs_ch.append(aup_fast(cs, channel_key[i], 3))
            null_ch.append([aup_fast(rng.permutation(cs), channel_key[i], 3)
                            for _ in range(B)])
        levels = {"region": (np.asarray(obs_flat), np.asarray(null_flat)),
                  "channel": (np.asarray(obs_ch), np.asarray(null_ch))}
    else:                                             # ContraLSP
        mask = z["mask"]
        ch_score = z["ch_score"]
        n_patch = z["patch_score"].shape[1]
        pscore = z["patch_score"]
        pkey = z["patch_key"][:, :, -n_patch:].transpose(0, 2, 1)
        obs_flat, obs_ch = [], []
        null_flat, null_ch = [], []
        for i in range(N):
            ps = pscore[i].reshape(-1)
            kk = pkey[i].reshape(-1)
            k = min(3, n_patch)
            obs_flat.append(aup_fast(ps, kk, k))
            null_flat.append([aup_fast(rng.permutation(ps), kk, k) for _ in range(B)])
            cs = ch_score[i]
            obs_ch.append(aup_fast(cs, channel_key[i], 3))
            null_ch.append([aup_fast(rng.permutation(cs), channel_key[i], 3)
                            for _ in range(B)])
        levels = {"patch": (np.asarray(obs_flat), np.asarray(null_flat)),
                  "channel": (np.asarray(obs_ch), np.asarray(null_ch))}

    for level, (obs, null) in levels.items():
        p = (1 + (null >= obs[:, None]).sum(axis=1)) / (B + 1)
        zsc = (obs - null.mean(axis=1)) / (null.std(axis=1) + 1e-12)
        out["levels"][level] = {
            "observed_mean": float(np.nanmean(obs)),
            "null_mean": float(np.nanmean(null)),
            "null_p95": float(np.nanpercentile(null, 95)),
            "mean_z": float(np.nanmean(zsc)),
            "median_z": float(np.nanmedian(zsc)),
            "frac_p05": float(np.mean(p < 0.05)),
            "frac_p01": float(np.mean(p < 0.01)),
            "p_values": p.tolist(),
            "observed": obs.tolist(),
        }
    (RESULTS / f"placebo_{stem}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(stem, {k: {m: round(v, 3) for m, v in d.items()
                     if isinstance(v, float)}
                 for k, d in out["levels"].items()}, flush=True)
    return out


def main():
    stems = sys.argv[1:]
    if not stems:
        stems = [p.stem for p in RESULTS.glob("sx_*.npz")]
        stems += [p.stem for p in RESULTS.glob("cl_*.npz")]
    summary = {}
    for stem in stems:
        try:
            summary[stem] = placebo_run(stem)
        except Exception as exc:  # keep the campaign moving
            print("FAILED", stem, repr(exc), flush=True)
    (RESULTS / "placebo_summary.json").write_text(json.dumps(summary, indent=2),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
