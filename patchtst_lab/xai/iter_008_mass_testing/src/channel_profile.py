"""Per-channel recovery profile for representative campaign runs."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS  # noqa: E402


def find(prefix):
    hits = sorted(glob.glob(str(RESULTS / f"{prefix}*.npz")))
    return Path(hits[0]) if hits else None


def main():
    specs = {
        "sx_3x1_P4000": "sx_cv_fold10_stft16_8_3x1_4000_s0",
        "sx_1x4_P4000": "sx_cv_fold10_stft32_16_1x4_4000_s0",
        "sx_5x1_P4000": "sx_cv_fold10_stft8_4_5x1_4000_s0",
        "cl_snapshot": "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0",
        "cl_scope16": "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0",
        "cl_scope4": "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0",
        "cl_lastpatch": "cl_cv_fold10_lastpatch_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0",
    }
    keys = np.load(RESULTS / "keys322.npz", allow_pickle=True)
    names = [str(x) for x in keys["names"]]
    ch_key = np.abs(keys["channel"])
    kmean = ch_key.mean(axis=0)
    exact_mean_rank = np.argsort(np.argsort(-kmean))
    out = {"channels": names, "exact": {}, "runs": {}}
    out["exact"]["mean_abs_effect"] = kmean.tolist()
    out["exact"]["rank"] = exact_mean_rank.tolist()
    out["exact"]["top10"] = [names[i] for i in np.argsort(-kmean)[:10]]

    for tag, prefix in specs.items():
        p = find(prefix)
        if p is None:
            print("missing", tag)
            continue
        z = np.load(p, allow_pickle=True)
        cs = z["ch_score"]
        # per-day ranks, averaged across days, so scale differences do not matter
        ranks = np.vstack([np.argsort(np.argsort(-cs[i])) for i in range(len(cs))])
        mean_rank = ranks.mean(axis=0)
        top1 = np.array([np.argmax(cs[i]) for i in range(len(cs))])
        top3 = np.array([[int(j in np.argsort(-cs[i])[:3]) for j in range(42)]
                         for i in range(len(cs))])
        exact_top3 = np.array([[int(j in np.argsort(-ch_key[i])[:3]) for j in range(42)]
                               for i in range(len(cs))])
        from scipy.stats import spearmanr
        rho = spearmanr(mean_rank, exact_mean_rank).statistic
        out["runs"][tag] = {
            "mean_rank": mean_rank.tolist(),
            "top1_rate": (np.bincount(top1, minlength=42) / len(cs)).tolist(),
            "top3_rate": top3.mean(axis=0).tolist(),
            "exact_top3_rate": exact_top3.mean(axis=0).tolist(),
            "rank_spearman_vs_exact_mean": float(rho),
            "top10_by_method": [names[i] for i in np.argsort(mean_rank)[:10]],
            "top10_by_exact": [names[i] for i in np.argsort(-kmean)[:10]],
        }
        print(tag, "rank rho", round(rho, 3), "top:", out["runs"][tag]["top10_by_method"])
    (RESULTS / "channel_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
