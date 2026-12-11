"""One row per explained day, plus pairwise agreement between methods."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS  # noqa: E402


def find(prefix):
    hits = sorted(glob.glob(str(RESULTS / f"{prefix}*.npz")))
    if not hits:
        return None
    return Path(hits[0])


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
    base = None
    frames = []
    chosen = {}
    for tag, prefix in specs.items():
        p = find(prefix)
        if p is None:
            print("missing", tag)
            continue
        z = np.load(p, allow_pickle=True)
        chosen[tag] = p.stem
        if base is None:
            kk = np.load(RESULTS / "keys322.npz", allow_pickle=True)
            bmap = dict(zip(np.asarray(kk["ctx"]).tolist(),
                            np.asarray(kk["base"]).tolist()))
            bb = np.asarray([bmap[int(c)] for c in z["ctx"]])
            base = pd.DataFrame({"date": z["dates"], "y_bp": z["y"] * 1e4,
                                 "base_bp": bb * 1e4, "vol": z["vol"]})
        cols = {"date": z["dates"]}
        for metric in ("aup", "topk", "ch_aup", "ch_top1", "ch_top3", "ch_rho",
                       "pa_aup", "pa_top3"):
            key = f"perday_{metric}"
            if key in z.files:
                cols[f"{tag}_{metric}"] = z[key]
        if "ch_score" in z.files and "channel_key" in z.files:
            from analyze_runs import exact_channel_metrics
            ex = exact_channel_metrics(z)
            for metric in ("ch_aup", "ch_top1", "ch_top3", "ch_rho"):
                cols[f"{tag}_{metric}"] = ex[metric]
        frames.append(pd.DataFrame(cols))
    df = base
    for f in frames:
        df = df.merge(f, on="date", how="left")
    df.to_csv(RESULTS / "daily_table.csv", index=False)

    # pairwise channel-AUP win rates and correlations on common days
    aucols = [c for c in df.columns if c.endswith("_ch_aup")]
    pairs = {}
    for i in range(len(aucols)):
        for j in range(i + 1, len(aucols)):
            a, b = df[aucols[i]], df[aucols[j]]
            m = a.notna() & b.notna()
            if m.sum() < 10:
                continue
            pairs[f"{aucols[i]} vs {aucols[j]}"] = {
                "n": int(m.sum()),
                "win_a": float(np.mean(a[m] > b[m])),
                "tie": float(np.mean(a[m] == b[m])),
                "pearson": float(np.corrcoef(a[m], b[m])[0, 1]),
                "spearman": float(pd.Series(a[m]).corr(pd.Series(b[m]), method="spearman")),
            }
    (RESULTS / "daily_pairwise.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    print(f"wrote daily_table.csv ({len(df)} rows) and daily_pairwise.json")
    print("chosen:", json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
