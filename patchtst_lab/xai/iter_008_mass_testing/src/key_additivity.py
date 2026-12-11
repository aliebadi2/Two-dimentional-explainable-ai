"""How well can any region-based readout recover the exact channel key?

Oracle check: use the exact region effects themselves, with no estimation
error, and aggregate them into a channel score. This bounds the sum and vote
readouts for each front-end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS, stats  # noqa: E402
from metrics import aup, topk_overlap, spearman  # noqa: E402


def main():
    k = np.load(RESULTS / "keys322.npz", allow_pickle=True)
    ch_key = np.asarray(k["channel"])
    names = [str(x) for x in k["names"]]
    out = {}
    for fe in ("stft16_8_3x1", "stft16_8_9x1", "stft16_8_1x7",
               "stft8_4_5x1", "stft8_4_1x13", "stft16_6_3x3",
               "stft32_16_17x1", "stft32_16_1x4"):
        eff = np.asarray(k[fe])
        N, C, Fb, Tb = eff.shape
        magic = np.abs(eff)
        r = magic.reshape(N, C, -1)
        oracle_sum = r.sum(axis=2)
        oracle_max = r.max(axis=2)
        oracle_top3 = np.sort(r, axis=2)[:, :, -3:].mean(axis=2)
        rows = []
        for i in range(N):
            flat = magic[i].reshape(-1)
            sel = np.argsort(-flat)[:8]
            vote = np.zeros(C)
            for rank, rr in enumerate(sel):
                vote[int(rr) // (Fb * Tb)] += 8 - rank
            rows.append({
                "sum_aup": aup(oracle_sum[i], ch_key[i], top_k=3),
                "sum_top1": float(np.argmax(oracle_sum[i]) == np.argmax(ch_key[i])),
                "sum_top3": topk_overlap(oracle_sum[i], ch_key[i], k=3),
                "sum_rho": spearman(oracle_sum[i], ch_key[i]),
                "max_aup": aup(oracle_max[i], ch_key[i], top_k=3),
                "max_top1": float(np.argmax(oracle_max[i]) == np.argmax(ch_key[i])),
                "max_top3": topk_overlap(oracle_max[i], ch_key[i], k=3),
                "top3_aup": aup(oracle_top3[i], ch_key[i], top_k=3),
                "top3_top1": float(np.argmax(oracle_top3[i]) == np.argmax(ch_key[i])),
                "top3_top3": topk_overlap(oracle_top3[i], ch_key[i], k=3),
                "vote_aup": aup(vote, ch_key[i], top_k=3),
                "vote_top1": float(np.argmax(vote) == np.argmax(ch_key[i])),
                "vote_top3": topk_overlap(vote, ch_key[i], k=3),
                "add_corr": float(np.corrcoef(oracle_sum[i], ch_key[i])[0, 1]),
            })
        out[fe] = {m: stats([r[m] for r in rows]) for m in rows[0]}
        print(fe, {m: round(out[fe][m]["mean"], 3) for m in rows[0]})
    (RESULTS / "key_additivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
