"""v4 card: region fallback on failure days, snapshot sparsity, typicality."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "iter_018_translator_v2" / "src"))
from vocabulary import (CHANNELS, FAMILY_FALLBACK, FAMILY_PHRASE,
                        band_phrase, band_short, BANNED_PHRASES)  # noqa: E402
sys.path.insert(0, str(XAI / "iter_020_card_v3" / "src"))
from translate_v3 import (CL, W, BASE_RATES, channel_of, confidence_bin,
                          time_phrase, time_short, bp, render_day as render_v3)  # noqa: E402


def main():
    df = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
    v3 = pd.read_csv(XAI / "iter_020_card_v3" / "results" / "daily_explanations.csv")
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    N, C = key_ch.shape
    sx32 = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp32 = np.asarray(sx32["imp"]).reshape(N, C, 17)
    key32 = np.asarray(sx32["region_key"]).reshape(N, C, 17)
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    base_all = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    snap = np.load(SX / "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
                   allow_pickle=True)
    kept = (np.asarray(snap["mask"])[:, 0, :] > 0.5).sum(1)
    # typicality from the exact channel key
    top_counts = np.bincount(np.argmax(key_ch, axis=1), minlength=C)
    typical = [(names[j], int(top_counts[j])) for j in np.argsort(-top_counts)[:5]]
    typical_names = {t[0] for t in typical}

    records = []
    fallback_hits, sparsity_ok = [], []
    for i, row in df.iterrows():
        rec = v3.iloc[i]
        ch_name = row["selected_channel"]
        c = names.index(ch_name)
        # region fallback (only when the true channel is outside the top-3)
        fallback = None
        if not bool(rec["top3_hit"]):
            flat = imp32[i].reshape(-1)
            top = np.argsort(-flat)[:3]
            entries = []
            for r in top:
                rc, rb = int(r) // 17, int(r) % 17
                entries.append(f"{channel_of(names[rc])[0]}, {band_short(rb)} "
                               f"(band {rb})")
            fallback = entries
            # verification: overlap with the exact region key top-3
            true3 = set(np.argsort(-np.abs(key32[i]).reshape(-1))[:3].tolist())
            fallback_hits.append(len(true3 & set(top.tolist())) / 3)
        # sparsity line
        k = int(kept[i])
        if k == 0:
            spar = "diffusely — its same-day view kept no single feature above half weight"
        elif k <= 2:
            spar = f"narrowly — its same-day view rested on {k} of 42 features"
        elif k <= 4:
            spar = f"moderately — its same-day view kept {k} of 42 features"
        else:
            spar = f"broadly — its same-day view kept {k} of 42 features"
        sparsity_ok.append(k)
        # typicality
        typ = None
        if ch_name in typical_names:
            cnt = int(top_counts[c])
            typ = (f"{channel_of(ch_name)[0]} is one of the most frequently decisive "
                   f"series in this sample (the exact top channel on {cnt} of 322 days).")

        # rebuild the card from v3 fields + new lines
        card = rec["card"]
        extra = []
        if spar:
            extra.append(f"- **Reading style today:** {spar}")
        if typ:
            extra.append(f"- **Typicality:** {typ}")
        card = card + "\n" + "\n".join(extra)

        para = rec["paragraph"]
        add = []
        add.append(f"**How narrowly it read:** {spar}.")
        if typ:
            add.append(f"**Is this typical?** {typ}")
        if fallback:
            add.append("**What is still reliable today:** the channel story above is "
                       "unreliable, but the time-frequency sensitivity map does not "
                       "depend on it and stays right about 88% of days. The model's "
                       "strongest sensitivities today are: " + "; ".join(fallback) + ".")
        para = para + "\n\n" + "\n\n".join(add)

        one = rec["oneliner"]
        records.append({"date": rec["date"], "channel": ch_name,
                        "fallback_regions": fallback, "sparsity": spar,
                        "kept": k, "typicality": typ,
                        "oneliner": one, "paragraph": para, "card": card})
    out = pd.DataFrame(records)
    out.to_csv(HERE / "results" / "daily_explanations.csv", index=False)
    text = "\n".join(out["paragraph"]) + "\n" + "\n".join(out["card"])
    checks = {
        "days": len(out),
        "fallback_days": int(out["fallback_regions"].notna().sum()),
        "fallback_top3_overlap_mean": float(np.mean(fallback_hits)) if fallback_hits else None,
        "sparsity_line_present": bool(out["sparsity"].notna().all()),
        "kept_range": [int(min(sparsity_ok)), int(max(sparsity_ok))],
        "typicality_days": int(out["typicality"].notna().sum()),
        "banned": [p for p in BANNED_PHRASES if p in text.lower()],
    }
    print(json.dumps(checks, indent=2))
    (HERE / "results" / "checks.json").write_text(json.dumps(checks, indent=2),
                                                  encoding="utf-8")
    print()
    print(out.iloc[11]["card"])
    print()
    print(out.iloc[11]["paragraph"][-700:])


if __name__ == "__main__":
    main()
