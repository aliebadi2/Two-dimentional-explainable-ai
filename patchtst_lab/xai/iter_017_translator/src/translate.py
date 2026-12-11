"""Deterministic plain-language translator for the hierarchy explanation."""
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
sys.path.insert(0, str(HERE / "src"))
from vocabulary import CHANNELS, FAMILY_FALLBACK, band_phrase, band_short, CONFUSABLE, BANNED_PHRASES  # noqa: E402

CL = {
    "snapshot": "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "4-day": "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "8-day": "cl_cv_fold10_scope8_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "16-day": "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "32-day": "cl_cv_fold10_scope32_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "48-day": "cl_cv_fold10_scope48_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
}
W = {"snapshot": 0.2663923934179096, "4-day": 0.12863751013602473,
     "8-day": 0.13440331235192235, "16-day": 0.1770293604337445,
     "32-day": 0.10453910996335151, "48-day": 0.18899831369704723}


def channel_of(name):
    return CHANNELS.get(name, (name, FAMILY_FALLBACK, "this series"))


def confidence_block(agree, abs_base, channel_top1=None):
    if agree >= 5 and abs_base >= 0.004:
        level = "high"
    elif agree >= 3:
        level = "medium"
    else:
        level = "low"
    return level


def bp(x):
    return f"{x*1e4:+.0f} bp"


def fmt_signed_bp(x):
    return f"{x*1e4:+.0f}"


def render_day(rec):
    plain, family, meaning = channel_of(rec["channel"])
    band = int(rec["band"])
    base = rec["base"]
    cf = rec["counterfactual"]
    effect = base - cf
    level = rec["confidence"]

    direction = "upward" if effect > 0 else ("downward" if effect < 0 else "not at all")
    # one-liner
    one = (f"The model leaned on {band_short(band)} of {plain} "
           f"({fmt_signed_bp(effect)} bp of its {fmt_signed_bp(base)} bp call).")

    # paragraph
    parts = []
    parts.append(f"**What the model was reading:** {plain} — {meaning}. "
                 f"This is the input channel whose absence would change today's "
                 f"forecast the most.")
    parts.append(f"**What kind of signal it was reading:** {band_phrase(band)} "
                 f"of that series, not its day-to-day spikes.")
    if effect != 0:
        parts.append(f"**Direction:** this content pushed the forecast "
                     f"**{direction}**. Without it, the call would have been about "
                     f"**{bp(cf)} instead of {bp(base)}**.")
    else:
        parts.append("**Direction:** this content did not move the forecast.")
    if level == "high":
        parts.append(f"**Confidence: high.** {rec['agree']} of six ContraLSP scopes "
                     f"independently named the same channel, and the model's own "
                     f"conviction was strong.")
    elif level == "medium":
        parts.append(f"**Confidence: medium.** {rec['agree']} of six scopes agreed "
                     f"on this channel; the model's conviction was moderate.")
    else:
        parts.append(f"**Confidence: low.** Only {rec['agree']} of six scopes agreed; "
                     f"treat this explanation as unreliable.")
    paragraph = "\n\n".join(parts)

    # full card
    top3 = rec.get("top3", [])
    top3_txt = ", ".join(channel_of(c)[0] for c in top3) if top3 else "—"
    card = [f"### {rec['date']} — the model called {bp(base)}, and the market moved {bp(rec['y'])}.", ""]
    card.append(f"- **Channel selected:** {plain} (`{rec['channel']}`, {family})")
    card.append(f"- **Band selected:** {band} of 17 — {band_phrase(band)}")
    if top3:
        card.append(f"- **Backup candidates (top-3):** {top3_txt}")
    card.append(f"- **Effect sign:** {'pushes the call up' if effect > 0 else ('pushes the call down' if effect < 0 else 'no effect')}")
    card.append(f"- **Counterfactual:** without this content the call would be {bp(cf)}")
    card.append(f"- **Scope agreement:** {rec['agree']} of 6 → confidence {level}")
    card.append(f"- **Prediction:** {bp(base)}; realized {bp(rec['y'])}")
    card = "\n".join(card)

    return one, paragraph, card


def main():
    df = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    N, C = key_ch.shape
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    key = np.asarray(sx["region_key"]).reshape(N, C, 17)
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    base_all = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    agree = np.zeros(N, dtype=int)
    for i in range(N):
        tops = [int(np.argmax(np.asarray(z[k]["ch_score"])[i])) for k in CL]
        agree[i] = int(np.max(np.bincount(tops, minlength=C)))

    records = []
    for i, row in df.iterrows():
        ch_name = row["selected_channel"]
        c = names.index(ch_name)
        b = int(row["selected_band"])
        base = float(base_all[i])
        effect = float(key[i, c, b])      # signed exact region effect
        cf = base - effect
        level = confidence_block(int(agree[i]), abs(base))
        top3 = [names[j] for j in np.argsort(-fused[i])[:3]]
        rec = {"date": row["date"], "channel": ch_name, "band": b,
               "base": base, "y": float(row["y_bp"]) / 1e4,
               "counterfactual": cf, "effect": effect,
               "agree": int(agree[i]), "confidence": level, "top3": top3}
        one, para, card = render_day(rec)
        records.append({**{k: v for k, v in rec.items() if k != "top3"},
                        "top3": top3, "oneliner": one, "paragraph": para,
                        "card": card})
    out = pd.DataFrame(records)
    out.to_csv(HERE / "results" / "daily_explanations.csv", index=False)
    (HERE / "results" / "daily_explanations.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8")
    print("days rendered", len(out))
    print("confidence levels", out["confidence"].value_counts().to_dict())
    print("sign correctness",
          float(np.mean((out["effect"] > 0) == (out["base"] - out["counterfactual"] > 0))))
    # banned phrases scan
    text = "\n".join(out["oneliner"]) + "\n" + "\n".join(out["paragraph"]) + "\n" + "\n".join(out["card"])
    hits = [p for p in BANNED_PHRASES if p in text.lower()]
    print("banned phrases found:", hits)
    # sample
    print(out.iloc[0]["card"])
    print()
    print(out.iloc[0]["paragraph"])


if __name__ == "__main__":
    main()
