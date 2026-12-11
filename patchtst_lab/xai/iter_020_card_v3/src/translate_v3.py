"""Translator v3: direction-corrected counterfactuals + time line + channel-level counterfactual."""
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
from vocabulary import CHANNELS, FAMILY_FALLBACK, FAMILY_PHRASE, band_phrase, band_short, BANNED_PHRASES  # noqa: E402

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
BASE_RATES = {"high": 0.48, "medium_high": 0.42, "medium_low": 0.38, "low": 0.25}


def channel_of(name):
    return CHANNELS.get(name, (name, FAMILY_FALLBACK, "this series"))


def confidence_bin(abs_base, base, terc):
    q1, q2 = terc
    up = base > 0
    if abs_base >= q2:
        return "high" if up else "medium_high"
    if abs_base >= q1:
        return "medium_high" if up else "medium_low"
    return "low"


def time_phrase(t: int) -> str:
    """8/4 front-end: frame t covers days [4t-4, 4t+4) of the 48-day window."""
    days_back = 48 - 4 * t
    if days_back <= 5:
        return "the most recent days"
    if days_back <= 10:
        return "the past two weeks"
    if days_back <= 16:
        return "two to three weeks back"
    if days_back <= 24:
        return "about a month back"
    if days_back <= 36:
        return "five to seven weeks back"
    return "the oldest part, six-plus weeks back"


def time_short(t: int) -> str:
    days_back = 48 - 4 * t
    if days_back <= 5:
        return "the most recent days"
    if days_back <= 10:
        return "the last two weeks"
    if days_back <= 16:
        return "two to three weeks back"
    if days_back <= 24:
        return "about a month back"
    return "the oldest weeks of the window"


CONF_TEXT = {
    "high": "Confidence: high. The model's conviction is strong and the call is "
            "positive; on days like this the selected channel matches the exact "
            "key about {rate:.0%} of the time.",
    "medium_high": "Confidence: medium-high. On days like this the selected "
                   "channel matches the exact key about {rate:.0%} of the time.",
    "medium_low": "Confidence: medium-low. On days like this the selected channel "
                  "matches the exact key about {rate:.0%} of the time.",
    "low": "Confidence: low. The model's conviction is weak; the selected channel "
           "matches the exact key only about {rate:.0%} of the time. Treat this "
           "explanation as a rough indication at best.",
}


def bp(x):
    return f"{x*1e4:+.0f} bp"


def render_day(rec):
    plain, family, meaning = channel_of(rec["channel"])
    band = int(rec["band"])
    base = rec["base"]
    direction = np.sign(base)
    # direction-corrected quantities
    push_cell = rec["effect"] * direction          # signed contribution of the selected cell
    cf_cell = base - push_cell                      # forecast with the cell's content removed
    push_ch = rec["ch_effect"] * direction          # contribution of the whole channel
    cf_ch = base - push_ch                          # forecast with the whole series zeroed
    level = rec["confidence"]
    top3 = rec["top3"]
    t = int(rec["time_frame"])

    cell_dir = "upward" if push_cell > 0 else ("downward" if push_cell < 0 else "not at all")
    one = (f"The model leaned on {band_short(band)} of {plain}, read from "
           f"{time_short(t)} ({push_cell*1e4:+.0f} bp of its {base*1e4:+.0f} bp call).")

    parts = []
    parts.append(f"**What the model was reading:** {plain} — {meaning}. "
                 f"This is the input channel whose absence would change today's "
                 f"forecast the most.")
    parts.append(f"**What kind of signal it was reading:** {band_phrase(band)}, "
                 f"not its day-to-day spikes.")
    parts.append(f"**When it was reading it:** {time_phrase(t)} of the 48-day "
                 f"input window.")
    if push_cell != 0:
        parts.append(f"**Direction:** this content pushed the forecast "
                     f"**{cell_dir}**. Without this band of the series, the call "
                     f"would have been about **{bp(cf_cell)} instead of {bp(base)}**.")
    else:
        parts.append("**Direction:** this content did not move the forecast.")
    if abs(push_ch) < 0.0005:
        parts.append(f"**Whole-series check:** zeroing the entire {plain} series "
                     f"would barely move the call ({bp(cf_ch)}); other inputs "
                     f"compensate for it. The band above is where the model reads "
                     f"it, but the series is not load-bearing on its own.")
    else:
        parts.append(f"**Whole-series check:** zeroing the entire {plain} series "
                     f"would move the call to **{bp(cf_ch)}** from {bp(base)} — "
                     f"that is the total dependence on this input.")
    parts.append(CONF_TEXT[level].format(rate=BASE_RATES[level]))
    if not rec["top3_hit"] and rec.get("true_channel"):
        parts.append(f"**A note of honesty:** the exact key's top channel this day was "
                     f"`{rec['true_channel']}` — {FAMILY_PHRASE.get(rec['true_family'], rec['true_family'])}. "
                     f"The selector picked a different member of a related family; "
                     f"the explanation above is attached to the wrong series.")
    paragraph = "\n\n".join(parts)

    card = [f"### {rec['date']} — the model called {bp(base)}, and the market moved {bp(rec['y'])}.", ""]
    card.append(f"- **Channel selected:** {plain} (`{rec['channel']}`, {family})")
    card.append(f"- **Band selected:** {band} of 17 — {band_phrase(band)}")
    card.append(f"- **Time frame:** {t} of 13 — {time_phrase(t)} of the window")
    if top3:
        cands = "; ".join(f"{channel_of(c)[0]} ({channel_of(c)[2][:60]}...)"
                          if len(channel_of(c)[2]) > 60 else f"{channel_of(c)[0]} ({channel_of(c)[2]})"
                          for c in top3)
        card.append(f"- **Backup candidates (top-3):** {cands}")
    card.append(f"- **Cell effect:** {'pushes the call up' if push_cell > 0 else ('pushes the call down' if push_cell < 0 else 'no effect')} "
                f"({push_cell*1e4:+.0f} bp); without it the call would be {bp(cf_cell)}")
    card.append(f"- **Whole-series effect:** {push_ch*1e4:+.0f} bp; zeroing the entire series "
                f"gives {bp(cf_ch)}")
    card.append(f"- **Scope agreement:** {rec['agree']} of 6 (a fact, not a reliability signal)")
    card.append(f"- **Confidence:** {level} — base rate {BASE_RATES[level]:.0%}")
    card.append(f"- **Prediction:** {bp(base)}; realized {bp(rec['y'])}")
    card = "\n".join(card)
    return one, paragraph, card


def main():
    df = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
    z = {k: np.load(SX / v, allow_pickle=True) for k, v in CL.items()}
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    N, C = key_ch.shape
    sx32 = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    key32 = np.asarray(sx32["region_key"]).reshape(N, C, 17)
    sx8 = np.load(SX / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz", allow_pickle=True)
    imp8 = np.asarray(sx8["imp"]).reshape(N, C, 13)
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    base_all = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(N)])
             for k, v in z.items()}
    fused = sum(W[k] * ranks[k] for k in W)
    agree = np.zeros(N, dtype=int)
    for i in range(N):
        tops = [int(np.argmax(np.asarray(z[k]["ch_score"])[i])) for k in CL]
        agree[i] = int(np.max(np.bincount(tops, minlength=C)))
    terc = np.quantile(np.abs(base_all), [1 / 3, 2 / 3])

    records = []
    for i, row in df.iterrows():
        ch_name = row["selected_channel"]
        c = names.index(ch_name)
        b = int(row["selected_band"])
        base = float(base_all[i])
        direction = np.sign(base)
        effect = float(key32[i, c, b])
        ch_effect = float(key_ch[i, c])
        push_cell = effect * direction
        cf_cell = base - push_cell
        push_ch = ch_effect * direction
        cf_ch = base - push_ch
        t = int(np.argmax(imp8[i, c]))
        level = confidence_bin(abs(base), base, terc)
        top3 = [names[j] for j in np.argsort(-fused[i])[:3]]
        top3_hit = bool(names[int(np.argmax(key_ch[i]))] in top3)
        true_name = row["true_channel"]
        rec = {"date": row["date"], "channel": ch_name, "band": b, "time_frame": t,
               "base": base, "y": float(row["y_bp"]) / 1e4,
               "effect": effect, "ch_effect": ch_effect,
               "push_cell": push_cell, "cf_cell": cf_cell,
               "push_ch": push_ch, "cf_ch": cf_ch,
               "agree": int(agree[i]), "confidence": level, "top3": top3,
               "top3_hit": top3_hit, "true_channel": true_name,
               "true_family": channel_of(true_name)[1]}
        one, para, card = render_day(rec)
        records.append({k: v for k, v in rec.items()} |
                       {"oneliner": one, "paragraph": para, "card": card})
    out = pd.DataFrame(records)
    out.to_csv(HERE / "results" / "daily_explanations.csv", index=False)
    (HERE / "results" / "daily_explanations.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8")
    print("days", len(out))
    text = "\n".join(out["oneliner"]) + "\n" + "\n".join(out["paragraph"]) + "\n" + "\n".join(out["card"])
    print("banned", [p for p in BANNED_PHRASES if p in text.lower()])
    # how many days changed vs v2?
    v2 = pd.read_csv(XAI / "iter_018_translator_v2" / "results" / "daily_explanations.csv")
    changed = (v2["counterfactual"].to_numpy() != out["cf_cell"].to_numpy()).sum()
    print("days whose cell counterfactual changed vs v2:", int(changed))
    small = (out["push_ch"].abs() < 0.0005).sum()
    print("days where the whole-series effect is negligible:", int(small))


if __name__ == "__main__":
    main()
