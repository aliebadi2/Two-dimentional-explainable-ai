"""Demo report + mechanical readability and comprehension checks."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SRC18 = XAI / "iter_018_translator_v2" / "results"
sys.path.insert(0, str(XAI / "iter_018_translator_v2" / "src"))
from vocabulary import CHANNELS  # noqa: E402


def syllables(word):
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    return max(1, len(groups))


def flesch(text):
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    if not sents or not words:
        return float("nan")
    syl = sum(syllables(w) for w in words)
    wps = len(words) / len(sents)
    spw = syl / len(words)
    return 206.835 - 1.015 * wps - 84.6 * spw


def pick_days(df, daily):
    rng = np.random.default_rng(7)
    picks = []
    conf_up = df[(df.confidence == "high") & (df.base > 0) & (daily.channel_top1 == 1)]
    conf_up_wrong = df[(df.confidence == "high") & (df.base > 0) & (daily.channel_top1 == 0)]
    conf_dn = df[(df.confidence == "medium_high") & (df.base < 0)]
    low_ok = df[(df.confidence == "low") & (daily.channel_top1 == 1)]
    low_wrong = df[(df.confidence == "low") & (daily.channel_top1 == 0)]
    hint = df[df.paragraph.str.contains("note of honesty")]
    for pool, n in ((conf_up, 3), (conf_up_wrong, 1), (conf_dn, 2),
                    (low_ok, 2), (low_wrong, 2), (hint, 3)):
        if len(pool):
            idx = rng.choice(pool.index.to_numpy(), size=min(n, len(pool)), replace=False)
            picks.extend(idx.tolist())
    seen, uniq = set(), []
    for i in picks:
        if i not in seen:
            seen.add(i); uniq.append(i)
    return uniq


def main():
    df = pd.read_csv(SRC18 / "daily_explanations.csv")
    daily = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")

    # ---- demo report ----
    picks = pick_days(df, daily)
    lines = ["# What the model was reading — demo days", "",
             "Fifteen days drawn from the 322-day evaluation sample, spanning "
             "confident and weak model calls, up and down predictions, and days "
             "where the explanation is right and wrong. All text is generated "
             "deterministically; every number traces to a graded field.", ""]
    for i in picks:
        lines.append(df.iloc[i]["card"])
        lines.append("")
    (HERE / "results" / "demo_days.md").write_text("\n".join(lines), encoding="utf-8")
    print("demo days:", len(picks))

    # ---- readability ----
    paras = df["paragraph"].astype(str)
    lens = paras.apply(lambda t: np.mean([len(s.split()) for s in re.split(r"[.!?]+", t) if s.strip()]))
    fr = paras.apply(flesch)
    cards = df["card"].astype(str)
    fr_card = cards.apply(flesch)
    numbers = cards.apply(lambda t: len(re.findall(r"[+-]?\d+ bp", t)))
    plain_names = df["channel"].map(lambda c: CHANNELS.get(c, (c,))[0])
    consistent = bool(df.assign(p=plain_names).groupby("channel")["p"].nunique().max() == 1)
    read = {
        "paragraph_words_per_sentence": {"mean": float(lens.mean()),
                                         "p95": float(lens.quantile(0.95))},
        "paragraph_flesch": {"mean": float(fr.mean()), "p5": float(fr.quantile(0.05)),
                             "p95": float(fr.quantile(0.95))},
        "card_flesch": {"mean": float(fr_card.mean())},
        "bp_numbers_per_card": {"mean": float(numbers.mean()),
                                "max": int(numbers.max())},
        "channel_name_consistent": consistent,
        "honesty_note_rate": float(df["paragraph"].str.contains("note of honesty").mean()),
        "wrong_channel_rate": float((daily.channel_top1 == 0).mean()),
    }
    print(json.dumps(read, indent=2))

    # ---- comprehension proxy ----
    rng = np.random.default_rng(11)
    sample = rng.choice(len(df), size=40, replace=False)
    scores = {q: 0 for q in range(1, 6)}
    for i in sample:
        row = df.iloc[i]
        card = row["card"]
        plain, _, _ = CHANNELS.get(row["channel"], (row["channel"],))
        if plain in card:
            scores[1] += 1
        if ("pushes the call up" in card and row["effect"] > 0) or \
           ("pushes the call down" in card and row["effect"] < 0):
            scores[2] += 1
        cf_str = f"{row['counterfactual']*1e4:+.0f} bp"
        if cf_str in card:
            scores[3] += 1
        if f"Confidence: {row['confidence']}" in card or \
           f"**Confidence:** {row['confidence']}" in card:
            scores[4] += 1
        y_str = f"{row['y']*1e4:+.0f} bp"
        if y_str in card:
            scores[5] += 1
    comp = {f"q{k}": {"correct": v, "rate": round(v / 40, 3)} for k, v in scores.items()}
    print(json.dumps(comp, indent=2))
    (HERE / "results" / "readability_checks.json").write_text(
        json.dumps({"readability": read, "comprehension": comp}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
