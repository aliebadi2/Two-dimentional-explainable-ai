"""Evaluation checks for the iter_017 translator."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(HERE / "src"))
from vocabulary import CHANNELS, BANNED_PHRASES, CONFUSABLE  # noqa: E402


def main():
    df = pd.read_csv(HERE / "results" / "daily_explanations.csv")
    daily = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
    sx = np.load(SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    key = np.asarray(sx["region_key"]).reshape(322, 42, 17)
    key_ch = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["channel"])
    names = [str(x) for x in np.load(SX / "keys322.npz", allow_pickle=True)["names"]]
    base_all = np.asarray(np.load(SX / "keys322.npz", allow_pickle=True)["base"])

    checks = {}
    # coverage
    checks["n_days"] = len(df)
    checks["all_have_oneliner"] = bool(df["oneliner"].notna().all())
    checks["all_have_paragraph"] = bool(df["paragraph"].notna().all())
    checks["all_have_card"] = bool(df["card"].notna().all())
    missing_vocab = sorted(set(df["channel"]) - set(CHANNELS))
    checks["missing_vocabulary"] = missing_vocab
    # determinism: rerun a day twice
    import translate as tr
    rec = df.iloc[10]
    one, para, card = tr.render_day({"date": rec["date"], "channel": rec["channel"],
                                     "band": int(rec["band"]), "base": float(rec["base"]),
                                     "y": float(rec["y"]), "counterfactual": float(rec["counterfactual"]),
                                     "agree": int(rec["agree"]), "confidence": rec["confidence"],
                                     "top3": eval(rec["top3"]) if isinstance(rec["top3"], str) else rec["top3"]})
    checks["deterministic"] = bool(one == df.iloc[10]["oneliner"])
    # sign correctness
    effect = df["effect"].to_numpy()
    base = df["base"].to_numpy()
    cf = df["counterfactual"].to_numpy()
    checks["sign_consistent_with_key"] = float(np.mean(np.sign(effect) == np.sign(base - cf)))
    # counterfactual consistency vs the exact key (recompute independently)
    ok = []
    for i, row in df.iterrows():
        c = names.index(row["channel"]); b = int(row["band"])
        ok.append(abs((base_all[i] - key[i, c, b]) - row["counterfactual"]) < 1e-9)
    checks["counterfactual_matches_key"] = float(np.mean(ok))
    # banned phrases
    text = "\n".join(df["oneliner"]) + "\n" + "\n".join(df["paragraph"]) + "\n" + "\n".join(df["card"])
    hits = [p for p in BANNED_PHRASES if p in text.lower()]
    checks["banned_phrases"] = hits
    # traceability: numbers in text should match fields
    tr_ok = []
    for i, row in df.iterrows():
        for num in [f"{row['base']*1e4:+.0f}"]:
            tr_ok.append(num.replace("bp", "") in row["card"])
    checks["base_number_in_card"] = float(np.mean(tr_ok))
    # confidence distribution vs actual correctness (calibration)
    df["correct"] = (daily["channel_top1"] == 1).astype(int)
    cal = df.groupby("confidence")["correct"].mean().to_dict()
    counts = df.groupby("confidence").size().to_dict()
    checks["calibration"] = {k: {"n": counts[k], "channel_top1_rate": round(v, 3)}
                             for k, v in cal.items()}
    # wrong-channel days mention the family
    fam_hits = []
    for i, row in df.iterrows():
        if row["correct"] == 0:
            true_ch = daily.iloc[i]["true_channel"]
            fam = CHANNELS.get(true_ch, (true_ch, "?", ""))[1]
            fam_hits.append(fam in row["card"] or true_ch in row["card"])
    checks["failure_day_mentions_true_family"] = float(np.mean(fam_hits)) if fam_hits else None
    print(json.dumps(checks, indent=2, default=str))
    (HERE / "results" / "eval_checks.json").write_text(
        json.dumps(checks, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
