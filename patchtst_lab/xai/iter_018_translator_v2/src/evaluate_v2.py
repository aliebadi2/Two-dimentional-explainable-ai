"""Evaluation for translator v2: coverage, calibration, family hints."""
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
from vocabulary import CHANNELS, BANNED_PHRASES, FAMILY_PHRASE  # noqa: E402


def main():
    df = pd.read_csv(HERE / "results" / "daily_explanations.csv")
    daily = pd.read_csv(XAI / "iter_009_fusion" / "results" / "daily_final.csv")
    correct = (daily["channel_top1"] == 1).astype(int)
    checks = {}
    checks["n_days"] = len(df)
    checks["missing_vocabulary"] = sorted(set(df["channel"]) - set(CHANNELS))
    checks["levels_present"] = bool(df["oneliner"].notna().all() and
                                    df["paragraph"].notna().all() and
                                    df["card"].notna().all())
    text = "\n".join(df["oneliner"]) + "\n" + "\n".join(df["paragraph"]) + "\n" + "\n".join(df["card"])
    checks["banned_phrases"] = [p for p in BANNED_PHRASES if p in text.lower()]
    checks["sign_consistent"] = float(np.mean(np.sign(df["effect"]) ==
                                              np.sign(df["base"] - df["counterfactual"])))
    # calibration: monotone across bins?
    cal = {}
    for level in ("high", "medium_high", "medium_low", "low"):
        m = (df["confidence"] == level).to_numpy()
        cal[level] = {"n": int(m.sum()), "top1_rate": round(float(correct[m].mean()), 3)}
    checks["calibration"] = cal
    rates = [cal[k]["top1_rate"] for k in ("high", "medium_high", "medium_low", "low")]
    checks["calibration_monotone"] = bool(all(a >= b for a, b in zip(rates, rates[1:])))
    # family hints on wrong-channel days
    wrong = df[(daily["channel_top1"] == 0).to_numpy()]
    hints = wrong["paragraph"].str.contains("note of honesty").sum()
    checks["family_hints_on_wrong_days"] = int(hints)
    checks["wrong_days_total"] = int(len(wrong))
    # hint accuracy: does the hint name the true channel?
    hit = 0
    for i, row in wrong.iterrows():
        if "note of honesty" in row["paragraph"]:
            if row["true_channel"] in row["paragraph"]:
                hit += 1
    checks["hint_names_true_channel"] = hit
    # determinism spot check
    import translate_v2 as tr
    rec = df.iloc[7]
    one, _, _ = tr.render_day({"date": rec["date"], "channel": rec["channel"],
                               "band": int(rec["band"]), "base": float(rec["base"]),
                               "y": float(rec["y"]), "counterfactual": float(rec["counterfactual"]),
                               "effect": float(rec["effect"]), "agree": int(rec["agree"]),
                               "confidence": rec["confidence"],
                               "top3": eval(rec["top3"]), "top3_hit": bool(rec["top3_hit"]),
                               "true_channel": rec["true_channel"], "true_family": rec["true_family"]})
    checks["deterministic"] = bool(one == df.iloc[7]["oneliner"])
    print(json.dumps(checks, indent=2))
    (HERE / "results" / "eval_checks.json").write_text(json.dumps(checks, indent=2),
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
