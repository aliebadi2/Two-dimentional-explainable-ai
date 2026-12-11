"""Build data/v1_lag: one-day-lagged sentiment robustness dataset.

`v1` uses s_sent[t] for target t (pre-open assumption). This build replaces the
four x42 sentiment channels with their one-day-lagged versions, and recomputes
the same-day transforms so the score is not double-lagged.

The rest of the table is copied unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "v1" / "dataset.parquet"
OUT = ROOT / "data" / "v1_lag"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(SRC)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # One-day-lagged sentiment level. The rolling channels must also be
    # shifted so they describe the same lagged information set.
    df["s_sent"] = df["s_sent"].shift(1)
    df["s_ma5"] = df["s_ma5"].shift(1)
    df["s_ma20"] = df["s_ma20"].shift(1)
    df["s_std20"] = df["s_std20"].shift(1)

    # Recompute the same-day transforms from the lagged level and lagged rolling stats.
    df["s_surprise"] = df["s_sent"] - df["s_ma5"]
    df["s_z20"] = (df["s_sent"] - df["s_ma20"]) / df["s_std20"].replace(0.0, np.nan)
    df["s_ma5_ma20"] = df["s_ma5"] - df["s_ma20"]
    df["s_std20_chg5"] = df["s_std20"] / df["s_std20"].shift(5).replace(0.0, np.nan) - 1.0
    for c in ["s_n_articles", "s_n_parsed"]:
        df[c] = df[c].shift(1)
    df["s_articles_log"] = np.log1p(df["s_n_articles"].astype(float))
    df["s_parsed_log"] = np.log1p(df["s_n_parsed"].astype(float))
    df["s_parsed_ratio"] = df["s_n_parsed"] / df["s_n_articles"].replace(0.0, np.nan)
    df["s_articles_chg5"] = df["s_articles_log"] - df["s_articles_log"].shift(5)

    df.to_parquet(OUT / "dataset.parquet", index=False)
    out = {
        "version": "v1_lag",
        "source": str(SRC),
        "rows": int(len(df)),
        "sent_shift_days": 1,
        "note": "s_sent and all same-day sentiment transforms lagged one day; other blocks unchanged",
        "s_sent_finite": int(df["s_sent"].notna().sum()),
    }
    (OUT / "BUILD_MANIFEST.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("corr lagged s_sent with target:", round(float(df["s_sent"].corr(df["logret"])), 4))
    print("corr lagged s_sent with prev:", round(float(df["s_sent"].corr(df["logret"].shift(1))), 4))


if __name__ == "__main__":
    main()
