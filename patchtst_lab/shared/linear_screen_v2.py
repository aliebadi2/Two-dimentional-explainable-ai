"""Linear screen for dataset v2 feature additions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v2" / "dataset.parquet"

from linear_screen import (PRICE_BASE, SENT_BASE, CROSS, INDEX,
                           fit_ols, pearson)

G = json.loads((ROOT / "data" / "v2" / "groups.json").read_text())


def main():
    df = pd.read_parquet(DATA)
    df["date"] = pd.to_datetime(df["date"])
    ok = df["target"].notna() & df["s_sent"].notna()
    df = df.loc[ok].reset_index(drop=True).iloc[256:].reset_index(drop=True)
    print("sample", len(df), df["date"].min().date(), df["date"].max().date())
    base = SENT_BASE + PRICE_BASE + CROSS + INDEX
    sets = {
        "x42": base,
        "x42+cs_new": base + G["cs_new"],
        "x42+ix_new": base + G["ix_new"],
        "x42+inter": base + G["interactions"],
        "x42+cs+ix": base + G["cs_new"] + G["ix_new"],
        "x42+all_new": base + G["cs_new"] + G["ix_new"] + G["interactions"],
    }
    anchors = ["2019-01-01","2020-01-01","2021-01-01","2022-01-01",
               "2023-01-01","2024-01-01","2025-01-01","2026-01-01"]
    rows = []
    for name, cols in sets.items():
        cols = [c for c in dict.fromkeys(cols) if c in df.columns]
        vals = {}
        for anchor in anchors:
            tr = df["date"] < anchor
            te = (df["date"] >= anchor) & (df["date"] < str(int(anchor[:4]) + 1) + anchor[4:])
            if tr.sum() < 300 or te.sum() < 30:
                continue
            pred = fit_ols(df.loc[tr, cols].to_numpy(float), df.loc[tr, "target"].to_numpy(float),
                           df.loc[te, cols].to_numpy(float), alpha=1.0)
            vals[anchor[:4]] = round(pearson(pred, df.loc[te, "target"].to_numpy(float)), 4)
        rows.append({"set": name, "n_features": len(cols), **vals})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    ycols = [c for c in out.columns if c.isdigit()]
    out["mean_dev"] = out[ycols[:4]].mean(axis=1)
    out["mean_conf"] = out[ycols[4:]].mean(axis=1)
    print("\nmeans")
    print(out[["set","n_features","mean_dev","mean_conf"]].to_string(index=False))
    (ROOT / "shared" / "linear_screen_v2.json").write_text(out.to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
