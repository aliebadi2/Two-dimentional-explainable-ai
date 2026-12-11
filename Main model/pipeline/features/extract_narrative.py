import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FEATURES = Path("data/processed/features.parquet")
OUT = Path("data/processed/features_narr.parquet")

NUM = r"([\d,]+(?:\.\d+)?)"


def magnitude(text, word, window=45):
    pos = text.find(word)
    if pos < 0:
        return None
    seg = text[max(0, pos - window): pos + 20]
    m = re.search(rf"({NUM})\s*hezar-billion", seg)
    if m:
        return float(m.group(1).replace(",", "")) * 1000
    m = re.search(rf"({NUM})\s*bn", seg)
    if m:
        return float(m.group(1).replace(",", ""))
    m = re.search(rf"({NUM})\s*billion", seg)
    if m:
        return float(m.group(1).replace(",", ""))
    return None


def extract(df):
    text = df["narrative"].fillna("").str.lower()
    rows = {}

    inflow = text.map(lambda s: magnitude(s, "inflow"))
    outflow = text.map(lambda s: magnitude(s, "outflow"))
    exit_m = text.str.contains(r"retail-money exit|net exit|money exit")
    rows["n_inflow_bn"] = inflow.combine(outflow, lambda a, b: -b if b is not None and not pd.isna(b) else a)
    rows["n_inflow_bn"] = rows["n_inflow_bn"].where(~(rows["n_inflow_bn"].isna() & exit_m), -1.0)

    pos_b = text.str.extract(r"(\d+)%\s*(?:positive|of\s+\S+\s+positive)[^.]*breadth", expand=False).astype(float)
    rows["n_breadth"] = pos_b
    rows["n_breadth"] = rows["n_breadth"].where(~text.str.contains(r"negative (?:closing )?breadth"), -100.0)

    rows["n_usd_k"] = text.str.extract(r"dollar (?:retreating to|at|to)\s*([\d,]+)k", expand=False).str.replace(",", "").astype(float)
    usd_dir = pd.Series(0.0, index=df.index)
    usd_dir = usd_dir.where(~text.str.contains(r"dollar (?:decline|retreat|drop|slide|fell|dip)"), -1.0)
    usd_dir = usd_dir.where(~text.str.contains(r"dollar (?:advance|rise|climb|firm|strengthen)"), 1.0)
    rows["n_usd_dir"] = usd_dir

    rows["n_turnover_bn"] = text.map(lambda s: magnitude(s, "turnover"))
    rows["n_inflow_mention"] = text.str.contains("inflow").astype(int)

    out = df.copy()
    for k, v in rows.items():
        out[k] = v.values if isinstance(v, pd.Series) else v
    return out


def main():
    df = pd.read_parquet(FEATURES)
    df = extract(df)
    df.to_parquet(OUT, index=False)
    cols = [c for c in df.columns if c.startswith("n_")]
    cov = df[cols].notna().sum()
    print(f"saved -> {OUT}")
    print("coverage (non-NaN per new feature):")
    print(cov.to_string())
    print("\nsamples with inflow numbers:")
    print(df[df["n_inflow_bn"].notna()][["date", "n_inflow_bn", "n_breadth"]].tail(15).to_string(index=False))


if __name__ == "__main__":
    main()
