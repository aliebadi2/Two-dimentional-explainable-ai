import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW = Path("data/raw")
OUT = Path("data/processed/cross_features.parquet")

MARKET_COLS = [
    "s_sent", "s_dsent", "i_sent_ret1", "p_ret1", "p_mom5", "p_mom20",
    "x_disp5", "x_ew_gap5", "x_ah_ret5", "r_usd_chg1", "r_usd_chg20", "r_usd_z252",
    "x_prem_z252", "x_brent_chg1", "c_wd_sat", "c_wd_sun",
]


def back_adjust(df, adj_events):
    if not adj_events:
        return df
    df = df.copy()
    factor = pd.Series(1.0, index=df.index)
    for a in adj_events:
        d = pd.to_datetime(str(a["dEven"]), format="%Y%m%d")
        ratio = a["pClosing"] / a["pClosingNotAdjusted"]
        mask = df["date"] <= d
        factor[mask] *= ratio
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c] * factor
    df["volume"] = df["volume"] / factor
    return df


def stock_features(df, ins, industry, age0):
    df = df.sort_values("date").reset_index(drop=True)
    df["insCode"] = ins
    df["industry"] = industry
    df["age_days"] = np.arange(len(df)) + age0
    df["logret"] = np.log(df["close"] / df["close"].shift(1))
    df["gap"] = df["open"] / df["close"].shift(1) - 1
    for k in (1, 2, 3):
        df[f"ret{k}"] = df["close"] / df["close"].shift(k) - 1
    for k in (5, 20):
        df[f"mom{k}"] = df["close"] / df["close"].shift(k) - 1
    df["vol10"] = df["logret"].rolling(10).std()
    df["vol20"] = df["logret"].rolling(20).std()
    df["z20"] = (df["close"] - df["close"].rolling(20).mean()) / df["close"].rolling(20).std()
    df["tov"] = df["volume"] * df["close"]
    df["logtov"] = np.log1p(df["tov"])
    df["tov_z20"] = (df["logtov"] - df["logtov"].rolling(20).mean()) / df["logtov"].rolling(20).std()
    df["target"] = df["logret"].shift(-1)
    return df


def main():
    inst = pd.read_csv(RAW / "tsetmc_instruments.csv", dtype={"insCode": str})
    stocks = inst[inst["type"].astype(str) == "1"].set_index("insCode")
    market = pd.read_parquet("data/processed/features.parquet")[["date"] + MARKET_COLS].copy()
    market["date"] = pd.to_datetime(market["date"])

    parts = []
    n_used = 0
    for f in sorted(RAW.glob("stock_*.csv")):
        ins = f.stem.replace("stock_", "")
        adj_path = RAW / f"adj_{ins}.json"
        adj_events = []
        if adj_path.exists():
            try:
                adj_events = json.loads(adj_path.read_text(encoding="utf-8")).get("priceAdjust", [])
            except Exception:
                pass
        d = pd.read_csv(f, parse_dates=["date"])
        if len(d) < 250:
            continue
        d = back_adjust(d, adj_events)
        industry = stocks.loc[ins, "industry"] if ins in stocks.index else ""
        try:
            industry = int(industry)
        except (ValueError, TypeError):
            industry = -1
        parts.append(stock_features(d, ins, industry, age0=max(0, 250 - len(d)) + 1))
        n_used += 1

    full = pd.concat(parts, ignore_index=True)
    full = full.merge(market, on="date", how="left")
    full = full.dropna(subset=["target", "close", "s_sent"])
    full = full.sort_values(["date", "insCode"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT, index=False)

    print(f"stocks used: {n_used} (min 250 rows history)")
    print(f"rows: {len(full):,}")
    print(f"dates: {full['date'].min().date()} -> {full['date'].max().date()}")
    n_per_day = full.groupby("date").size()
    print(f"stocks per day: median {n_per_day.median():.0f}, min {n_per_day.min()}, max {n_per_day.max()}")
    print(f"universe by era: 2009 {n_per_day.get(pd.Timestamp('2009-06-01'), 0)}, "
          f"2012 {n_per_day.get(pd.Timestamp('2012-06-01'), 0)}, "
          f"2016 {n_per_day.get(pd.Timestamp('2016-06-01'), 0)}, "
          f"2020 {n_per_day.get(pd.Timestamp('2020-06-01'), 0)}, "
          f"2024 {n_per_day.get(pd.Timestamp('2024-06-01'), 0)}")
    ic = full.groupby("date").apply(lambda g: g["ret1"].corr(g["target"]), include_groups=False)
    print(f"rank IC of momentum (ret1 vs target): mean {ic.mean():.4f} (t = {ic.mean() / ic.std() * np.sqrt(len(ic)):.1f})")
    print(f"target std: {full['target'].std():.5f}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
