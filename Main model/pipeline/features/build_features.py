import pandas as pd
import numpy as np
import jdatetime
import json
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed/features.parquet")

EW_INSCODE = "67130298613737946"
PRICE_EW_INSCODE = "8384385859414435"
FREE_FLOAT_INSCODE = "49579049405614711"
INDUSTRY_INSCODE = "43754960038275285"
MKT1_INSCODE = "62752761908615603"
MKT2_INSCODE = "71704845530629737"
KEY_SECTORS = {
    "x_sec_flz_ret5": "32453344048876642",
    "x_sec_khod_ret5": "20213770409093165",
    "x_sec_shim_ret5": "33626672012415176",
    "x_sec_bank_ret5": "72002976013856737",
    "x_sec_daro_ret5": "3615666621538524",
    "x_sec_naft_ret5": "12331083953323969",
}
IFB_INSCODE = "43685683301327984"
IFB_EW_INSCODE = "3454456635278563"
AHROM_INSCODE = "17914401175772326"


def load_indices():
    manifest = pd.read_csv(RAW / "idx_manifest.csv", dtype={"insCode": str})
    sector_rows = manifest[manifest["name"].str.match(r"^\d")]
    sector_ins = sector_rows["insCode"].tolist()
    frames = {}
    for ins in manifest["insCode"]:
        f = RAW / f"idx_{ins}.csv"
        if f.exists():
            d = pd.read_csv(f, parse_dates=["date"])
            if len(d):
                frames[ins] = d.set_index("date")["close"]
    closes = pd.DataFrame(frames).sort_index()
    return closes, sector_ins


def load_ahrom():
    df = pd.read_csv(RAW / "tsetmc_ahrom.csv", parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    df["turnover"] = df["volume"] * df["close"]
    return df


def load_ifb():
    out = pd.DataFrame()
    for name, ins in [("x_ifb", IFB_INSCODE), ("x_ifb_ew", IFB_EW_INSCODE)]:
        f = RAW / f"idx_{ins}.csv"
        if f.exists():
            d = pd.read_csv(f, parse_dates=["date"]).set_index("date")["close"].rename(name)
            out = pd.concat([out, d], axis=1)
    return out


def load_global():
    out = pd.DataFrame()
    for name, fname in [("x_brent", "yahoo_brent.json"), ("x_xau", "yahoo_xau.json")]:
        f = RAW / fname
        if f.exists():
            with open(f) as fh:
                d = json.load(fh)
            idx = pd.to_datetime(d["timestamps"], unit="s", utc=True).tz_localize(None).normalize()
            s = pd.Series(d["close"], index=idx)
            out[name] = s
    return out


def add_extended(df, tedpix_close):
    closes, sector_ins = load_indices()
    ahrom = load_ahrom()
    ifb = load_ifb()
    glob = load_global()
    reg_usd = df.set_index("date")["r_usd"].copy()
    sekkee = df.set_index("date")["r_sekee"].copy()

    x = pd.DataFrame(index=df.set_index("date").index)

    ted_ret5 = tedpix_close / tedpix_close.shift(5) - 1
    for ins in sector_ins:
        if ins not in closes.columns:
            continue
        closes[f"sret5_{ins}"] = closes[ins] / closes[ins].shift(5) - 1
        closes[f"sret20_{ins}"] = closes[ins] / closes[ins].shift(20) - 1
    daily = pd.DataFrame({ins: closes[ins].pct_change() for ins in sector_ins if ins in closes.columns})
    active = [ins for ins in sector_ins if ins in closes.columns and daily[ins].std(skipna=True) > 0.0005]
    sect5 = closes[[f"sret5_{i}" for i in active if f"sret5_{i}" in closes.columns]]
    sect20 = closes[[f"sret20_{i}" for i in active if f"sret20_{i}" in closes.columns]]
    x["x_disp5"] = sect5.std(axis=1)
    x["x_disp20"] = sect20.std(axis=1)
    x["x_sec_mean5"] = sect5.mean(axis=1)
    print(f"   sectors: {len(active)} active of {len(sector_ins)} (frozen excluded)")

    for col, ins in KEY_SECTORS.items():
        if ins in closes.columns:
            x[col] = closes[ins] / closes[ins].shift(5) - 1

    def gap5(ins, name):
        if ins in closes.columns:
            s = closes[ins]
            x[name] = s / s.shift(5) - 1

    gap5(EW_INSCODE, "x_ew_ret5")
    gap5(PRICE_EW_INSCODE, "x_pew_ret5")
    gap5(FREE_FLOAT_INSCODE, "x_ff_ret5")
    gap5(INDUSTRY_INSCODE, "x_ind_ret5")
    gap5(MKT1_INSCODE, "x_mkt1_ret5")
    gap5(MKT2_INSCODE, "x_mkt2_ret5")
    if "x_ew_ret5" in x.columns:
        x["x_ew_gap5"] = ted_ret5 - x["x_ew_ret5"]
    if "x_ff_ret5" in x.columns:
        x["x_ff_gap5"] = ted_ret5 - x["x_ff_ret5"]
    if "x_mkt1_ret5" in x.columns and "x_mkt2_ret5" in x.columns:
        x["x_mkt21_gap5"] = x["x_mkt2_ret5"] - x["x_mkt1_ret5"]

    if len(ahrom):
        x["x_ah_ret5"] = ahrom["close"] / ahrom["close"].shift(5) - 1
        logtov = np.log(ahrom["turnover"])
        x["x_ah_tov_z60"] = (logtov - logtov.rolling(60).mean()) / logtov.rolling(60).std()
        x["x_ah_tov_chg20"] = logtov / logtov.shift(20) - 1

    for col in ifb.columns:
        x[col + "_ret5"] = ifb[col] / ifb[col].shift(5) - 1
    if "x_ifb_ret5" in x.columns:
        x["x_ifb_gap5"] = ted_ret5 - x["x_ifb_ret5"]

    for col in ["x_brent", "x_xau"]:
        if col in glob.columns:
            s = glob[col].reindex(x.index, method="ffill", limit=4)
            x[f"{col}_chg1"] = s / s.shift(1) - 1
            x[f"{col}_chg20"] = s / s.shift(20) - 1
            clean = np.log(s.dropna())
            x[f"{col}_z252"] = (clean - clean.rolling(252).mean()) / clean.rolling(252).std()

    if "x_xau" in glob.columns:
        xau_a = glob["x_xau"].reindex(x.index, method="ffill", limit=4)
        usd_a = reg_usd.reindex(x.index, method="ffill", limit=4)
        sek_a = sekkee.reindex(x.index, method="ffill", limit=4)
        prem = np.log(sek_a) - np.log(xau_a) - np.log(usd_a)
        x["x_prem"] = prem
        clean_p = prem.dropna()
        x["x_prem_z252"] = (clean_p - clean_p.rolling(252).mean()) / clean_p.rolling(252).std()
        x["x_prem_chg20"] = prem / prem.shift(20) - 1

    x = x.reindex(df.set_index("date").index)
    for col in x.columns:
        x[col] = x[col].shift(1)

    wd = pd.to_datetime(df["date"]).dt.dayofweek
    df["c_wd_sat"] = (wd == 5).astype(int)
    df["c_wd_sun"] = (wd == 6).astype(int)

    df = df.merge(x.reset_index().rename(columns={"index": "date"}), on="date", how="left")
    return df


def load_price():
    df = pd.read_csv(RAW / "tsetmc_tedpix.csv", parse_dates=["date"])
    df["logret"] = np.log(df["close"] / df["close"].shift(1))
    for k in (5, 20, 60):
        df[f"p_mom{k}"] = df["close"] / df["close"].shift(k) - 1
    df["p_rsi14"] = rsi(df["close"], 14)
    log_close = np.log(df["close"])
    ema12 = log_close.ewm(span=12, adjust=False).mean()
    ema26 = log_close.ewm(span=26, adjust=False).mean()
    df["p_macd"] = ema12 - ema26
    df["p_macd_signal"] = df["p_macd"].ewm(span=9, adjust=False).mean()
    df["p_macd_hist"] = df["p_macd"] - df["p_macd_signal"]
    for k in (10, 20):
        df[f"p_vol{k}"] = df["logret"].rolling(k).std()
    df["p_z20"] = (df["close"] - df["close"].rolling(20).mean()) / df["close"].rolling(20).std()
    df["p_dd252"] = df["close"] / df["close"].rolling(252).max() - 1
    price_feats = [c for c in df.columns if c.startswith("p_")]
    df[price_feats] = df[price_feats].shift(1)
    df["p_ret1"] = df["logret"].shift(1)
    df["p_ret2"] = df["logret"].shift(2)
    df["p_ret3"] = df["logret"].shift(3)
    price_feats = [c for c in df.columns if c.startswith("p_")]
    return df[["date", "close", "logret"] + price_feats]


def rsi(series, period):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def load_regime():
    def rd(name, key):
        return pd.read_csv(RAW / f"tgju_{name}.csv", parse_dates=["date"])[
            ["date", "high", "low", "close"]
        ].rename(columns={"high": f"{key}_high", "low": f"{key}_low", "close": f"r_{key}"})

    reg = rd("usd", "usd").merge(rd("sekee", "sekee"), on="date", how="outer").merge(
        rd("geram18", "gold18"), on="date", how="outer")
    for key in ["usd", "sekee", "gold18"]:
        reg[f"r_{key}_chg1"] = reg[f"r_{key}"] / reg[f"r_{key}"].shift(1) - 1
        reg[f"r_{key}_chg20"] = reg[f"r_{key}"] / reg[f"r_{key}"].shift(20) - 1
        reg[f"r_{key}_range"] = (reg[f"{key}_high"] - reg[f"{key}_low"]) / reg[f"r_{key}"]
    usd_s = reg["r_usd"].dropna()
    log_usd = np.log(usd_s)
    reg["r_usd_z252"] = (log_usd - log_usd.rolling(252).mean()) / log_usd.rolling(252).std()
    reg = reg.set_index("date")
    reg = reg.shift(1)
    for col in reg.columns:
        reg[f"f_{col}"] = reg[col].notna().astype(int)
    return reg


def load_sentiment():
    df = pd.read_csv("data/raw/alpha_all_days.csv", parse_dates=["gregorian"])
    df = df.rename(columns={"gregorian": "date", "daily_aggregate": "s_sent", "n_articles": "s_n_articles",
                            "n_parsed": "s_n_parsed", "is_open_day": "s_is_open_day",
                            "tedpix": "csv_close", "tedpix_daily_pct": "csv_pct",
                            "dominant_narrative": "narrative"})
    df = df[["date", "s_sent", "s_n_articles", "s_n_parsed", "s_is_open_day", "csv_close", "csv_pct",
             "prompt_tokens", "completion_tokens", "narrative"]]
    df["s_dsent"] = df["s_sent"] - df["s_sent"].shift(1)
    df["s_ma5"] = df["s_sent"].rolling(5).mean().shift(1)
    df["s_ma20"] = df["s_sent"].rolling(20).mean().shift(1)
    df["s_std20"] = df["s_sent"].rolling(20).std().shift(1)
    return df


def load_calendar(dates):
    cal = pd.DataFrame({"date": dates})
    cal["c_weekday"] = cal["date"].dt.dayofweek
    cal["c_month"] = cal["date"].dt.month
    cal["c_gap"] = cal["date"].diff().dt.days.fillna(0)
    cal["c_jmonth"] = [jdatetime.date.fromgregorian(date=d.date()).month for d in cal["date"]]
    cal["c_nowruz"] = (cal["c_jmonth"] == 1).astype(int)
    for wd in range(7):
        cal[f"c_wd_{wd}"] = (cal["c_weekday"] == wd).astype(int)
    cal["c_month_sin"] = np.sin(2 * np.pi * cal["c_month"] / 12)
    cal["c_month_cos"] = np.cos(2 * np.pi * cal["c_month"] / 12)
    cal["c_jmonth_sin"] = np.sin(2 * np.pi * cal["c_jmonth"] / 12)
    cal["c_jmonth_cos"] = np.cos(2 * np.pi * cal["c_jmonth"] / 12)
    return cal


def add_eras(df):
    era_edges = [
        ("e_2011_2015", "2011-01-01", "2015-07-13"),
        ("e_jcpoa", "2015-07-14", "2018-05-07"),
        ("e_maxp", "2018-05-08", "2021-04-05"),
        ("e_post2021", "2021-04-06", "2100-01-01"),
    ]
    for name, lo, hi in era_edges:
        df[name] = ((df["date"] >= lo) & (df["date"] <= hi)).astype(int)
    events = {
        "ev_us_withdrawal": "2018-05-08",
        "ev_fuel_protests": "2019-11-15",
        "ev_covid": "2020-03-15",
        "ev_israel_strike": "2024-04-14",
        "ev_hormuz": "2025-06-15",
        "ev_jcpoa_impl": "2016-01-16",
    }
    pos = pd.Series(np.arange(len(df)))
    for name, anchor in events.items():
        anchor_pos = (df["date"] - pd.Timestamp(anchor)).abs().idxmin()
        df[name] = (np.abs(pos - anchor_pos) <= 7).astype(int)
    return df


def main():
    price = load_price()
    reg = load_regime()
    sent = load_sentiment()

    df = price.merge(sent, on="date", how="left").merge(reg, left_on="date", right_index=True, how="left")
    flag_cols = [c for c in df.columns if c.startswith("f_")]
    df[flag_cols] = df[flag_cols].fillna(0).astype(int)
    df = df.merge(load_calendar(df["date"]), on="date", how="left")
    df = add_eras(df)
    df["i_sent_ret1"] = df["s_sent"] * df["p_ret1"]
    df["i_sent_vol20"] = df["s_sent"] * df["p_vol20"]
    from extract_narrative import extract
    df = extract(df)
    df = add_extended(df, df.set_index("date")["close"])

    check = df.dropna(subset=["csv_close", "close"])
    mismatch = (check["close"] - check["csv_close"]).abs()
    print(f"tsetmc close vs csv tedpix: max abs diff = {mismatch.max():.2f}, rows diff > 0.5: {(mismatch > 0.5).sum()}")
    pct_ok = df.dropna(subset=["csv_pct"])
    print(f"corr(csv_pct, logret*100) = {pct_ok['csv_pct'].corr(pct_ok['logret'] * 100):.4f}")

    df = df.sort_values("date").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    s = df["s_sent"]
    echo = df["s_sent"].corr(df["logret"].shift(1) * 100)
    same = df["s_sent"].corr(df["logret"] * 100)
    print(f"rows: {len(df)}, {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"features: {df.shape[1]} columns")
    print(f"echo check corr(sent_t, ret_{'{t-1}'}) = {echo:.4f} | same-day corr(sent_t, ret_t) = {same:.4f}")
    nan_cols = df.isna().sum()
    nan_cols = nan_cols[nan_cols > 0]
    if len(nan_cols):
        print("NaN counts per feature:")
        print(nan_cols.to_string())
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
