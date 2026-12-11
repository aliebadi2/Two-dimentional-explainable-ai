"""Build the PatchTST Lab dataset v1.

Sources (copied, read-only):
  data/source/features.parquet        -- frozen 4,272 x 137 daily feature table
  data/source/cross_features.parquet  -- 1,070,630 stock-day rows (455 stocks)
  data/source/panel_prices.parquet    -- 52 local index series, 210,901 rows
  data/source/series_index.csv

Output:
  data/v1/dataset.parquet             -- one row per TSE trading day
  data/v1/feature_dictionary.md       -- definitions, timing, coverage
  data/v1/BUILD_MANIFEST.json         -- hashes, row counts, timing audit

Timing contract
---------------
Target: logret[t] = ln(close[t] / close[t-1]).
Feature row t must be known before the day-t open:
  * price/technical/cross-section/index/FX/gold/global levels: as of t-1
  * morning sentiment s_sent[t]: dated t; pre-open availability unverified
Every derived block is shifted so that row t only uses source data <= t-1
(except s_sent and its same-day transforms).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "source"
OUT = ROOT / "data" / "v1"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = SRC / "features.parquet"
CROSS = SRC / "cross_features.parquet"
PANEL = SRC / "panel_prices.parquet"
SERIES = SRC / "series_index.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_log(s: pd.Series) -> pd.Series:
    v = s.astype(float)
    return np.log(v.where(v > 0))


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    logp = np.log(close.where(close > 0))
    ret = logp.diff()

    def shifted(s: pd.Series) -> pd.Series:
        return s.shift(1)

    df["p_ret4"] = shifted(ret.shift(3))       # ret[t-4]
    df["p_ret5"] = shifted(ret.shift(4))
    df["p_ret10"] = shifted(ret.shift(9))
    df["p_ret20"] = shifted(ret.shift(19))
    df["p_mom10"] = shifted(close / close.shift(10) - 1.0)
    df["p_vol5"] = shifted(ret.rolling(5).std())
    df["p_vol60"] = shifted(ret.rolling(60).std())
    df["p_vol_ratio"] = df["p_vol10"] / df["p_vol20"].replace(0.0, np.nan)
    df["p_bb_width"] = shifted(
        (close.rolling(20).std() * 2.0) / close.rolling(20).mean().replace(0.0, np.nan)
    )
    df["p_up_frac20"] = shifted((ret > 0).astype(float).rolling(20).mean())
    df["p_skew20"] = shifted(ret.rolling(20).skew())
    df["p_kurt20"] = shifted(ret.rolling(20).kurt())
    df["p_max_ret20"] = shifted(ret.rolling(20).max())
    df["p_min_ret20"] = shifted(ret.rolling(20).min())
    # lag-1 autocorrelation of daily returns over the last 60 days, known at t-1
    df["p_autocorr60"] = shifted(ret.rolling(60).corr(ret.shift(1)))
    # trend strength: R^2 of a linear fit to log close over 20 days
    x = np.arange(20, dtype=float)
    x = x - x.mean()
    denom = float((x ** 2).sum())

    def _r2(y: np.ndarray) -> float:
        if not np.all(np.isfinite(y)):
            return np.nan
        yc = y - y.mean()
        beta = float((x * yc).sum() / denom)
        fitted = beta * x
        ss_res = float(((yc - fitted) ** 2).sum())
        ss_tot = float((yc ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    df["p_trend_r2_20"] = shifted(logp.rolling(20).apply(_r2, raw=True))
    # short RSI(2)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    ag = gain.ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    al = loss.ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    df["p_rsi2"] = shifted(100.0 - 100.0 / (1.0 + ag / al.replace(0.0, np.nan)))
    return df


def add_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    s = df["s_sent"].astype(float)
    df["s_surprise"] = s - df["s_ma5"]
    df["s_z20"] = (s - df["s_ma20"]) / df["s_std20"].replace(0.0, np.nan)
    df["s_ma5_ma20"] = df["s_ma5"] - df["s_ma20"]
    df["s_std20_chg5"] = df["s_std20"] / df["s_std20"].shift(5).replace(0.0, np.nan) - 1.0
    n_art = df["s_n_articles"].astype(float)
    n_par = df["s_n_parsed"].astype(float)
    df["s_articles_log"] = np.log1p(n_art)
    df["s_parsed_log"] = np.log1p(n_par)
    df["s_parsed_ratio"] = n_par / n_art.replace(0.0, np.nan)
    df["s_articles_chg5"] = np.log1p(n_art) - np.log1p(n_art.shift(5))
    return df


def add_fx_features(df: pd.DataFrame) -> pd.DataFrame:
    for name, col in [("usd", "r_usd"), ("sek", "r_sekee"), ("gold", "r_gold18")]:
        lv = safe_log(df[col])
        chg = lv.diff()
        df[f"{name}_chg5"] = lv.diff(5).shift(1)
        df[f"{name}_chg10"] = lv.diff(10).shift(1)
        df[f"{name}_chg60"] = lv.diff(60).shift(1)
        df[f"{name}_vol20"] = chg.rolling(20).std().shift(1)
    df["fx_gold_div20"] = df["usd_chg10"] - df["gold_chg10"]
    prem = df["x_prem"].astype(float)
    df["prem_chg5"] = prem.diff(5)
    df["prem_chg20"] = prem.diff(20)
    return df


def add_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    cf = pd.read_parquet(CROSS, columns=["date", "insCode", "logret", "volume", "tov"])
    cf["date"] = pd.to_datetime(cf["date"])
    cf = cf.sort_values(["date", "insCode"])
    # Robust stock return for aggregation; raw logret has adjustment outliers.
    cf["ret_w"] = cf["logret"].clip(-0.20, 0.20)
    cf["pos"] = (cf["ret_w"] > 0).astype(float)
    cf["lim_up"] = (cf["logret"] > 0.045).astype(float)
    cf["lim_dn"] = (cf["logret"] < -0.045).astype(float)
    cf["amihud"] = cf["ret_w"].abs() / cf["tov"].clip(lower=1.0)
    g = cf.groupby("date", sort=True)
    agg = pd.DataFrame({
        "cs_n": g.size().astype(float),
        "cs_ret_mean": g["ret_w"].mean(),
        "cs_ret_median": g["ret_w"].median(),
        "cs_pos_frac": g["pos"].mean(),
        "cs_disp": g["ret_w"].std(),
        "cs_lim_up": g["lim_up"].mean(),
        "cs_lim_dn": g["lim_dn"].mean(),
        "cs_tov_sum": g["tov"].sum(),
        "cs_vol_sum": g["volume"].sum(),
        "cs_amihud": g["amihud"].mean(),
    })
    q = g["ret_w"].quantile([0.10, 0.90]).unstack()
    agg["cs_q10"] = q[0.10]
    agg["cs_q90"] = q[0.90]
    agg["cs_spread"] = agg["cs_q90"] - agg["cs_q10"]
    agg["cs_ew_minus_med"] = agg["cs_ret_mean"] - agg["cs_ret_median"]
    agg["cs_tov_log"] = np.log1p(agg["cs_tov_sum"])
    agg["cs_vol_log"] = np.log1p(agg["cs_vol_sum"])
    agg["cs_tov_z20"] = (
        (agg["cs_tov_log"] - agg["cs_tov_log"].rolling(20).mean())
        / agg["cs_tov_log"].rolling(20).std().replace(0.0, np.nan)
    )
    agg["cs_tov_chg5"] = agg["cs_tov_log"].diff(5)
    agg["cs_amihud_log"] = np.log1p(agg["cs_amihud"] * 1e12)
    agg["cs_pos_ma5"] = agg["cs_pos_frac"].rolling(5).mean()
    agg["cs_pos_ma20"] = agg["cs_pos_frac"].rolling(20).mean()
    agg["cs_disp_ma5"] = agg["cs_disp"].rolling(5).mean()
    agg["cs_tov_z60"] = (
        (agg["cs_tov_log"] - agg["cs_tov_log"].rolling(60).mean())
        / agg["cs_tov_log"].rolling(60).std().replace(0.0, np.nan)
    )
    keep = [c for c in agg.columns if c.startswith("cs_")]
    agg = agg[keep].reindex(df["date"]).ffill(limit=5).shift(1)
    for c in keep:
        df[c] = agg[c].to_numpy()
    return df


def add_index_features(df: pd.DataFrame) -> pd.DataFrame:
    pp = pd.read_parquet(PANEL, columns=["series_id", "date", "target"])
    pp["date"] = pd.to_datetime(pp["date"])
    pp = pp[pp["series_id"] != 0].copy()  # exclude TEDPIX itself
    pp["ret_w"] = pp["target"].clip(-0.20, 0.20)
    pivot = pp.pivot_table(index="date", columns="series_id", values="ret_w", aggfunc="first")
    pivot = pivot.sort_index()
    # 5-day momentum per series; used only for the aggregate dispersion measure.
    mom5 = pivot.rolling(5).sum()
    agg = pd.DataFrame({
        "ix_ret_mean": pivot.mean(axis=1),
        "ix_ret_median": pivot.median(axis=1),
        "ix_disp": pivot.std(axis=1),
        "ix_pos_frac": (pivot > 0).sum(axis=1) / pivot.notna().sum(axis=1).replace(0, np.nan),
        "ix_mom5_mean": mom5.mean(axis=1),
        "ix_mom5_disp": mom5.std(axis=1),
    })
    q = pivot.quantile([0.10, 0.90], axis=1).T
    agg["ix_q10"] = q[0.10]
    agg["ix_q90"] = q[0.90]
    agg["ix_spread"] = agg["ix_q90"] - agg["ix_q10"]
    agg["ix_disp_ma5"] = agg["ix_disp"].rolling(5).mean()
    agg["ix_pos_ma5"] = agg["ix_pos_frac"].rolling(5).mean()
    # Average pairwise correlation over a rolling 60-day window (regime proxy).
    # 52 series x 4272 days is small; compute rolling mean of the correlation matrix.
    corr_series = []
    win = 60
    vals = pivot.to_numpy(dtype=float)
    dates = pivot.index
    for i in range(len(pivot)):
        if i < win:
            corr_series.append(np.nan)
            continue
        block = vals[i - win:i]
        cm = np.corrcoef(block, rowvar=False)
        iu = np.triu_indices_from(cm, k=1)
        corr_series.append(float(np.nanmean(cm[iu])))
    agg["ix_avg_corr60"] = corr_series
    keep = [c for c in agg.columns if c.startswith("ix_")]
    agg = agg.reindex(df["date"]).ffill(limit=5).shift(1)
    for c in keep:
        df[c] = agg[c].to_numpy()
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    import jdatetime

    dates = pd.to_datetime(df["date"])
    days_to, days_from = [], []
    for d in dates:
        jd = jdatetime.date.fromgregorian(date=d.date())
        # next Farvardin 1
        ny = jdatetime.date(jd.year + (1 if (jd.month, jd.day) >= (1, 1) else 0), 1, 1)
        if (jd.month, jd.day) == (1, 1):
            ny = jd
        prev_ny = jdatetime.date(jd.year if (jd.month, jd.day) >= (1, 1) else jd.year - 1, 1, 1)
        days_to.append((ny.togregorian() - d.date()).days)
        days_from.append((d.date() - prev_ny.togregorian()).days)
    df["c_days_to_nowruz"] = days_to
    df["c_days_from_nowruz"] = days_from
    return df


def main() -> None:
    base = pd.read_parquet(FEATURES)
    base["date"] = pd.to_datetime(base["date"])
    base = base.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    df = base.copy()
    df = add_price_features(df)
    df = add_sentiment_features(df)
    df = add_fx_features(df)
    df = add_cross_features(df)
    df = add_index_features(df)
    df = add_calendar_features(df)

    # Preserve the target and identity.
    df["target"] = df["logret"].astype(float)
    df["date"] = pd.to_datetime(df["date"])

    # Replace infinities with NaN; keep NaNs for train-only imputation.
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    df.to_parquet(OUT / "dataset.parquet", index=False)
    print(f"[build] rows={len(df)} cols={len(df.columns)}")
    print(f"[build] dates {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"[build] target finite={int(df['target'].notna().sum())}")

    # ---- timing audit -------------------------------------------------
    audit = {}
    def corr(a: str, b: str) -> float:
        m = df[a].notna() & df[b].notna()
        return float(df.loc[m, a].corr(df.loc[m, b]))

    audit["p_ret1_vs_logret_lag1_maxdiff"] = float(
        (df["p_ret1"] - df["logret"].shift(1)).abs().max()
    )
    audit["p_ret1_corr_logret"] = corr("p_ret1", "logret")
    audit["p_ret1_corr_logret_lag1"] = corr("p_ret1", "logret_shift1") if "logret_shift1" in df else float(
        df["p_ret1"].corr(df["logret"].shift(1))
    )
    audit["s_sent_corr_logret"] = corr("s_sent", "logret")
    audit["s_sent_corr_logret_lag1"] = float(df["s_sent"].corr(df["logret"].shift(1)))
    audit["cs_pos_frac_corr_logret"] = corr("cs_pos_frac", "logret")
    audit["cs_pos_frac_corr_logret_lag1"] = float(df["cs_pos_frac"].corr(df["logret"].shift(1)))
    audit["ix_ret_mean_corr_logret"] = corr("ix_ret_mean", "logret")
    audit["ix_ret_mean_corr_logret_lag1"] = float(df["ix_ret_mean"].corr(df["logret"].shift(1)))
    audit["usd_chg5_corr_logret"] = corr("usd_chg5", "logret")
    audit["usd_chg5_corr_logret_lag1"] = float(df["usd_chg5"].corr(df["logret"].shift(1)))

    manifest = {
        "version": "v1",
        "built": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "target_finite": int(df["target"].notna().sum()),
        "source_sha256": {
            "features.parquet": sha256(FEATURES),
            "cross_features.parquet": sha256(CROSS),
            "panel_prices.parquet": sha256(PANEL),
            "series_index.csv": sha256(SERIES),
        },
        "output_sha256": sha256(OUT / "dataset.parquet"),
        "timing_audit": audit,
    }
    (OUT / "BUILD_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))

    # ---- feature dictionary ------------------------------------------
    groups = {
        "price_base": ["p_mom5","p_mom20","p_mom60","p_rsi14","p_macd_hist","p_vol10","p_vol20",
                       "p_z20","p_dd252","p_ret1","p_ret2","p_ret3"],
        "price_new": ["p_ret4","p_ret5","p_ret10","p_ret20","p_mom10","p_vol5","p_vol60",
                      "p_vol_ratio","p_bb_width","p_up_frac20","p_skew20","p_kurt20",
                      "p_max_ret20","p_min_ret20","p_autocorr60","p_trend_r2_20","p_rsi2"],
        "sent_base": ["s_sent","s_ma5","s_ma20","s_std20"],
        "sent_new": ["s_dsent","s_surprise","s_z20","s_ma5_ma20","s_std20_chg5",
                     "s_articles_log","s_parsed_log","s_parsed_ratio","s_articles_chg5"],
        "fx_base": ["r_usd_chg1","r_usd_chg20","r_usd_z252","r_sekee_chg1","r_sekee_chg20",
                    "r_gold18_chg1","r_gold18_chg20"],
        "fx_new": ["usd_chg5","usd_chg10","usd_chg60","usd_vol20","sek_chg5","sek_chg10",
                   "sek_chg60","sek_vol20","gold_chg5","gold_chg10","gold_chg60","gold_vol20",
                   "fx_gold_div20","prem_chg5","prem_chg20","x_prem_z252"],
        "cross": ["cs_n","cs_ret_mean","cs_ret_median","cs_pos_frac","cs_disp","cs_lim_up",
                  "cs_lim_dn","cs_tov_z20","cs_tov_chg5","cs_amihud_log","cs_spread",
                  "cs_ew_minus_med","cs_pos_ma5","cs_pos_ma20","cs_disp_ma5","cs_tov_z60"],
        "index": ["ix_ret_mean","ix_ret_median","ix_disp","ix_pos_frac","ix_mom5_mean",
                  "ix_mom5_disp","ix_spread","ix_disp_ma5","ix_pos_ma5","ix_avg_corr60"],
        "global": ["x_brent_chg1","x_brent_chg20","x_brent_z252","x_xau_chg1",
                   "x_xau_chg20","x_xau_z252"],
        "calendar": ["c_jmonth","c_wd_sat","c_wd_sun","c_nowruz","c_gap",
                     "c_days_to_nowruz","c_days_from_nowruz"],
        "events": ["e_2011_2015","e_jcpoa","e_maxp","e_post2021","ev_us_withdrawal",
                   "ev_fuel_protests","ev_covid","ev_israel_strike","ev_hormuz","ev_jcpoa_impl"],
    }
    lines = ["# Dataset v1 — feature groups and timing", "",
             f"Rows: {len(df):,}; columns: {len(df.columns)}; dates: {df['date'].min().date()} to {df['date'].max().date()}.",
             "", "All groups below are aligned so row t uses data available before the day-t open, except "
             "`s_sent` and its same-day transforms, which are dated t (pre-open time unverified).", ""]
    for g, cols in groups.items():
        present = [c for c in cols if c in df.columns]
        lines.append(f"## {g} ({len(present)})")
        lines.append("")
        lines.append(", ".join(present))
        lines.append("")
    (OUT / "feature_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[build] wrote {OUT / 'dataset.parquet'}")


if __name__ == "__main__":
    main()
