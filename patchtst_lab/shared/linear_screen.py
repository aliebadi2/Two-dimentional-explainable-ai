"""Linear diagnostics: which feature groups add predictive value?

For each rolling anchor, fit OLS on all windows strictly before the anchor and
evaluate the following year. This is a cheap, transparent screen before any
transformer work. It is not the final model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1" / "dataset.parquet"

PRICE_BASE = ["p_mom5","p_mom20","p_mom60","p_rsi14","p_macd_hist","p_vol10","p_vol20",
              "p_z20","p_dd252","p_ret1","p_ret2","p_ret3"]
PRICE_NEW = ["p_ret4","p_ret5","p_ret10","p_ret20","p_mom10","p_vol5","p_vol60",
             "p_vol_ratio","p_bb_width","p_up_frac20","p_skew20","p_kurt20",
             "p_max_ret20","p_min_ret20","p_autocorr60","p_trend_r2_20","p_rsi2"]
SENT_BASE = ["s_sent","s_ma5","s_ma20","s_std20"]
SENT_NEW = ["s_surprise","s_z20","s_ma5_ma20","s_std20_chg5","s_articles_log",
            "s_parsed_log","s_parsed_ratio","s_articles_chg5"]
FX_BASE = ["r_usd_chg1","r_usd_chg20","r_usd_z252","r_sekee_chg1","r_sekee_chg20",
           "r_gold18_chg1","r_gold18_chg20"]
FX_NEW = ["usd_chg5","usd_chg10","usd_chg60","usd_vol20","sek_chg5","sek_chg10",
          "sek_chg60","sek_vol20","gold_chg5","gold_chg10","gold_chg60","gold_vol20",
          "fx_gold_div20","prem_chg5","prem_chg20"]
CROSS = ["cs_n","cs_ret_mean","cs_ret_median","cs_pos_frac","cs_disp","cs_lim_up",
         "cs_lim_dn","cs_tov_z20","cs_tov_chg5","cs_amihud_log","cs_spread",
         "cs_ew_minus_med","cs_pos_ma5","cs_pos_ma20","cs_disp_ma5","cs_tov_z60"]
INDEX = ["ix_ret_mean","ix_ret_median","ix_disp","ix_pos_frac","ix_mom5_mean",
         "ix_mom5_disp","ix_spread","ix_disp_ma5","ix_pos_ma5","ix_avg_corr60"]
GLOBAL = ["x_brent_chg1","x_brent_chg20","x_brent_z252","x_xau_chg1","x_xau_chg20","x_xau_z252"]
CAL = ["c_jmonth","c_wd_sat","c_wd_sun","c_nowruz","c_gap","c_days_to_nowruz","c_days_from_nowruz"]


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fit_ols(Xtr, ytr, Xte, alpha=1.0):
    mu = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    Ztr = np.where(np.isfinite(Ztr), Ztr, 0.0)
    Zte = np.where(np.isfinite(Zte), Zte, 0.0)
    A = np.column_stack([np.ones(len(Ztr)), Ztr])
    AtA = A.T @ A
    reg = alpha * np.eye(AtA.shape[0]); reg[0, 0] = 0.0
    coef = np.linalg.solve(AtA + reg, A.T @ ytr)
    return np.column_stack([np.ones(len(Zte)), Zte]) @ coef


def main():
    df = pd.read_parquet(DATA)
    df["date"] = pd.to_datetime(df["date"])
    # valid sample identical to the project: 256-day lookback + target + sentiment
    ok = df["target"].notna() & df["s_sent"].notna()
    df = df.loc[ok].reset_index(drop=True)
    # first valid row after 256-day lookback
    df = df.iloc[256:].reset_index(drop=True)
    print("sample", len(df), df["date"].min().date(), df["date"].max().date())

    sets = {
        "sent+ret123": SENT_BASE[:1] + PRICE_BASE[-3:],
        "sent_all+price_base": SENT_BASE + PRICE_BASE,
        "base+price_new": SENT_BASE + PRICE_BASE + PRICE_NEW,
        "base+sent_new": SENT_BASE + SENT_NEW + PRICE_BASE,
        "base+cross": SENT_BASE + PRICE_BASE + CROSS,
        "base+index": SENT_BASE + PRICE_BASE + INDEX,
        "base+cross+index": SENT_BASE + PRICE_BASE + CROSS + INDEX,
        "base+fx": SENT_BASE + PRICE_BASE + FX_BASE + FX_NEW,
        "base+cross+index+fx": SENT_BASE + PRICE_BASE + CROSS + INDEX + FX_BASE + FX_NEW,
        "all": SENT_BASE + PRICE_BASE + PRICE_NEW + SENT_NEW + CROSS + INDEX + FX_BASE + FX_NEW + GLOBAL + CAL,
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
            Xtr = df.loc[tr, cols].to_numpy(float)
            ytr = df.loc[tr, "target"].to_numpy(float)
            Xte = df.loc[te, cols].to_numpy(float)
            yte = df.loc[te, "target"].to_numpy(float)
            pred = fit_ols(Xtr, ytr, Xte, alpha=1.0)
            vals[anchor[:4]] = round(pearson(pred, yte), 4)
        rows.append({"set": name, "n_features": len(cols), **vals})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("\nmeans:")
    year_cols = [c for c in out.columns if c.isdigit()]
    out["mean_dev"] = out[year_cols[:4]].mean(axis=1)
    out["mean_conf"] = out[year_cols[4:]].mean(axis=1)
    print(out[["set","n_features","mean_dev","mean_conf"]].to_string(index=False))
    (ROOT / "shared" / "linear_screen.json").write_text(
        out.to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
