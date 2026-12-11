"""Data layer for iter_001_crosshead.

Builds (N, C, L) continuous windows and (N, 3, L) calendar windows from the
lab dataset. All feature blocks are already causally aligned; this module only
adds windowing and train-only normalization.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "v1" / "dataset.parquet"

PRICE_BASE = ["p_mom5", "p_mom20", "p_mom60", "p_rsi14", "p_macd_hist",
              "p_vol10", "p_vol20", "p_z20", "p_dd252", "p_ret1", "p_ret2", "p_ret3"]
PRICE_NEW = ["p_ret4", "p_ret5", "p_ret10", "p_ret20", "p_mom10", "p_vol5", "p_vol60",
             "p_vol_ratio", "p_bb_width", "p_up_frac20", "p_skew20", "p_kurt20",
             "p_max_ret20", "p_min_ret20", "p_autocorr60", "p_trend_r2_20", "p_rsi2"]
SENT_BASE = ["s_sent", "s_ma5", "s_ma20", "s_std20"]
SENT_NEW = ["s_surprise", "s_z20", "s_ma5_ma20", "s_std20_chg5", "s_articles_log",
            "s_parsed_log", "s_parsed_ratio", "s_articles_chg5"]
FX_BASE = ["r_usd_chg1", "r_usd_chg20", "r_usd_z252", "r_sekee_chg1", "r_sekee_chg20",
           "r_gold18_chg1", "r_gold18_chg20"]
FX_NEW = ["usd_chg5", "usd_chg10", "usd_chg60", "usd_vol20", "sek_chg5", "sek_chg10",
          "sek_chg60", "sek_vol20", "gold_chg5", "gold_chg10", "gold_chg60", "gold_vol20",
          "fx_gold_div20", "prem_chg5", "prem_chg20"]
CROSS = ["cs_n", "cs_ret_mean", "cs_ret_median", "cs_pos_frac", "cs_disp", "cs_lim_up",
         "cs_lim_dn", "cs_tov_z20", "cs_tov_chg5", "cs_amihud_log", "cs_spread",
         "cs_ew_minus_med", "cs_pos_ma5", "cs_pos_ma20", "cs_disp_ma5", "cs_tov_z60"]
INDEX = ["ix_ret_mean", "ix_ret_median", "ix_disp", "ix_pos_frac", "ix_mom5_mean",
         "ix_mom5_disp", "ix_spread", "ix_disp_ma5", "ix_pos_ma5", "ix_avg_corr60"]
GLOBAL = ["x_brent_chg1", "x_brent_chg20", "x_brent_z252", "x_xau_chg1",
          "x_xau_chg20", "x_xau_z252"]
CAL = ["c_jmonth", "c_wd_sat", "c_wd_sun"]
CAL_CONT = ["c_nowruz", "c_gap", "c_days_to_nowruz", "c_days_from_nowruz"]

FEATURE_SETS = {
    "old23": SENT_BASE + PRICE_BASE + FX_BASE,
    "core23": SENT_BASE + PRICE_BASE + FX_BASE + CAL_CONT,
    "x42": SENT_BASE + PRICE_BASE + CROSS + INDEX,
    "x42_price": SENT_BASE + PRICE_BASE + CROSS + INDEX + PRICE_NEW,
    "x42_cross": SENT_BASE + PRICE_BASE + CROSS,
    "x42_index": SENT_BASE + PRICE_BASE + INDEX,
    "x42_fx": SENT_BASE + PRICE_BASE + CROSS + INDEX + FX_BASE + FX_NEW,
    "x42_all": SENT_BASE + PRICE_BASE + CROSS + INDEX + PRICE_NEW + SENT_NEW + FX_BASE + FX_NEW + GLOBAL + CAL_CONT,
}


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    p = Path(path) if path is not None else DATA
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def build_windows(df: pd.DataFrame, lookback: int, cont_cols: list[str],
                  cal_cols: list[str] = CAL, start: int = 256) -> dict:
    """Return windows for every valid target day at or after `start`.

    The window for target day vi ends at row vi. Row vi features are known
    before the day-vi open (except morning sentiment, dated vi).
    """
    n = len(df)
    idx = np.arange(n)
    target = df["target"].to_numpy(np.float32)
    sent = df["s_sent"].to_numpy(np.float32)
    valid = (idx >= start) & np.isfinite(target) & np.isfinite(sent)
    vi = idx[valid]

    cont_raw = df[cont_cols].to_numpy(np.float32)
    disc_raw = df[cal_cols].fillna(0).to_numpy(np.int64)

    off = vi - lookback + 1
    cw = np.lib.stride_tricks.sliding_window_view(cont_raw, lookback, axis=0)[off]
    dw = np.lib.stride_tricks.sliding_window_view(disc_raw, lookback, axis=0)[off]
    return {
        "dates": df["date"].to_numpy()[vi],
        "cont": np.ascontiguousarray(cw).astype(np.float32),
        "disc": np.ascontiguousarray(dw).astype(np.int64),
        "target": target[vi],
        "sent": sent[vi],
        "ret123": df[["p_ret1", "p_ret2", "p_ret3"]].to_numpy(np.float32)[vi],
        "prev": np.r_[np.nan, target[vi[:-1]]] if len(vi) else np.array([]),
        "vi": vi,
    }


def normalize_cont(cont: np.ndarray, train_mask: np.ndarray,
                   mode: str = "fixed") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel train mean/std, applied over (window, time).

    `mode="legacy"` reproduces the old project bug:
    `c[train_mask].reshape(-1, C)` mixes the time and channel axes.
    `mode="fixed"` averages over axes (0, 2).
    """
    c = cont.copy()
    train = c[train_mask]
    if mode == "legacy":
        flat = train.reshape(-1, c.shape[1])
        m = np.nanmean(flat, axis=0)
        s = np.nanstd(flat, axis=0)
    else:
        m = np.nanmean(train, axis=(0, 2))
        s = np.nanstd(train, axis=(0, 2))
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    c = (np.where(np.isfinite(c), c, m[None, :, None]) - m[None, :, None]) / s[None, :, None]
    return c.astype(np.float32), m.astype(np.float32), s.astype(np.float32)


def split_indices(dates: np.ndarray, anchor: str, end: str | None = None,
                  inner_val: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = pd.to_datetime(dates)
    anchor = pd.Timestamp(anchor)
    if end is None:
        end = anchor + pd.DateOffset(years=1)
    else:
        end = pd.Timestamp(end)
    tr = np.where(dates < anchor)[0]
    te = np.where((dates >= anchor) & (dates < end))[0]
    if len(tr) <= inner_val:
        raise ValueError(f"not enough training rows: {len(tr)}")
    ival = tr[-inner_val:]
    fit = tr[:-inner_val]
    return fit, ival, te


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def direction(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.sign(a[m]) == np.sign(b[m])))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))
