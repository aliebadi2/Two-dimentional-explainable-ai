"""Formal leak/timing checks for the PatchTST Lab dataset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1" / "dataset.parquet"
OUT = ROOT / "data" / "v1" / "validation.json"

FEATURES = [
    "p_mom5","p_mom20","p_mom60","p_rsi14","p_macd_hist","p_vol10","p_vol20",
    "p_z20","p_dd252","p_ret1","p_ret2","p_ret3",
    "s_sent","s_ma5","s_ma20","s_std20",
    "cs_n","cs_ret_mean","cs_ret_median","cs_pos_frac","cs_disp","cs_lim_up",
    "cs_lim_dn","cs_tov_z20","cs_tov_chg5","cs_amihud_log","cs_spread",
    "cs_ew_minus_med","cs_pos_ma5","cs_pos_ma20","cs_disp_ma5","cs_tov_z60",
    "ix_ret_mean","ix_ret_median","ix_disp","ix_pos_frac","ix_mom5_mean",
    "ix_mom5_disp","ix_spread","ix_disp_ma5","ix_pos_ma5","ix_avg_corr60",
]


def c(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if m.sum() < 30:
        return float("nan")
    return float(a[m].corr(b[m]))


def main() -> None:
    df = pd.read_parquet(DATA)
    df["date"] = pd.to_datetime(df["date"])
    y = df["logret"]
    prev = y.shift(1)
    nxt = y.shift(-1)
    checks = {
        "rows": int(len(df)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "dates_unique": bool(df["date"].is_unique),
        "dates_increasing": bool(df["date"].is_monotonic_increasing),
        "target_finite": int(y.notna().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "p_ret1_equals_logret_lag1_maxdiff": float((df["p_ret1"] - prev).abs().max()),
        "p_ret2_equals_logret_lag2_maxdiff": float((df["p_ret2"] - y.shift(2)).abs().max()),
        "p_ret3_equals_logret_lag3_maxdiff": float((df["p_ret3"] - y.shift(3)).abs().max()),
    }
    # A causal feature should not be dramatically more correlated with the
    # *next* return than with the current or previous return.
    table = []
    for f in FEATURES:
        if f not in df.columns:
            continue
        table.append({
            "feature": f,
            "corr_t": c(df[f], y),
            "corr_prev": c(df[f], prev),
            "corr_next": c(df[f], nxt),
        })
    checks["feature_correlations"] = table
    suspects = []
    for row in table:
        ct, cp, cn = row["corr_t"], row["corr_prev"], row["corr_next"]
        if np.isfinite(cn) and np.isfinite(ct) and abs(cn) > 2.0 * abs(ct) + 0.05:
            suspects.append(row)
    checks["future_suspects"] = suspects
    checks["verdict"] = "pass" if not suspects and checks["p_ret1_equals_logret_lag1_maxdiff"] == 0 else "review"
    OUT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in checks.items() if k != "feature_correlations"}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
