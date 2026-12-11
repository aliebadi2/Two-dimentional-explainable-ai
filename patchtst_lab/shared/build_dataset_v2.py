"""Build dataset v2: add breadth/index dynamics and a few economic interactions.

Everything is computed from v1 columns, so the timing contract is inherited.
The new columns are backward-looking transforms of already-lagged features.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "v1" / "dataset.parquet"
OUT = ROOT / "data" / "v2"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(V1)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # breadth dynamics
    df["cs_pos_chg5"] = df["cs_pos_frac"] - df["cs_pos_frac"].shift(5)
    df["cs_pos_chg20"] = df["cs_pos_frac"] - df["cs_pos_frac"].shift(20)
    df["cs_pos_surprise"] = df["cs_pos_frac"] - df["cs_pos_ma5"]
    df["cs_lim_up_chg5"] = df["cs_lim_up"] - df["cs_lim_up"].shift(5)
    df["cs_lim_up_surprise"] = df["cs_lim_up"] - df["cs_lim_up"].rolling(5).mean()
    df["cs_lim_spread"] = df["cs_lim_up"] - df["cs_lim_dn"]
    df["cs_spread_ma5"] = df["cs_spread"].rolling(5).mean()
    df["cs_ret_mean_ma5"] = df["cs_ret_mean"].rolling(5).mean()
    df["cs_amihud_chg5"] = df["cs_amihud_log"] - df["cs_amihud_log"].shift(5)
    df["cs_tov_surprise"] = df["cs_tov_z20"] - df["cs_tov_z20"].rolling(5).mean()
    df["cs_disp_chg5"] = df["cs_disp"] - df["cs_disp"].shift(5)

    # index breadth dynamics
    df["ix_pos_chg5"] = df["ix_pos_frac"] - df["ix_pos_frac"].shift(5)
    df["ix_pos_chg20"] = df["ix_pos_frac"] - df["ix_pos_frac"].shift(20)
    df["ix_pos_surprise"] = df["ix_pos_frac"] - df["ix_pos_ma5"]
    df["ix_spread_ma5"] = df["ix_spread"].rolling(5).mean()
    df["ix_mom5_chg5"] = df["ix_mom5_mean"] - df["ix_mom5_mean"].shift(5)
    df["ix_disp_chg5"] = df["ix_disp"] - df["ix_disp"].shift(5)
    df["ix_corr_chg20"] = df["ix_avg_corr60"] - df["ix_avg_corr60"].shift(20)

    # economic interactions (all inputs already causal)
    df["x_sent_breadth"] = df["s_z20"] * df["cs_pos_frac"]
    df["x_usd_breadth"] = df["usd_chg5"] * df["cs_pos_frac"]
    df["x_tov_breadth"] = df["cs_tov_z20"] * df["cs_pos_frac"]
    df["x_lim_breadth"] = df["cs_lim_up"] * df["cs_pos_frac"]
    df["x_vol_breadth"] = df["p_vol20"] * df["cs_pos_frac"]
    df["x_mom_breadth"] = df["p_mom5"] * df["cs_pos_frac"]

    df.to_parquet(OUT / "dataset.parquet", index=False)
    groups = {
        "cs_new": ["cs_pos_chg5","cs_pos_chg20","cs_pos_surprise","cs_lim_up_chg5",
                   "cs_lim_up_surprise","cs_lim_spread","cs_spread_ma5","cs_ret_mean_ma5",
                   "cs_amihud_chg5","cs_tov_surprise","cs_disp_chg5"],
        "ix_new": ["ix_pos_chg5","ix_pos_chg20","ix_pos_surprise","ix_spread_ma5",
                   "ix_mom5_chg5","ix_disp_chg5","ix_corr_chg20"],
        "interactions": ["x_sent_breadth","x_usd_breadth","x_tov_breadth",
                         "x_lim_breadth","x_vol_breadth","x_mom_breadth"],
    }
    (OUT / "groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    print(f"[v2] rows={len(df)} cols={len(df.columns)}")
    for g, cols in groups.items():
        print(g, len(cols))
    print(f"[v2] wrote {OUT/'dataset.parquet'}")


if __name__ == "__main__":
    main()
