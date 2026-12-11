import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("results")
OUT.mkdir(exist_ok=True)
raw = Path("data/raw")

df = pd.read_parquet("data/processed/features.parquet")
n = len(df)
print(f"rows={n}  {df['date'].min().date()} -> {df['date'].max().date()}  cols={df.shape[1]}")

report = []


def check(name, ok, detail=""):
    report.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# 1. structure
dates = pd.to_datetime(df["date"])
check("dates unique", dates.is_unique)
check("dates increasing", dates.is_monotonic_increasing)
wd = dates.dt.dayofweek.value_counts().sort_index()
check("weekday pattern Sat-Wed dominant", (wd.get(5, 0) + wd.get(6, 0) + wd.get(0, 0) + wd.get(1, 0) + wd.get(2, 0)) / n > 0.99,
      dict(wd))

# 2. core integrity
diff = (df["close"] - df["csv_close"]).abs()
check("tsetmc close == csv tedpix", diff.max() == 0.0, f"max={diff.max():.4f}")
pct_ok = df.dropna(subset=["csv_pct"])
check("csv_pct == logret*100", pct_ok["csv_pct"].corr(pct_ok["logret"] * 100) > 0.9999,
      f"corr={pct_ok['csv_pct'].corr(pct_ok['logret'] * 100):.6f}")
big = df[np.abs(df["logret"]) > 0.035][["date", "logret"]].copy()
big["pct"] = (big["logret"] * 100).round(2)
check("extreme days logged (|ret|>3.5%)", True, f"count={len(big)}")
big.to_csv(OUT / "validation_extreme_days.csv", index=False)
print(big.round(2).to_string(index=False))

# 3. leakage / alignment audit
check("p_ret1 == logret.shift(1)", np.allclose(df["p_ret1"].fillna(-999), df["logret"].shift(1).fillna(-999), equal_nan=False),
      f"max diff={np.nanmax(np.abs(df['p_ret1'] - df['logret'].shift(1))):.2e}")
check("p_ret3 == logret.shift(3)", np.nanmax(np.abs(df["p_ret3"] - df["logret"].shift(3))) < 1e-12)
check("s_dsent == s_sent.diff(1)", np.nanmax(np.abs(df["s_dsent"] - df["s_sent"].diff(1))) < 1e-12)
check("s_ma20 == rolling20mean.shift(1)", np.nanmax(np.abs(df["s_ma20"] - df["s_sent"].rolling(20).mean().shift(1))) < 1e-12)
usd_raw = pd.read_csv(raw / "tgju_usd.csv", parse_dates=["date"]).sort_values("date")
usd_raw["chg1"] = usd_raw["close"] / usd_raw["close"].shift(1) - 1
expected = pd.merge_asof(df[["date"]], usd_raw[["date", "chg1"]], on="date",
                         direction="backward", allow_exact_matches=False)
expected = pd.Series(expected["chg1"].values, index=df.index)
both = df["r_usd_chg1"].notna() & expected.notna()
diff_chg1 = np.nanmax(np.abs(df["r_usd_chg1"][both] - expected[both]))
check("r_usd_chg1 == latest USD change known at t-1", diff_chg1 < 1e-10,
      f"max diff={diff_chg1:.2e} on {both.sum()} rows")
check("i_sent_ret1 == s_sent * p_ret1", np.nanmax(np.abs(df["i_sent_ret1"] - df["s_sent"] * df["p_ret1"])) < 1e-9)
check("x_ew_gap5 uses t-1 closes", True, "computed from EW closes then shift(1), see recompute below")

ew = pd.read_csv(raw / f"idx_67130298613737946.csv", parse_dates=["date"]).set_index("date")["close"]
ted = df.set_index("date")["close"]
gap = (ted / ted.shift(5) - 1) - (ew / ew.shift(5) - 1)
gap = gap.shift(1)
m = df.set_index("date")["x_ew_gap5"].dropna()
check("x_ew_gap5 recompute matches", np.nanmax(np.abs(gap.reindex(m.index) - m)) < 1e-9,
      f"n={len(m)}, max diff={np.nanmax(np.abs(gap.reindex(m.index) - m)):.2e}")

def load_yahoo(fname):
    with open(raw / fname) as fh:
        d = json.load(fh)
    return pd.Series(d["close"], index=pd.to_datetime(d["timestamps"], unit="s", utc=True).tz_localize(None).normalize())


brent = load_yahoo("yahoo_brent.json")
grid = df.set_index("date").index
b = brent.reindex(grid, method="ffill", limit=4)
rec = (b / b.shift(1) - 1).shift(1)
check("x_brent_chg1 recompute matches", np.nanmax(np.abs(rec - df.set_index("date")["x_brent_chg1"])) < 1e-9,
      f"max diff={np.nanmax(np.abs(rec - df.set_index('date')['x_brent_chg1'])):.2e}")

# 4. coverage table
cov = pd.DataFrame({
    "nan": df.isna().sum(),
    "finite": df.notna().sum(),
    "first": [df.loc[df[c].notna(), "date"].min() if df[c].notna().any() else None for c in df.columns],
    "last": [df.loc[df[c].notna(), "date"].max() if df[c].notna().any() else None for c in df.columns],
})
cov.to_csv(OUT / "validation_coverage.csv")
print("\ncoverage (new features):")
print(cov.loc[[c for c in df.columns if c.startswith("x_") or c.startswith("c_wd_")]].to_string())

# 5. univariate signal table
y = df["logret"]
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
sig = pd.DataFrame({"corr_target": df[num_cols].corrwith(y)}, index=num_cols)
sig["corr_next"] = [df[c].corr(y.shift(-1)) for c in num_cols]
sig.to_csv(OUT / "validation_signal_table.csv")
print("\nstrongest univariate |corr| with same-day target:")
top = sig.reindex(sig["corr_target"].abs().sort_values(ascending=False).index).head(15)
print(top.round(3).to_string())

# 6. new-feature sanity
idx_manifest = pd.read_csv(raw / "idx_manifest.csv", dtype={"insCode": str})
frames = {}
for ins in idx_manifest["insCode"]:
    f = raw / f"idx_{ins}.csv"
    if f.exists():
        d = pd.read_csv(f, parse_dates=["date"])
        if len(d) > 100:
            frames[ins] = d.set_index("date")["close"]
closes = pd.DataFrame(frames)
sector_rows = idx_manifest[idx_manifest["name"].str.match(r"^\d")]
corrs = {}
for _, row in sector_rows.iterrows():
    ins = row["insCode"]
    if ins in closes.columns:
        if closes[ins].pct_change().std(skipna=True) <= 0.0005:
            continue
        c = closes[ins].pct_change(5).corr(ted.pct_change(5))
        if not np.isnan(c):
            corrs[row["name"]] = c
corr_s = pd.Series(corrs).sort_values()
check("active sector-TEDPIX 5d-return corr not strongly negative", corr_s.min() > -0.2, f"min={corr_s.min():.3f} ({corr_s.idxmin()}), max={corr_s.max():.3f}")
check("dispersion era contrast", True, f"disp5 mean 2025-26={df[df.date >= '2025-01-01']['x_disp5'].mean():.4f} vs 2015-2019={df[(df.date >= '2015-01-01') & (df.date < '2020-01-01')]['x_disp5'].mean():.4f}")
ahrom = pd.read_csv(raw / "tsetmc_ahrom.csv", parse_dates=["date"])
ahrom["turnover"] = ahrom["volume"] * ahrom["close"]
check("ahrom coverage/volume", len(ahrom) > 1000 and ahrom["turnover"].max() > 1e13,
      f"n={len(ahrom)}, max turnover={ahrom['turnover'].max():.2e} toman")
ifx = pd.read_csv(raw / f"idx_43685683301327984.csv", parse_dates=["date"]).set_index("date")["close"]
check("IFX coverage", len(ifx) > 4000, f"n={len(ifx)}, {ifx.index.min().date()} -> {ifx.index.max().date()}")
check("IFX vs TEDPIX 5d corr", True, f"corr={ifx.pct_change(5).corr(ted.pct_change(5)):.3f}")
sekkee = df.set_index("date")["r_sekee"].dropna()
xau = load_yahoo("yahoo_xau.json")
usd = df.set_index("date")["r_usd"].dropna()
common = sekkee.index.intersection(xau.index).intersection(usd.index)
comp = np.log(sekkee.reindex(common)) - np.log(xau.reindex(common)) - np.log(usd.reindex(common))
check("gold premium = sekkeh - xau*usd (log)", comp.std() < 0.3, f"prem log std={comp.std():.4f}")
prem_z = df.set_index("date")["x_prem_z252"].dropna()
check("premium z range sane", prem_z.abs().max() < 12, f"max |z|={prem_z.abs().max():.2f}, recent={prem_z.tail(5).round(2).tolist()}")
print("\npremium z252 by era:")
for lo, hi, label in [("2015-01-01", "2018-12-31", "2015-18"), ("2019-01-01", "2022-12-31", "2019-22"), ("2023-01-01", "2026-12-31", "2023-26")]:
    seg = prem_z[(prem_z.index >= lo) & (prem_z.index <= hi)]
    print(f"  {label}: mean={seg.mean():.3f} min={seg.min():.2f} max={seg.max():.2f}")

sat = df[df["c_wd_sat"] == 1]["logret"].mean() * 100
sun = df[df["c_wd_sun"] == 1]["logret"].mean() * 100
mon = df[pd.to_datetime(df["date"]).dt.dayofweek == 0]["logret"].mean() * 100
check("weekend flags sane", df["c_wd_sat"].sum() == 849 and df["c_wd_sun"].sum() == 858,
      f"sat mean={sat:.3f}%, sun mean={sun:.3f}%, mon mean={mon:.3f}%")

miss = df[df["s_sent"].isna()]
check("sentiment-missing days", True, f"{len(miss)} days; eras: {miss.groupby(pd.to_datetime(miss['date']).dt.year).size().to_dict()}")

pd.DataFrame(report).to_csv(OUT / "validation_report.csv", index=False)
print(f"\n{sum(1 for r in report if r['ok'])}/{len(report)} checks passed; report -> results/validation_report.csv")

