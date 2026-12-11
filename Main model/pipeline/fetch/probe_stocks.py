import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "https://cdn.tsetmc.com"
OUT = Path("data/raw")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get(url, retries=3):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r
        except Exception as e:
            print("retry", i, e)
        time.sleep(2)
    return None


r = get(f"https://members.tsetmc.com/tsev2/data/MarketWatchInit.aspx?h=0&r=0")
text = r.text
parts = text.split("@")
inst_seg = parts[2] if len(parts) > 2 else text
rows = []
for rec in inst_seg.split(";"):
    f = rec.split(",")
    if len(f) >= 18:
        rows.append({
            "insCode": f[0],
            "isin": f[1],
            "symbol": f[2],
            "name": f[3],
            "last": f[7],
            "value": f[10],
            "type": f[17],
            "industry": f[18],
        })
df = pd.DataFrame(rows)
df["value"] = pd.to_numeric(df["value"], errors="coerce")
df.to_csv(OUT / "tsetmc_instruments.csv", index=False)
stocks = df[df["type"] == "1"].sort_values("value", ascending=False)
print(f"instruments: {len(df)}, stocks: {len(stocks)}")
print(stocks.head(12)[["insCode", "symbol", "name", "value"]].to_string(index=False))

sample = stocks.head(10)
print("\nfetching GetChartData for top-10 liquid stocks...")
for ins in sample["insCode"]:
    r = get(f"{BASE}/api/ClosingPrice/GetChartData/{ins}/30")
    if r is None:
        print(f"  {ins}: FAILED")
        continue
    recs = r.json().get("closingPriceChartData", [])
    d = pd.DataFrame(recs)
    if not len(d):
        print(f"  {ins}: empty")
        continue
    fake = pd.to_datetime(d["dEven"], unit="s")
    import jdatetime
    d["date"] = [jdatetime.date(f_.year, f_.month, f_.day).togregorian() for f_ in fake]
    d = d.rename(columns={"priceFirst": "open", "priceMin": "low", "priceMax": "high",
                          "pDrCotVal": "close", "qTotTran5J": "volume"})
    d = d.sort_values("date").drop_duplicates("date")
    d[["date", "open", "high", "low", "close", "volume"]].to_csv(OUT / f"stock_{ins}.csv", index=False)
    print(f"  {ins}: {len(d)} rows, {d['date'].min()} -> {d['date'].max()}")

r = get(f"{BASE}/api/ClosingPrice/GetPriceAdjustList/{sample['insCode'].iloc[0]}")
print("\nGetPriceAdjustList probe (first stock):")
print(r.text[:400] if r is not None else "FAILED")
