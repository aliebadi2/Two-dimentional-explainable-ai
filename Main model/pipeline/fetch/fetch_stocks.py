import sys
import time
from pathlib import Path

import jdatetime
import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "https://cdn.tsetmc.com"
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get(url, retries=4):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r
        except Exception:
            pass
        time.sleep(1.5)
    return None


def main():
    inst = pd.read_csv(OUT / "tsetmc_instruments.csv", dtype={"insCode": str})
    stocks = inst[inst["type"].astype(str) == "1"].sort_values("value", ascending=False)
    ins_list = stocks["insCode"].tolist()
    print(f"universe: {len(ins_list)} stocks (liquidity-ordered)")

    done_chart = {p.stem.replace("stock_", "") for p in OUT.glob("stock_*.csv")}
    t0 = time.time()
    n_chart = n_adj = n_fail = 0
    for i, ins in enumerate(ins_list):
        if ins not in done_chart:
            r = get(f"{BASE}/api/ClosingPrice/GetChartData/{ins}/30")
            if r is None:
                n_fail += 1
                continue
            recs = r.json().get("closingPriceChartData", [])
            if recs:
                d = pd.DataFrame(recs)
                fake = pd.to_datetime(d["dEven"], unit="s")
                d["date"] = [jdatetime.date(f.year, f.month, f.day).togregorian() for f in fake]
                d = d.rename(columns={"priceFirst": "open", "priceMin": "low", "priceMax": "high",
                                      "pDrCotVal": "close", "qTotTran5J": "volume"})
                d = d.sort_values("date").drop_duplicates("date")
                d[["date", "open", "high", "low", "close", "volume"]].to_csv(OUT / f"stock_{ins}.csv", index=False)
                n_chart += 1

        adj_path = OUT / f"adj_{ins}.json"
        if not adj_path.exists():
            r = get(f"{BASE}/api/ClosingPrice/GetPriceAdjustList/{ins}")
            if r is not None:
                adj_path.write_text(r.text, encoding="utf-8")
                n_adj += 1

        if (i + 1) % 50 == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (len(ins_list) - i - 1)
            print(f"  {i + 1}/{len(ins_list)} done: {n_chart} charts, {n_adj} adj, {n_fail} fail "
                  f"({el:.0f}s elapsed, eta {eta / 60:.0f}min)")
        time.sleep(0.15)

    print(f"finished: {n_chart} charts, {n_adj} adj lists, {n_fail} failures "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
