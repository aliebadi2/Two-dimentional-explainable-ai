import json
import sys
import time
from pathlib import Path

import jdatetime
import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "https://cdn.tsetmc.com"
OUT = Path("data/raw")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

AHROM_INSCODE = "17914401175772326"
EW_INSCODE = "67130298613737946"
PRICE_EW_INSCODE = "8384385859414435"
FREE_FLOAT_INSCODE = "49579049405614711"
INDUSTRY_INSCODE = "43754960038275285"
MKT1_INSCODE = "62752761908615603"
MKT2_INSCODE = "71704845530629737"
TEDPIX_INSCODE = "32097828799138957"


def get(url, retries=4):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json() if "json" in r.headers.get("Content-Type", "") or url.endswith(("/1", "/2")) else r.text
            print(f"  status {r.status_code} for {url}")
        except Exception as e:
            print(f"  retry {i}: {e}")
        time.sleep(2)
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("1. index catalog")
    cat = get(f"{BASE}/api/Index/GetIndexB1LastAll/30/1")
    if cat is None:
        print("catalog failed, aborting")
        return
    with open(OUT / "tsetmc_index_catalog.json", "w", encoding="utf-8") as f:
        json.dump(cat, f, ensure_ascii=False, indent=1)
    entries = cat.get("indexB1", [])
    print(f"   {len(entries)} indices in catalog")

    rows = []
    for e in entries:
        ins = e["insCode"]
        name = e["lVal30"].strip()
        rows.append({"insCode": ins, "name": name, "today_change_pct": e.get("xVarIdxJRfV"), "last": e.get("xDrNivJIdx004")})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUT / "idx_manifest.csv", index=False)

    wanted = [EW_INSCODE, PRICE_EW_INSCODE, FREE_FLOAT_INSCODE, INDUSTRY_INSCODE, MKT1_INSCODE, MKT2_INSCODE, TEDPIX_INSCODE]
    wanted += manifest[manifest["name"].str.match(r"^\d")]["insCode"].tolist()
    wanted = list(dict.fromkeys(wanted))
    print(f"2. fetching B2 history for {len(wanted)} indices")

    stats = []
    for i, ins in enumerate(wanted):
        data = get(f"{BASE}/api/Index/GetIndexB2History/{ins}")
        if data is None or not data.get("indexB2"):
            print(f"   {ins}: empty/failed")
            continue
        recs = data["indexB2"]
        df = pd.DataFrame(recs)
        df["date"] = pd.to_datetime(df["dEven"].astype(str), format="%Y%m%d")
        df["close"] = df["xNivInuClMresIbs"]
        df[["date", "close"]].to_csv(OUT / f"idx_{ins}.csv", index=False)
        stats.append({"insCode": ins, "name": manifest[manifest.insCode == ins]["name"].iloc[0] if len(manifest[manifest.insCode == ins]) else "?",
                      "n": len(df), "first": df["date"].min().date(), "last": df["date"].max().date()})
        if (i + 1) % 10 == 0:
            print(f"   {i + 1}/{len(wanted)} done")
        time.sleep(0.3)

    pd.DataFrame(stats).to_csv(OUT / "idx_fetch_stats.csv", index=False)
    print("3. ahrom OHLCV")
    data = get(f"{BASE}/api/ClosingPrice/GetChartData/{AHROM_INSCODE}/30")
    if data:
        recs = data.get("closingPriceChartData", [])
        df = pd.DataFrame(recs)
        fake = pd.to_datetime(df["dEven"], unit="s")
        df["date"] = [jdatetime.date(f.year, f.month, f.day).togregorian() for f in fake]
        df = df.rename(columns={"priceFirst": "open", "priceMin": "low", "priceMax": "high",
                                "pDrCotVal": "close", "qTotTran5J": "volume"})
        df = df.sort_values("date").drop_duplicates("date")
        df[["date", "open", "high", "low", "close", "volume"]].to_csv(OUT / "tsetmc_ahrom.csv", index=False)
        print(f"   {len(df)} rows {min(df['date'])} -> {max(df['date'])}")

    print("4. IFB index catalog probe (/30/2)")
    cat2 = get(f"{BASE}/api/Index/GetIndexB1LastAll/30/2")
    if cat2 and cat2.get("indexB1"):
        with open(OUT / "tsetmc_ifb_index_catalog.json", "w", encoding="utf-8") as f:
            json.dump(cat2, f, ensure_ascii=False, indent=1)
        print(f"   {len(cat2['indexB1'])} IFB indices")
        for e in cat2["indexB1"]:
            print(f"   {e['insCode']} {e['lVal30']}")
            if "كل" in e["lVal30"] or "IFX" in e["lVal30"].upper():
                data = get(f"{BASE}/api/Index/GetIndexB2History/{e['insCode']}")
                if data and data.get("indexB2"):
                    d = pd.DataFrame(data["indexB2"])
                    d["date"] = pd.to_datetime(d["dEven"].astype(str), format="%Y%m%d")
                    d["close"] = d["xNivInuClMresIbs"]
                    d[["date", "close"]].to_csv(OUT / f"idx_{e['insCode']}.csv", index=False)
                    print(f"   IFB {e['lVal30']}: {len(d)} rows")
    else:
        print("   IFB catalog empty/failed")

    print("5. stooq Brent/XAU attempt")
    for sym, fname in [("xbrent", "stooq_brent.csv"), ("xauusd", "stooq_xau.csv")]:
        try:
            r = requests.get(f"https://stooq.com/q/d/l/?s={sym}&i=d", headers=HEADERS, timeout=60)
            if r.status_code == 200 and len(r.text) > 100 and "Date" in r.text:
                (OUT / fname).write_text(r.text, encoding="utf-8")
                print(f"   {sym} ok ({len(r.text.splitlines())} lines)")
            else:
                print(f"   {sym}: status {r.status_code}, len {len(r.text)}")
        except Exception as e:
            print(f"   {sym} failed: {e}")

    print("done")


if __name__ == "__main__":
    main()
