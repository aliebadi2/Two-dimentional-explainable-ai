import requests
import pandas as pd
from pathlib import Path

BASE = "https://api.tgju.org/v1/market/indicator/summary-table-data/{}"
SLUGS = {
    "price_dollar_rl": "usd",
    "sekee": "sekee",
    "geram18": "geram18",
    "mesghal": "mesghal",
}
OUT_DIR = Path("data/raw")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def num(s):
    return float(s.replace(",", ""))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for slug, name in SLUGS.items():
        r = requests.get(BASE.format(slug), headers=HEADERS, timeout=60)
        r.raise_for_status()
        data = r.json()["data"]
        rows = []
        for row in data:
            gdate = row[6]
            close = num(row[0])
            low = num(row[1])
            high = num(row[2])
            open_ = num(row[3])
            rows.append([gdate, open_, high, low, close])
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        out = OUT_DIR / f"tgju_{name}.csv"
        df.to_csv(out, index=False)
        print(f"{slug}: {len(df)} rows, {df['date'].min().date()} -> {df['date'].max().date()} -> {out}")


if __name__ == "__main__":
    main()
