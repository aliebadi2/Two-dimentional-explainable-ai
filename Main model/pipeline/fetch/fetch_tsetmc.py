import requests
import pandas as pd
import jdatetime
from pathlib import Path

URL = "https://members.tsetmc.com/tsev2/chart/data/Index.aspx?i=32097828799138957&t=value&a=0"
OUT = Path("data/raw/tsetmc_tedpix.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def parse(text):
    rows = []
    for rec in text.split(";"):
        rec = rec.strip()
        if not rec:
            continue
        jdate, value = rec.split(",")
        gdate = jdatetime.datetime.strptime(jdate.strip(), "%Y/%m/%d").togregorian().date()
        rows.append((gdate, float(value)))
    return rows


def main():
    r = requests.get(URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    rows = parse(r.text)
    df = pd.DataFrame(rows, columns=["date", "close"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {len(df)} rows: {df['date'].min()} -> {df['date'].max()} to {OUT}")


if __name__ == "__main__":
    main()
