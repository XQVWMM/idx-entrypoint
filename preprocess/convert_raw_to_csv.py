"""Salin data mentah ke data/csv/ dalam bentuk tabel; nilainya tidak diubah."""
import json
import zipfile

import pandas as pd

from preprocess.config import RAW, ROOT
from preprocess.download_raw_data import FLOW_ZIP, IDX_ZIP, tickers

CSV = ROOT / "data/csv"


def yahoo_table(path):
    result = json.loads(path.read_text())["chart"]["result"][0]
    day = lambda s: (pd.to_datetime(s, unit="s") + pd.Timedelta(hours=7)).strftime("%Y-%m-%d")
    quote, events = result["indicators"]["quote"][0], result.get("events", {})
    table = pd.DataFrame({k: quote[k] for k in ("open", "high", "low", "close", "volume")}, index=day(result["timestamp"]))
    table["adjclose"] = result["indicators"]["adjclose"][0]["adjclose"]
    for column, kind, value in (("dividend", "dividends", lambda e: e["amount"]),
                                ("split", "splits", lambda e: f'{e["numerator"]:g}:{e["denominator"]:g}')):
        found = events.get(kind, {}).values()
        series = pd.Series([value(e) for e in found], index=day([e["date"] for e in found]) if found else [], dtype=object)
        table = table.join(series.rename(column), how="outer")
    return table.rename_axis("date")


def main():
    for folder in ("yahoo", "idx", "idx_2025_2026"):
        (CSV / folder).mkdir(parents=True, exist_ok=True)
    for path in sorted((RAW / "yahoo").glob("*.json")):
        yahoo_table(path).to_csv(CSV / f"yahoo/{path.name.split('.')[0]}.csv", lineterminator="\n")
    with zipfile.ZipFile(IDX_ZIP) as archive:
        members = {n.rsplit("/", 1)[-1]: n for n in archive.namelist() if "/Saham/Semua/" in n and n.endswith(".csv")}
        for ticker in tickers():
            name = f"{ticker}.csv"
            if name in members:
                (CSV / "idx" / name).write_bytes(archive.read(members[name]))
    with zipfile.ZipFile(FLOW_ZIP) as archive:  # baris sampai 2025-02-21 sudah ada di folder idx
        wanted = {f"/Saham/Semua/{ticker}.csv" for ticker in tickers()}
        for member in archive.namelist():
            name = member.rsplit("/", 1)[-1]
            if f"/Saham/Semua/{name}" in wanted and member.endswith(f"/Saham/Semua/{name}"):
                table = pd.read_csv(archive.open(member), dtype=str)
                table[table.date > "2025-02-22"].to_csv(CSV / "idx_2025_2026" / name, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
