"""Adu harga Yahoo dengan data resmi BEI pada periode tumpang tindih; hasil di data/source_check.csv."""
import numpy as np
import pandas as pd

from preprocess.config import RAW, ROOT
from preprocess.download_raw_data import idx_prices
from preprocess.build_price_panel import IDX_END, _later, _yahoo, calendar, membership


def main():
    rows, cal = [], calendar()
    for t in membership(cal).columns:
        if not (RAW / f"yahoo/{t}.JK.json").exists():
            continue
        y, split, _ = _yahoo(RAW / f"yahoo/{t}.JK.json")
        s = _later(split, y.index)
        b = idx_prices(t)
        b = b[(b.volume > 0) & (b.index >= "2021-01-04") & (b.index <= IDX_END)]
        m = b.join(y.div(s, axis=0)[["open", "close"]], rsuffix="_y", how="inner")
        scaled_open = m.open * m.close / m.close_y
        o = m.open_price > 0
        rows.append(dict(ticker=t, hari=len(m), close_sama=((m.close_y / m.close - 1).abs() < .005).mean(),
                         hari_open_bei=int(o.sum()), open_sama=((scaled_open / m.open_price - 1).abs() < .005)[o].mean() if o.any() else np.nan))
    r = pd.DataFrame(rows)
    r.round(4).to_csv(ROOT / "data/source_check.csv", index=False)
    print(f"{len(r)} saham; close identik penuh: {(r.close_sama > .99).sum()}; open sama (rata-rata tertimbang): {np.average(r.open_sama.fillna(0), weights=r.hari_open_bei):.4f} dari {r.hari_open_bei.sum()} hari")
    print("close berbeda (right issue / Yahoo rusak):", r[r.close_sama <= .99].set_index("ticker").close_sama.round(3).to_dict())
