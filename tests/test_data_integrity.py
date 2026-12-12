import numpy as np
import pandas as pd
import pytest

from preprocess.config import PANEL, ROOT, SPEC
from preprocess.build_price_panel import price_limits
from preprocess.download_raw_data import sha256
from preprocess.convert_raw_to_csv import CSV, yahoo_table


@pytest.fixture(scope="module")
def panel():
    return pd.read_parquet(PANEL)


@pytest.mark.parametrize("day, ref, ara, arb", [
    ("2022-01-03", 5000, 6250, 4650),   # 25% / 7%
    ("2023-06-05", 5000, 6250, 4250),   # ARB 15%
    ("2023-09-04", 5000, 6250, 3750),   # simetris 25%
    ("2025-04-08", 5000, 6250, 4250),   # ARB 15% kembali
    ("2022-01-03", 50, 67, 50),         # lantai Rp50; 67,5 dibulatkan ke bawah
    ("2026-09-28", 45, 60, 39),         # lantai Rp1
    ("2026-09-28", 8, 9, 7),            # Rp1-10: +/- Rp1
])
def test_price_limits(day, ref, ara, arb):
    hi, lo = price_limits([pd.Timestamp(day)], np.array([ref]))
    assert (hi[0], lo[0]) == (ara, arb)


def test_raw_files_match_manifest():
    for r in pd.read_csv(ROOT / "data/DATA_MANIFEST.csv").itertuples():
        assert sha256(ROOT / r.file) == r.sha256, r.file


def test_csv_matches_raw():
    raw = sorted((ROOT / "data/raw/yahoo").glob("*.json"))
    assert len(list((CSV / "yahoo").glob("*.csv"))) == len(raw)
    for path in raw:
        saved = pd.read_csv(CSV / f"yahoo/{path.name.split('.')[0]}.csv", index_col="date")
        want = yahoo_table(path)
        assert list(saved.index) == list(want.index), path.name
        np.testing.assert_allclose(saved.close.to_numpy(float), want.close.to_numpy(float), equal_nan=True)


def test_panel_integrity(panel):
    v = panel[panel.valid]
    assert (panel.index.get_level_values("date").dayofweek < 5).all()
    assert not panel.index.duplicated().any()
    assert (v[["high", "low", "close"]] > 0).all().all() and (v.volume > 0).all()
    assert ((v.low <= v.close) & (v.close <= v.high)).all()
    assert panel.loc[~panel.valid, ["open", "high", "low", "close"]].isna().all().all()  # tidak ada forward-fill
    assert (panel.member.groupby("date").sum() == 80).all()


def test_members_never_trade_outside_auto_rejection(panel):
    d = panel[panel.valid & panel.member & (panel.ref > 0)].reset_index()
    d = d[d.date >= SPEC["data"]["start"]]
    hi, lo = price_limits(d.date, d.ref)
    assert ((d.high <= hi + .5) & (d.low >= lo - .5)).all()


@pytest.mark.parametrize("ticker, ex, amount", [("BBCA", "2020-12-08", 98.0), ("INTP", "2020-12-08", 225.0), ("BBRI", "2025-04-11", 208.4)])
def test_dividend_lowers_earlier_prices(panel, ticker, ex, amount):
    """Harga sebelum ex-date turun sebesar dividen / harga cum."""
    p = panel.xs(ticker, level="ticker").loc[:ex]
    (cum, day) = p.index[-2:]
    assert p.adj[cum] / p.adj[day] == pytest.approx(1 - amount / p.close[cum], abs=1e-9)


def test_every_large_jump_is_explained():
    assert "TIDAK TERJELASKAN" not in (ROOT / "data/QC_REPORT.md").read_text(encoding="utf8")
