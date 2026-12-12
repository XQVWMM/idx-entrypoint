"""70 fitur masukan model: peringkat harian dari 60 fitur dan 10 kondisi pasar. Semua nilai di hari t hanya memakai data s.d. penutupan hari t.

- aliran dana dan antrean (19): data BEI, kosong setelah arsip berakhir (2026-05-08)
- relatif (11): gerak saham setelah dikurangi gerak pasar, dan momentum panjang
- pasar (10): rata-rata semua saham yang memenuhi syarat hari itu, nilainya sama untuk semua saham
Semua array berbentuk [hari x saham].
"""
import numpy as np
import pandas as pd

from preprocess.download_raw_data import FLOW_ZIP, idx_prices

FLOW_COLUMNS = ["close", "volume", "value", "frequency", "offer", "offer_volume", "bid", "bid_volume", "foreign_sell", "foreign_buy", "non_regular_value", "listed_shares"]


def roll(a, n, how="mean"):
    return getattr(pd.DataFrame(a).rolling(n, min_periods=(n + 1) // 2), how)().to_numpy()


def lag(a, n):
    return pd.DataFrame(a).shift(n).to_numpy()


def positive(a):
    return np.where(a > 0, a, np.nan)


def load_flow(dates, tickers):
    """Kolom BEI per saham; NaN bila saham atau harinya tidak ada di arsip."""
    out = {c: np.full((len(dates), len(tickers)), np.nan) for c in FLOW_COLUMNS}
    for j, ticker in enumerate(tickers):
        table = idx_prices(ticker, FLOW_ZIP)
        if table is not None:
            table = table[~table.index.duplicated()].reindex(dates)
            for c in FLOW_COLUMNS:
                out[c][:, j] = table[c]
    return out


def flow_features(d):
    """Hanya rasio antarkolom, jadi tidak terpengaruh penyesuaian stock split di arsip.

    shortcut: beberapa hari setelah stock split, jendela mencampur skala lama dan baru; sesuaikan volumenya bila split sering terjadi.
    """
    volume, value, count, close = (positive(d[c]) for c in ("volume", "value", "frequency", "close"))
    net, queue = d["foreign_buy"] - d["foreign_sell"], d["bid_volume"] + d["offer_volume"]
    share, size = (d["foreign_buy"] + d["foreign_sell"]) / (2 * volume), value / count
    imbalance = (d["bid_volume"] - d["offer_volume"]) / positive(queue)
    return dict(
        fnet1=net / volume, **{f"fnet{n}": roll(net, n, "sum") / roll(volume, n, "sum") for n in (5, 20, 60)},
        fshare=share, fshare_rel=share / roll(share, 20), fnet_z=net / volume / positive(roll(net / volume, 20, "std")),
        queue=imbalance, queue5=roll(imbalance, 5), queue_rel=np.log((queue + 1) / volume),
        spread=np.where(d["offer"] > 0, d["offer"] - d["bid"], np.nan) / positive(d["bid"]),
        freq_rel=np.log(count / roll(count, 20, "median")), size_rel=np.log(size / roll(size, 20, "median")),
        size5_rel=np.log(roll(value, 5, "sum") / roll(count, 5, "sum") / (roll(value, 60, "sum") / roll(count, 60, "sum"))),
        nego=np.log1p(d["non_regular_value"] / value), nego5=np.log1p(roll(d["non_regular_value"], 5, "sum") / roll(value, 5, "sum")),
        turnover20=np.log(roll(volume, 20, "sum") / positive(d["listed_shares"])),
        close_vwap=np.log(close * volume / value), close_vwap5=np.log(close * roll(volume, 5, "sum") / roll(value, 5, "sum")))


def relative_features(returns, market, high, low, close):
    """`market`: return rata-rata saham yang memenuhi syarat. Residual = return - beta 60 hari x return pasar."""
    covariance = roll(returns * market, 60) - roll(returns, 60) * roll(market, 60)
    beta = covariance / positive(roll(market ** 2, 60) - roll(market, 60) ** 2)
    residual = returns - beta * market
    return dict(
        beta60=beta, resid1=residual, **{f"resid{n}": roll(residual, n, "sum") for n in (5, 20, 60)}, idio20=roll(residual, 20, "std"),
        max20=roll(returns, 20, "max"), dist_hi120=np.log(close / roll(high, 120, "max")), dist_lo120=np.log(close / roll(low, 120, "min")),
        mom60=np.log(close / lag(close, 60)), mom120=np.log(close / lag(close, 120)))


def market_average(a, eligible):
    """Rata-rata saham yang memenuhi syarat tiap hari, diulang untuk semua saham."""
    return np.broadcast_to(pd.DataFrame(np.where(eligible, a, np.nan)).mean(axis=1).to_numpy()[:, None], a.shape)


def market_features(returns, market, rsi, dist_hi20, fnet5, eligible):
    up = market_average((returns > 0).astype(float), eligible)
    spread = pd.DataFrame(np.where(eligible, returns, np.nan)).std(axis=1, ddof=0).to_numpy()[:, None]
    return dict(
        mkt_ret1=market, mkt_ret5=roll(market, 5, "sum"), mkt_ret20=roll(market, 20, "sum"), mkt_vol20=roll(market, 20, "std"),
        mkt_up=up, mkt_up5=roll(up, 5), mkt_dispersion=np.broadcast_to(spread, returns.shape),
        mkt_fnet5=market_average(fnet5, eligible), mkt_rsi=market_average(rsi, eligible), mkt_hi20=market_average(dist_hi20, eligible))


def daily_rank(a, eligible):
    """Posisi saham di antara saham yang memenuhi syarat hari itu: -0,5 (terendah) sampai 0,5 (tertinggi).

    float32: nilai yang sama tetapi berbeda di pembulatan float64 harus mendapat peringkat yang sama.
    """
    table = pd.DataFrame(np.where(eligible & np.isfinite(a), a, np.nan).astype("float32"))
    count = table.notna().sum(axis=1)
    return table.rank(axis=1).sub(0.5).div(count.where(count > 5), axis=0).sub(0.5).to_numpy()


def extended_features(basic, high, low, close, flow, eligible):
    """`basic`: 30 fitur Tabel 3.1 {nama: array}. Keluaran {nama: array}, urutannya tetap."""
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = basic["ret_cc"]
        market = market_average(returns, eligible)
        money = flow_features(flow)
        ranked = {**basic, **money, **relative_features(returns, market, high, low, close)}
        return {f"rank_{name}": daily_rank(a, eligible) for name, a in ranked.items()} | market_features(returns, market, basic["rsi14"], basic["dist_hi20"], money["fnet5"], eligible)
