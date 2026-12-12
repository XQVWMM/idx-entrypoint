"""30 fitur Tabel 3.1. Semua nilai di hari t hanya memakai data s.d. penutupan hari t (diuji di tests/test_feature_causality.py)."""
import numpy as np
import pandas as pd

from preprocess.build_price_panel import band_widths, price_limits, tick_size

BINARY_OR_BAND = ["ara_lock", "arb_lock", "ara_fail", "lim_up", "lim_dn"]  # tidak distandardisasi (Bab 3.1)


def _ticker(d, lam):
    ok = d.valid
    P = d.adj
    C, O, H, L = d.close * P, d.open * P, d.high * P, d.low * P
    V, val = d.vadj.where(ok), d.value.where(ok)
    roll = lambda s, n, f: getattr(s.rolling(n, min_periods=(n + 1) // 2), f)()
    x = pd.DataFrame(index=d.index)
    r = x["ret_cc"] = np.log(C / C.shift())  # NaN di hari pertama setelah jeda: return tidak diimputasi
    x["ret_oc"] = np.log(C / O)
    x["gap_on"] = np.log(O / C.shift())
    x["rng_hl"] = np.log(H / L)
    rng = (H - L).where(H > L)
    x["clv"] = ((C - L) / rng).where(H > L, 0.5).where(ok)
    x["ush"] = ((H - np.maximum(O, C)) / rng).where(H > L, 0.0).where(ok & O.notna())
    x["dist_hi20"] = np.log(C / roll(H, 20, "max"))
    x["rv5"], x["rv20"] = roll(r, 5, "std"), roll(r, 20, "std")
    x["pk20"] = np.sqrt(roll(np.log(H / L) ** 2, 20, "mean") / (4 * np.log(2)))
    x["vrat"] = x.rv5 / x.rv20.where(x.rv20 > 0)
    x["ewma_vol"] = np.sqrt((r ** 2).ewm(alpha=1 - lam, min_periods=20).mean())
    x["dlv"] = np.log(V / V.shift())
    x["vrel20"] = V / roll(V, 20, "median")
    x["ltv"] = np.log(val)
    x["tvrel60"] = val / roll(val, 60, "median")
    x["amihud20"] = roll(r.abs() / val, 20, "mean")
    x["mom5"], x["mom20"] = np.log(C / C.shift(5)), np.log(C / C.shift(20))
    diff = C.diff()
    up, dn = (diff.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean(), (-diff).clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean())
    x["rsi14"] = (up / (up + dn).where(up + dn > 0)).fillna(0.5).where(up.notna())
    ema = lambda s, n: s.ewm(span=n, min_periods=n).mean()
    macd = ema(C, 12) - ema(C, 26)
    x["macd_h"] = (macd - ema(macd, 9)) / C
    sd = roll(C, 20, "std")
    x["bb_pos"] = (C - roll(C, 20, "mean")) / (2 * sd.where(sd > 0))
    hi, lo = price_limits(d.index, d.ref)
    ara = (d.close >= hi) & (d.close > d.ref)
    arb = (d.close <= lo) & (d.close < d.ref)
    x["ara_lock"], x["arb_lock"] = ara.astype(float), arb.astype(float)
    x["ara_fail"] = ((d.high >= hi) & (d.high > d.ref) & (d.close < hi)).astype(float)
    x["lim_up"], x["lim_dn"] = band_widths(d.index, d.ref)
    side = ara.astype(int) - arb.astype(int)
    x["lock_run"] = side * (side.groupby((side != side.shift()).cumsum()).cumcount() + 1)
    x["tick_frac"] = tick_size(d.close) / d.close
    gap_at = pd.Series(np.where(ok, np.nan, np.arange(len(d))), index=d.index).ffill()
    x["resume_age"] = (np.arange(len(d)) - gap_at).fillna(20).clip(upper=20)
    return x.where(ok).replace([np.inf, -np.inf], np.nan)


def features(panel, lam):
    parts = {t: _ticker(d.droplevel("ticker"), lam) for t, d in panel.groupby("ticker")}
    return pd.concat(parts, names=["ticker", "date"]).swaplevel().sort_index()


def eligible(panel, l_min, min_value):
    """Bab 3.1: anggota IDX80 hari itu, diperdagangkan, sejarah >= l_min hari, median nilai transaksi 60 hari >= min_value."""
    g = panel.groupby("ticker")
    hist = g.valid.cumsum()
    med = panel.value.where(panel.valid).groupby("ticker").transform(lambda s: s.rolling(60, min_periods=30).median())
    return panel.member & panel.valid & (hist >= l_min) & (med >= min_value)
