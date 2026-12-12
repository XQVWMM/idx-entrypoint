"""Nilai di hari t tidak boleh berubah bila data sesudah t dibuang atau dirusak."""
import numpy as np
import pandas as pd
import pytest

from preprocess.config import OUT, PANEL, SPEC
from preprocess.price_autoencoder import denoise
from preprocess.run_preprocessing import lag_corrected_label
from preprocess.technical_features import eligible, features
from preprocess.walk_forward_split import folds, scaler

TICKERS = ["BBCA", "TPIA", "GOTO", "WIKA", "ENRG", "SRIL", "BREN", "DSSA"]  # split, right issue, IPO, suspensi
LAM = SPEC["label"]["vol_lambda"]


@pytest.fixture(scope="module")
def panel():
    return pd.read_parquet(PANEL)


@pytest.mark.parametrize("seed", range(20))
def test_features_do_not_see_future(panel, seed):
    sub = panel[panel.index.get_level_values("ticker").isin(TICKERS)]
    dates = sub.index.get_level_values("date").unique()
    t = dates[np.random.default_rng(seed).integers(250, len(dates) - 1)]
    cut = sub[sub.index.get_level_values("date") <= t].copy()
    # panel yang dibangun pada hari t belum tahu split/dividen sesudah t: faktor penyesuaian terakhirnya = 1
    last = cut.groupby("ticker").adj.transform("last")
    cut["vadj"] *= last
    cut["adj"] /= last
    whole = features(sub, LAM)
    scale = whole.std()  # amihud20 berukuran ~1e-12; tanpa skala, atol 1e-8 meloloskan kebocorannya
    full, part = whole.loc[t] / scale, features(cut, LAM).loc[t] / scale
    np.testing.assert_allclose(part.to_numpy(), full.to_numpy(), rtol=0, atol=1e-8, equal_nan=True)
    args = SPEC["data"]["l_min"], SPEC["data"]["min_median_value"]
    assert eligible(sub, *args).loc[t].equals(eligible(cut, *args).loc[t])


def test_test_detects_leakage(panel):
    """Kontrol: fitur yang sengaja bocor (return besok) harus tertangkap oleh cara uji yang sama."""
    s = (panel.close * panel.adj).xs("BBCA", level="ticker")
    leak = lambda x: np.log(x.shift(-1) / x)
    t = s.index[700]
    assert not np.isclose(leak(s)[t], leak(s[:t])[t], equal_nan=True)


def test_denoiser_and_scaler_ignore_data_after_train_span(panel):
    d = np.load(OUT / "features.npz")
    price, valid, use, X = d["price"], d["valid"], d["eligible"], d["X"]
    f = folds(pd.DatetimeIndex(d["dates"]), SPEC["split"], SPEC["label"]["horizon"])[0]
    end = f["train_span"][1]
    cfg = {**SPEC["denoiser"], "epochs": 2}
    a, _ = denoise(price, valid, use, f["train_span"], f["test"][0], cfg)
    broken = price.copy()
    broken[end:] *= np.random.default_rng(0).uniform(0.5, 2, broken[end:].shape)
    b, _ = denoise(broken, valid, use, f["train_span"], f["test"][0], cfg)
    np.testing.assert_array_equal(a[:end], b[:end])
    # di dalam validasi pun: harga terdenoise hari t tidak berubah bila hari > t dirusak
    t = end + 40
    broken = price.copy()
    broken[t + 1:] *= 1.7
    c, _ = denoise(broken, valid, use, f["train_span"], f["test"][0], cfg)
    np.testing.assert_array_equal(a[:t + 1], c[:t + 1])
    # varian delay melihat paling jauh k hari perdagangan saham itu ke depan, dan kosong bila hari itu melewati `upto`
    traded = valid[t - 20:t + 1].all(0)
    delayed = [denoise(x, valid, use, f["train_span"], f["test"][0], {**cfg, "delay": 5})[0] for x in (price, broken)]
    np.testing.assert_array_equal(delayed[0][:t - 4, traded], delayed[1][:t - 4, traded])
    assert (delayed[0][t - 4:t + 1] != delayed[1][t - 4:t + 1])[np.isfinite(delayed[0][t - 4:t + 1])].any()
    assert np.isnan(denoise(price, valid, use, f["train_span"], end, {**cfg, "delay": 5})[0][end - 5:]).all()
    # label terkoreksi tidak melihat harga validasi
    net = denoise(price, valid, use, f["train_span"], end, cfg)[1]
    broken = price.copy()
    broken[end:] *= 1.7
    u, v = (lag_corrected_label(dict(price=x, sigma=d["sigma"], valid=valid, use=use), net, f["train"][1], end) for x in (price, broken))
    np.testing.assert_array_equal(u["y"], v["y"])
    np.testing.assert_array_equal(u["uniqueness"][:f["train"][1]], v["uniqueness"][:f["train"][1]])
    Xb = X.copy()
    Xb[end:] = 1e6
    for u, v in zip(scaler(X, use, f["train_span"], d["features"]), scaler(Xb, use, f["train_span"], d["features"])):
        np.testing.assert_array_equal(u, v)
