"""Kasus dihitung manual: harga masuk 100, sigma 0,02, k 2 -> barrier 104 / 96, H = 3."""
import numpy as np
import torch

from preprocess.price_autoencoder import Denoiser, lag_corrected_path
from preprocess.triple_barrier_label import triple_barrier, uniqueness


def run(path, valid=None, H=3):
    p = np.array(path, float)[:, None]
    v = np.ones_like(p, bool) if valid is None else np.array(valid, bool)[:, None]
    y, t1 = triple_barrier(p, np.full_like(p, 0.02), 2, 2, H, v)
    return y[0, 0], t1[0, 0]


def test_upper_first():
    assert run([100, 103, 104, 90]) == (1, 2)


def test_lower_first():
    assert run([100, 95.9, 110, 110]) == (-1, 1)


def test_vertical():
    assert run([100, 103.9, 96.1, 102]) == (0, 3)


def test_touch_after_horizon_is_neutral():
    assert run([100, 101, 101, 101, 120]) == (0, 3)


def test_gap_before_touch_is_missing_but_after_touch_is_fine():
    assert np.isnan(run([100, np.nan, 105, 105], [1, 0, 1, 1])[0])
    assert run([100, 105, np.nan, 105], [1, 1, 0, 1]) == (1, 1)


def test_incomplete_horizon_is_missing():
    assert np.isnan(run([100, 105, 106])[0])


def test_real_labels_match_bruteforce():
    """Bandingkan 300 label acak dari dataset dengan perhitungan ulang naif langsung dari panel."""
    import pandas as pd
    from preprocess.config import ROOT
    lab = pd.read_parquet(ROOT / "data/processed/labels_raw.parquet").sample(300, random_state=1)
    p = pd.read_parquet(ROOT / "data/interim/panel.parquet")
    P = (p.close * p.adj).unstack("ticker")
    for r in lab.itertuples():
        s = P[r.ticker]
        i = s.index.get_loc(r.t0)
        want, end = 0, s.index[i + 10]
        for d, v in s.iloc[i + 1:i + 11].items():
            if v >= s.iloc[i] * (1 + 2 * r.sigma) or v <= s.iloc[i] * (1 - 2 * r.sigma):
                want, end = (1 if v > s.iloc[i] else -1), d
                break
        assert (want, end) == (r.y_raw, r.t1), r
        assert r.barrier_hit == {1: "upper", -1: "lower", 0: "vertical"}[want]


def test_uniqueness_by_hand():
    """Label A aktif hari 1-2, label B hari 2-3: A = (1 + 1/2)/2, B = (1/2 + 1)/2."""
    y = np.array([[1.0], [1.0], [np.nan], [np.nan]])
    u = uniqueness(y, np.array([[2], [3], [-1], [-1]]))
    np.testing.assert_allclose(u[:2, 0], [0.75, 0.75])


def example_prices():
    """30 hari naik-turun, lompatan +10% pada hari 30, lalu harga diam."""
    moves = np.random.default_rng(0).normal(0, 0.02, 30)
    return 100 * np.exp(np.concatenate([moves.cumsum(), np.full(20, moves.sum() + 0.1)]))[:, None]


def test_lag_corrected_path_ignores_moves_before_the_label_day():
    """Harga yang diam setelah lompatan tidak boleh menghasilkan kenaikan susulan, apa pun bobot denoisernya."""
    torch.manual_seed(0)
    net, p = Denoiser(20, 16, 4), example_prices()
    net.scale = 0.05
    path = lag_corrected_path(p, np.ones_like(p, bool), net, 20, len(p))
    for s in (1, 5, 10):
        np.testing.assert_allclose(path(s)[30:50 - s], p[30:50 - s], rtol=1e-6)
        assert np.isnan(path(s)[50 - s:]).all()


def test_lag_corrected_path_without_denoising_is_the_price():
    """Juga untuk window yang lebih pendek dari s, saat hari t sudah keluar dari window."""
    net, p = torch.nn.Identity(), example_prices()
    net.scale = 1.0
    for q in (20, 6):
        path = lag_corrected_path(p, np.ones_like(p, bool), net, q, len(p))
        for s in (1, 5, 10):
            np.testing.assert_allclose(path(s)[19:50 - s], p[19 + s:], rtol=1e-6)
