"""Fitur masukan model: peringkat harian, aliran dana, dan kondisi pasar. Nilai di hari t tidak boleh memakai data sesudah t."""
import numpy as np
import pandas as pd
import pytest

from preprocess.config import OUT, PANEL, SPEC
from preprocess.extended_features import FLOW_COLUMNS, daily_rank, extended_features, flow_features, load_flow
from preprocess.run_preprocessing import arrays

BASIC = SPEC["features"]["count"]


@pytest.fixture(scope="module")
def data():
    a = arrays()
    basic = {name: column.to_numpy().reshape(a["use"].shape) for name, column in a["feat"].items()}
    return dict(basic=basic, high=a["high"], low=a["low"], close=a["price"], flow=load_flow(a["dates"], a["tickers"]), eligible=a["use"])


def until(data, t, scale):
    """Data seperti yang terlihat pada hari t: tanpa hari sesudahnya, dan tanpa faktor split atau dividen sesudahnya."""
    cut = lambda a: a[:t + 1]
    return dict(basic={k: cut(v) for k, v in data["basic"].items()}, flow={k: cut(v) for k, v in data["flow"].items()}, eligible=cut(data["eligible"]),
                **{k: cut(data[k]) * scale for k in ("high", "low", "close")})


@pytest.mark.parametrize("seed", range(5))
def test_features_do_not_see_the_future(data, seed):
    rng = np.random.default_rng(seed)
    t = int(rng.integers(300, 1570))
    full, part = extended_features(**data), extended_features(**until(data, t, rng.uniform(0.2, 1, data["close"].shape[1])))
    assert list(full) == list(part) and len(full) == SPEC["features"]["extended_count"]
    for name in full:
        np.testing.assert_allclose(part[name][t], full[name][t], rtol=0, atol=1e-6, equal_nan=True, err_msg=name)


def test_saved_inputs_are_these_features(data):
    f = np.load(OUT / "features.npz")
    built = extended_features(**data)
    assert list(f["features"][BASIC:]) == list(built)
    np.testing.assert_allclose(f["X"][..., BASIC:], np.stack(list(built.values()), -1).astype("float32"), equal_nan=True)


def test_rank_by_hand():
    """Saham ke-7 tidak memenuhi syarat; dua nilai yang sama mendapat peringkat rata-rata; hari dengan <= 5 saham dikosongkan."""
    a, eligible = np.array([[10.0, 20, 20, 40, 50, 60, 99]] * 2), np.array([[True] * 6 + [False], [True] * 5 + [False] * 2])
    got = daily_rank(a, eligible)
    np.testing.assert_allclose(got[0], [0.5 / 6 - 0.5, 2 / 6 - 0.5, 2 / 6 - 0.5, 3.5 / 6 - 0.5, 4.5 / 6 - 0.5, 5.5 / 6 - 0.5, np.nan])
    assert np.isnan(got[1]).all()


def test_flow_by_hand():
    day = dict(close=110, volume=100, value=10500, frequency=10, offer=111, offer_volume=30, bid=110, bid_volume=90, foreign_sell=20, foreign_buy=50, non_regular_value=0, listed_shares=1000)
    with np.errstate(divide="ignore", invalid="ignore"):
        got = flow_features({c: np.full((20, 1), float(day[c])) for c in FLOW_COLUMNS})
    want = dict(fnet1=.3, fnet20=.3, fshare=.35, fshare_rel=1, queue=.5, spread=1 / 110, freq_rel=0, nego=0, turnover20=np.log(2), close_vwap=np.log(110 / 105), close_vwap5=np.log(110 / 105))
    for name, value in want.items():
        assert got[name][-1, 0] == pytest.approx(value), name


def test_flow_is_unchanged_by_a_rescaled_archive():
    """Arsip menyesuaikan harga dan jumlah saham BBCA untuk stock split; rasio yang dipakai tidak boleh berubah."""
    rng = np.random.default_rng(0)
    d = {c: rng.uniform(1e6, 2e6, (80, 2)) for c in FLOW_COLUMNS}
    prices = {"close", "offer", "bid"}
    scaled = {c: v / 5 if c in prices else v if c in ("value", "frequency", "non_regular_value") else v * 5 for c, v in d.items()}
    a, b = flow_features(d), flow_features(scaled)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-5, equal_nan=True, err_msg=name)


def test_flow_matches_the_price_panel(data):
    """Volume arsip sama dengan volume panel sampai skala split, jadi barisnya milik saham dan hari yang benar."""
    panel = pd.read_parquet(PANEL)
    shape = data["eligible"].shape
    ours, archive = panel.volume.to_numpy().reshape(shape), data["flow"]["volume"]
    seen = data["eligible"] & np.isfinite(archive)
    ratio = archive[seen] / ours[seen]
    assert (np.isclose(ratio, 1, atol=0.01) | np.isclose(ratio, 5, atol=0.05)).mean() > 0.985
    last = np.nonzero(np.isfinite(archive).any(1))[0][-1]
    assert str(panel.index.get_level_values("date").unique()[last].date()) == "2026-05-08"
