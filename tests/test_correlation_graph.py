import numpy as np
import pandas as pd
import pytest

from preprocess.config import OUT, SPEC
from preprocess.correlation_graph import dynamic_graph, pairwise_correlation, top_neighbors

G = SPEC["graph"]


@pytest.fixture(scope="module")
def data():
    f = np.load(OUT / "features.npz")
    column = list(f["features"]).index("ret_cc")
    return f["X"][:, :, column].astype(float), f["eligible"], np.load(OUT / "graph.npz")


def test_pairs_need_half_the_window():
    a = np.array([1.0, 2, 3, 5, np.nan, np.nan])
    b = np.array([2.0, 1, 4, 5, 3, 1])
    c = np.array([1.0, 2, np.nan, np.nan, 3, 5])
    rho = pairwise_correlation(np.column_stack([a, b, c]), 3)
    assert rho[0, 1] == pytest.approx(np.corrcoef(a[:4], b[:4])[0, 1])
    assert np.isnan(rho[0, 2])


def test_top_neighbors_by_hand():
    rho = np.array([[1, .9, .2, .8], [.9, 1, .5, .1], [.2, .5, 1, .3], [.8, .1, .3, 1]])
    index, value = top_neighbors(rho, np.array([True, True, True, False]), 3)
    assert index[0].tolist() == [1, 2, -1] and value[0, 0] == pytest.approx(.9)
    assert (index[3] == -1).all() and not (index == 3).any()


@pytest.mark.parametrize("seed", range(10))
def test_saved_graph_matches_pandas(data, seed):
    returns, active, graph = data
    days = np.nonzero(active.any(1))[0]
    t = np.random.default_rng(seed).choice(days)
    rho = pd.DataFrame(returns[t + 1 - G["window"]:t + 1]).corr(min_periods=int(G["min_overlap"] * G["window"])).to_numpy(copy=True)
    np.fill_diagonal(rho, np.nan)
    rho[:, ~active[t]] = np.nan
    for i in np.nonzero(active[t])[0]:
        want = np.sort(rho[i][np.isfinite(rho[i])])[::-1][:G["max_neighbors"]]
        got = graph["correlation"][t, i]
        np.testing.assert_allclose(got[np.isfinite(got)], want, atol=1e-5)


def test_graph_ignores_the_future(data):
    returns, active, _ = data
    t = 700
    broken = returns.copy()
    broken[t + 1:] = np.random.default_rng(0).normal(size=broken[t + 1:].shape)
    only = np.zeros_like(active)
    only[t - 5:t + 1] = active[t - 5:t + 1]
    args = G["window"], G["min_overlap"], G["max_neighbors"]
    for a, b in zip(dynamic_graph(returns, only, *args), dynamic_graph(broken, only, *args)):
        np.testing.assert_array_equal(a, b)


def test_neighbors_are_active_and_never_self(data):
    _, active, graph = data
    t, i, k = np.nonzero(graph["neighbors"] >= 0)
    j = graph["neighbors"][t, i, k]
    assert active[t, i].all() and active[t, j].all() and (i != j).all()
