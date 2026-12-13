import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.stats import spearmanr

from models.attention_layers import GraphAttention
from models.baseline_models import BASELINES
from models.stgat_model import STGAT
from preprocess.config import OUT, ROOT
from training.focal_loss import focal_loss
from training.fold_dataset import FoldDataset
from training.selective_metrics import best_of_day, calibrated, choose_tau, daily_ic, decide, fit_temperature, metrics
from training.train_neural_model import forward

CONFIG = yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf8"))
MODELS = {**BASELINES, **STGAT}
GRAPH_MODELS = {"gat_lstm", "master", *STGAT} - {"stgat_no_graph"}


def example(B=2, L=6, N=7, F=30, k=3):
    g = torch.Generator().manual_seed(0)
    active = torch.ones(B, L, N, dtype=torch.bool)
    active[:, :, -1] = False
    neighbors = torch.stack([torch.randperm(N - 2, generator=g)[:k] for _ in range(B * L * N)]).view(B, L, N, k)
    neighbors = torch.where(neighbors >= torch.arange(N)[None, None, :, None], neighbors + 1, neighbors)
    neighbors[neighbors >= N - 1] = -1
    return torch.randn(B, L, N, F, generator=g), neighbors, active


def build(name, features=30):
    torch.manual_seed(0)
    return MODELS[name](features, CONFIG["model"]).eval()


@pytest.fixture(scope="module")
def data():
    return FoldDataset("fold1", CONFIG["lookback"], CONFIG["model"]["neighbors"], "cpu")


def test_graph_attention_matches_formula():
    """Dibandingkan dengan pers. (6)-(7) yang dihitung per saham dengan loop."""
    torch.manual_seed(0)
    layer = GraphAttention(8, 2, 0.0).eval()
    h, neighbors = torch.randn(1, 1, 5, 8), torch.tensor([[1, 2], [0, -1], [3, 4], [-1, -1], [0, 1]]).view(1, 1, 5, 2)
    got = layer(h, neighbors)[0, 0]
    x = h[0, 0]
    for i in range(5):
        around = [i] + [j for j in neighbors[0, 0, i].tolist() if j >= 0]
        for m in range(2):
            part = slice(4 * m, 4 * m + 4)
            e = torch.stack([layer.score[m] @ torch.nn.functional.leaky_relu(layer.target(x[i])[part] + layer.source(x[j])[part], 0.2) for j in around])
            want = torch.nn.functional.elu(sum(w * layer.value(x[j])[part] for w, j in zip(e.softmax(0), around)))
            assert torch.allclose(got[i, part], want, atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_model_output_and_gradient(name):
    model = build(name)
    out = model(*example())
    assert out.shape == (2, 7, 3) and torch.isfinite(out).all()
    out.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("name", MODELS)
def test_inactive_stock_and_other_days_do_not_leak(name):
    """Saham tidak aktif dan hari lain dalam batch tidak boleh mengubah prediksi; saham lain hanya boleh lewat model graph."""
    model, (x, neighbors, active) = build(name), example()
    base = model(x, neighbors, active)
    z = x.clone()
    z[:, :, -1] += 50
    assert torch.allclose(model(z, neighbors, active)[:, :-1], base[:, :-1], atol=1e-5)
    z = x.clone()
    z[1] += 50
    assert torch.allclose(model(z, neighbors, active)[0], base[0], atol=1e-5)
    z = x.clone()
    z[:, :, 0] += 5
    changed = not torch.allclose(model(z, neighbors, active)[:, 1:-1], base[:, 1:-1], atol=1e-5)
    assert changed == (name in GRAPH_MODELS)


def test_dataset_windows_end_on_the_prediction_day(data):
    t = data.days("train")[[0, 100]]
    x, _, active, stocks = data.inputs(t)
    for b in range(2):
        assert torch.equal(x[b, -1], data.x[t[b], stocks[b]]) and torch.equal(x[b, 0], data.x[t[b] - CONFIG["lookback"] + 1, stocks[b]])
    r, c, _ = data.samples("train")
    assert data.active.numpy()[r, c].all() and torch.isfinite(data.x).all()


@pytest.mark.parametrize("name", MODELS)
def test_dropping_unused_stocks_changes_nothing(name, data, monkeypatch):
    """Prediksi saham yang memenuhi syarat harus sama dengan atau tanpa saham yang tidak pernah aktif di jendela."""
    days, model = data.days("train")[[0, 250, -1]], build(name, data.x.shape[-1])
    with torch.no_grad():
        small = forward(model, data, days)
        assert data.inputs(days)[0].shape[2] < len(data.tickers)
        monkeypatch.setattr(data, "width", len(data.tickers))
        full, use = forward(model, data, days), data.active[days]
    assert torch.allclose(small[use], full[use], atol=1e-5) and use.sum() > 200


def test_dataset_holds_nothing_from_the_test_period(data):
    start = np.load(OUT / "split_fold1.npz")["test"][0]
    assert len(data.dates) == len(data.x) == len(data.y_raw) == start
    assert CONFIG["development_fold"] == 1


def test_validation_is_scored_on_raw_labels(data):
    raw = np.load(OUT / "labels_raw.npz")["y"][:, np.isin(np.load(OUT / "features.npz")["tickers"], data.tickers)]
    r, c, y = data.samples("val")
    assert (raw[r, c] + 1 == y).all()
    r, c, y = data.samples("train")
    ok = np.isfinite(raw[r, c])
    assert (raw[r, c][ok] + 1 != y[ok]).mean() > 0.05


def test_dataset_neighbors_point_to_the_stored_stocks(data):
    g, f = np.load(OUT / "graph.npz"), np.load(OUT / "features.npz")
    t, tickers = data.span["train"][0] + 50, list(data.tickers)
    for i in np.nonzero(data.active[t].numpy())[0]:
        want = [f["tickers"][j] for j in g["neighbors"][t, list(f["tickers"]).index(tickers[i]), :data.neighbors.shape[2]] if j >= 0]
        assert [tickers[j] for j in data.neighbors[t, i].tolist() if j >= 0] == want


def test_static_graph_uses_training_correlation_and_active_stocks():
    d = FoldDataset("fold1", 5, 5, "cpu", static_graph=True)
    f, g = np.load(OUT / "features.npz"), np.load(OUT / "graph.npz")["static_correlation"][0]
    at, t = [list(f["tickers"]).index(k) for k in d.tickers], d.span["val"][0]
    fixed, live = g[np.ix_(at, at)], d.active[t].numpy()
    i = np.nonzero(live)[0][3]
    score = np.where(live, fixed[i], -np.inf)
    score[i] = -np.inf
    assert set(d.neighbors[t, i].tolist()) == set(np.argsort(-np.nan_to_num(score, nan=-np.inf))[:5])


def test_inner_fold_stays_inside_the_first_training_span():
    inner, first = np.load(OUT / "split_inner1.npz"), np.load(OUT / "split_fold1.npz")
    y, t1 = (np.load(OUT / "labels_denoised_inner1.npz")[k] for k in ("y", "t1"))
    (a, b), (c, e) = inner["train"], inner["val"]
    assert a == first["train"][0] and b < c < e < first["val"][0]
    ok = np.isfinite(y)
    assert t1[a:b][ok[a:b]].max() < c and t1[c:e][ok[c:e]].max() < first["val"][0] and not ok[first["val"][0]:].any()
    assert not np.allclose(inner["mu"], first["mu"])


def test_focal_loss():
    z, y, one = torch.tensor([[2.0, 0, 0], [0, 1, 0]]), torch.tensor([0, 2]), torch.ones(3)
    assert torch.allclose(focal_loss(z, y, one, 0.0), torch.nn.functional.cross_entropy(z, y))
    p = z.softmax(-1)[[0, 1], y]
    w, u = torch.tensor([1.0, 1, 3]), torch.tensor([1.0, 0.5])
    want = -(w[y] * u * (1 - p) ** 2 * p.log()).sum() / 1.5
    assert torch.allclose(focal_loss(z, y, w, 2.0, u), want)


def test_metrics_by_hand():
    p = np.array([[.1, .2, .7], [.2, .2, .6], [.8, .1, .1], [.3, .4, .3]])
    y = np.array([2, 0, 0, 2])
    m = metrics(p, y)
    assert m["entry_precision"] == 0.5 and m["false_entry_rate"] == 0.5 and m["entry_recall"] == 0.5 and m["accuracy"] == 0.5
    assert np.isclose(m["mae"], (0.6 + 1.6 + 0.4 + 1.4) / 4)
    s = metrics(p, y, tau=0.65)
    assert s["coverage"] == 0.5 and s["entry_precision"] == 1 and s["entry_recall"] == 0.5
    assert (decide(p, 0.65) == [2, -1, 0, -1]).all()


def test_best_of_day_by_hand():
    """Hari 0: 2 dari 4 saham terbaik menurut p_naik - p_turun. Hari 1: semua sama, jadi tidak ada sinyal. Hari 2: seri, baris pertama didahulukan."""
    p = np.array([[.1, .2, .7], [.2, .2, .6], [.8, .1, .1], [.3, .4, .3]] + [[.2, .3, .5]] * 4 + [[.2, .3, .5]] * 3 + [[.5, .3, .2]])
    assert best_of_day(p, np.repeat([0, 1, 2], 4), 0.5).tolist() == [2, 2, -1, -1] + [-1] * 4 + [2, 2, -1, -1]
    assert (best_of_day(p[:4], np.zeros(4, int), 0.1) == 2).sum() == 1


def test_daily_ic_matches_spearman():
    rng = np.random.default_rng(0)
    p, y, day = rng.dirichlet([1, 1, 1], 90), rng.integers(0, 3, 90), np.repeat([3, 5, 9], 30)
    want = [spearmanr((p[:, 2] - p[:, 0])[day == d], y[day == d]).statistic for d in (3, 5, 9)]
    np.testing.assert_allclose(daily_ic(p, y, day), want)
    assert daily_ic(np.full((30, 3), 1 / 3), y[:30], day[:30]).tolist() == [0]


def test_tau_keeps_target_coverage_and_temperature_is_recovered():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 3))
    p = calibrated(z, 1.0)
    y = (p.cumsum(1) < rng.random((len(p), 1))).sum(1)
    assert abs(fit_temperature(3 * z, y) - 3) < 0.15
    for level in (0.05, 0.2, 1.0):
        assert np.isclose(metrics(p, y, choose_tau(p, level))["coverage"], level)


def test_saved_metrics_match_saved_predictions():
    runs = sorted((ROOT / "results/runs").glob("*/metrics.json"))
    if not runs:
        pytest.skip("belum ada run")
    books = [ROOT / f"results/{name}.csv" for name in ("RESULTS_REGISTRY", "FINAL_RUNS")]  # run validasi dan run final S6
    registry = pd.concat([pd.read_csv(b) for b in books if b.exists()]).set_index("run_id")
    assert registry.index.is_unique and set(registry.index) == {r.parent.name for r in runs}
    for path in runs:
        q, saved = pd.read_parquet(path.parent / "preds_val.parquet"), json.loads(path.read_text())
        p, y = q[["p_lower", "p_vertical", "p_upper"]].to_numpy(), q.y_raw.to_numpy() + 1
        for key, tau in (("no_abstention", 0.0), ("selective", saved["tau"])):
            for k, v in metrics(p, y, tau).items():
                assert np.isclose(v, saved[key][k], atol=1e-9, equal_nan=True), (path, k)
        day, row = pd.factorize(q.date)[0], registry.loc[path.parent.name]
        best = metrics(p, y, pred=best_of_day(p, day, CONFIG["selective"]["daily_share"]))
        assert np.isclose(daily_ic(p, y, day).mean(), row.ic, atol=1e-6) and np.isclose(best["entry_precision"], row.daily_best_entry_precision, atol=1e-6), path
