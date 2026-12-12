import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation import train_final_models as final
from evaluation.backtest import buy_and_hold, market, performance, random_signals, rotate, signal_average, trades
from evaluation.significance_tests import diebold_mariano, holm
from preprocess.config import OUT, SPEC
from training.fold_dataset import FoldDataset


def test_holm_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and np.allclose(holm([0.6, 0.5]), [1, 1])


def test_diebold_mariano_by_hand():
    """Horizon 2: varians = g0 + 2 g1, lalu dikali akar (T + 1 - 2h + h(h-1)/T) / T."""
    d = np.array([1.0, 2.0, 0.0, 3.0, -1.0, 2.0, 2.0, 2.0])
    x = d - d.mean()
    g0, g1 = (x * x).sum() / 8, (x[1:] * x[:-1]).sum() / 8
    long_run = g0 + 2 * g1 if g0 + 2 * g1 > 0 else g0 + g1
    want = d.mean() / np.sqrt(long_run / 8) * np.sqrt((8 + 1 - 4 + 2 / 8) / 8)
    assert np.isclose(diebold_mariano(d, 2)[0], want)


def test_diebold_mariano_rejects_about_five_percent_when_models_are_equal():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(2000, 755))
    overlapping = np.apply_along_axis(np.convolve, 1, noise, np.ones(10), "valid")
    assert 0.03 < np.mean([diebold_mariano(d, 10)[1] < 0.05 for d in overlapping]) < 0.09


def toy(close, opening, sigma=0.05):
    close, opening = np.array(close, float), np.array(opening, float)
    return dict(dates=pd.date_range("2023-01-02", periods=len(close)), tickers=np.array(["A", "B"]), eligible=np.isfinite(close), sigma=np.full(close.shape, sigma), open=opening, close=close)


def test_trade_by_hand():
    """Barrier 110/90. A menyentuh 112 di t+2 -> dijual di pembukaan t+3 = 111. B tidak menyentuh -> dijual setelah t+3 di pembukaan t+4 = 97."""
    m = toy([[100, 100], [105, 99], [112, 98], [113, 96], [50, 95]], [[100, 100], [101, 100], [106, 99], [111, 98], [40, 97]])
    out = trades(m, 0.01, 0.02, horizon=3, k_up=2, k_dn=2)
    assert out["held"][0].tolist() == [2, 3]
    assert np.allclose(out["final"][0], [111 * 0.98 / (101 * 1.01), 97 * 0.98 / (100 * 1.01)])
    assert np.allclose(out["value"][:, 0, 0], [105 / 102.01, 112 / 102.01, 111 * 0.98 / 102.01])
    assert np.allclose(out["barrier_return"][0], [0.12, -0.04])


def test_stock_that_cannot_be_bought_stays_cash_and_sale_waits_for_trading():
    nan = np.nan
    m = toy([[100, 100], [nan, 100], [100, 111], [100, nan], [100, 120]], [[100, 100], [nan, 100], [100, 105], [100, nan], [100, 118]])
    out = trades(m, horizon=3, k_up=2, k_dn=2)
    assert np.isnan(out["final"][0, 0]) and np.isclose(out["final"][0, 1], 1.18)
    assert np.allclose(signal_average(np.ones((5, 2), bool), out["final"])[0], (1 + 1.18) / 2)


def test_rotating_accounts_by_hand():
    """H = 2: rekening 1 memakai sinyal hari 0, 2, ...; rekening 2 memakai hari 1, 3, ..."""
    value, final = np.array([[1.1, 1.2], [1.0, 1.0], [0.9, 0.5], [2.0, 2.0], [9.0, 9.0]]), np.array([1.2, 1.0, 0.5, 2.0, 9.0])
    assert np.allclose(rotate(value, final), [1, (1.1 + 1) / 2, (1.2 + 1) / 2, (1.2 * 0.9 + 1) / 2, (1.2 * 0.5 + 2) / 2])


def test_performance_by_hand():
    got = performance(np.array([1.0, 1.2, 0.9, 1.1]), 1.0)
    r = np.array([0.2, -0.25, 1.1 / 0.9 - 1])
    assert np.isclose(got["max_drawdown"], -0.25) and np.isclose(got["total_return"], 0.1) and np.isclose(got["sharpe"], r.mean() / r.std(ddof=1) * np.sqrt(3))


def test_buying_everything_at_random_equals_buying_everything():
    """Sinyal acak sebanyak semua saham yang memenuhi syarat harus memberi hasil yang sama persis."""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(rng.normal(0, 0.02, (40, 2)).cumsum(0))
    m = toy(close, close * np.exp(rng.normal(0, 0.005, (40, 2))))
    trade, everything = trades(m, 0.001, 0.002), np.ones((40, 2), bool)
    result, sharpe = random_signals(everything.sum(1)[None], m["eligible"], trade, 1.0, 2, rng)
    curve = rotate(np.stack([signal_average(everything, v) for v in trade["value"]], -1), signal_average(everything, trade["final"]))
    assert np.allclose(sharpe, performance(curve, 1.0)["sharpe"]) and np.allclose(result, np.nan_to_num(trade["final"], nan=1.0).mean() - 1)


def test_buy_and_hold_by_hand():
    """Fold 2 hanya berisi B: A dijual, B ditambah; biaya hanya atas bagian yang berpindah."""
    m = toy([[10, 10], [11, 10], [12, 10], [12, 20], [12, 30]], [[10, 10], [10, 10], [12, 10], [12, 10], [12, 20]])
    m["eligible"] = np.array([[True, True], [True, True], [False, True], [False, True], [False, True]])
    got = buy_and_hold(m, [0, 2], 0.01, 0.02)
    first = 0.5 * (1 - 0.01)
    total, moved = first * 1.2 + first, first * 1.2
    want = total * (1 - moved * 0.03 / total) / 10
    assert np.allclose(got, [1, first * 1.1 + first, total, want * 20, want * 30])


def test_exit_day_and_return_match_the_training_labels():
    """Periode train fold 1 saja: hari jual dan hasil barrier harus sama dengan label triple-barrier."""
    lo, hi = np.load(OUT / "split_fold1.npz")["train"]
    m, raw = market(), np.load(OUT / "labels_raw.npz")
    out, seen = trades(m), np.isfinite(raw["y"][lo:hi])
    day = np.arange(lo, hi)[:, None] + out["held"][lo:hi]
    assert (day == raw["t1"][lo:hi])[seen].all()
    labels = pd.read_parquet(OUT / "labels_raw.parquet")
    labels = labels[(labels.t0 >= m["dates"][lo]) & (labels.t0 < m["dates"][hi])]
    place = m["dates"].get_indexer(labels.t0), pd.Index(m["tickers"]).get_indexer(labels.ticker)
    assert np.allclose(out["barrier_return"][place], labels.ret) and len(labels) == seen.sum()


def test_test_dataset_is_separate_and_marks_unseen_labels():
    """Hanya bentuk datanya yang diperiksa, bukan kinerja."""
    s, test = np.load(OUT / "split_fold6.npz"), FoldDataset("fold6", 10, 3, "cpu", "raw", splits=("test",))
    r, c, y = test.samples("test")
    assert len(test.dates) == s["test"][1] and r.min() == s["test"][0] and r.max() == s["test"][1] - 1 and set(test.span) == {"test"}
    assert (y[r >= s["test"][1] - SPEC["label"]["horizon"]] == -1).all() and (y == -1).mean() < 0.12 and test.eligible[r, c].all()
    assert len(FoldDataset("fold6", 10, 3, "cpu", "raw").dates) == s["test"][0]


def test_changed_config_is_refused(tmp_path, monkeypatch):
    (tmp_path / "a.yaml").write_text("x: 1")
    digest = hashlib.sha256(b"x: 1").hexdigest()
    (tmp_path / "FINAL.yaml").write_text(yaml.safe_dump({"sha256": {"a.yaml": digest}}))
    monkeypatch.setattr(final, "ROOT", tmp_path)
    monkeypatch.setattr(final, "FINAL", tmp_path / "FINAL.yaml")
    monkeypatch.setattr(final, "git_state", lambda: "abc")
    assert final.frozen_plan()["sha256"]
    (tmp_path / "a.yaml").write_text("x: 2")
    with pytest.raises(AssertionError):
        final.frozen_plan()
    monkeypatch.setattr(final, "git_state", lambda: "abc (ada perubahan yang belum di-commit)")
    (tmp_path / "a.yaml").write_text("x: 1")
    with pytest.raises(AssertionError):
        final.frozen_plan()
