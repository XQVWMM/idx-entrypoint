import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation import backtest, draw_figures, evaluate_test, signal_success
from evaluation import train_final_models as final
from evaluation.backtest import buy_and_hold, market, performance, random_signals, rotate, signal_average, trades
from evaluation.signal_success import outcomes, period_wins, success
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


def test_success_by_hand():
    """Transaksi yang sama: A mencapai target, B tidak; keduanya rugi/untung setelah biaya. Hari 1 dan seterusnya belum selesai, jadi tidak dihitung."""
    m = toy([[100, 100], [105, 99], [112, 98], [113, 96], [50, 95]], [[100, 100], [101, 100], [106, 99], [111, 98], [40, 97]])
    found = outcomes(m, dict(k_up=2, k_dn=2, horizon=3), 0.01, 0.02)
    a, b = 100 * (111 * 0.98 / (101 * 1.01) - 1), 100 * (97 * 0.98 / (100 * 1.01) - 1)
    assert found["target"][0].tolist() == [1, 0] and np.allclose(found["net"][0], [a, b]) and np.isnan(found["net"][1:]).all()
    signal = np.zeros((5, 2), bool)
    signal[[0, 1], 0] = True
    rows = {r["measure"]: r for r in success(signal, m["eligible"], found, 3)}
    assert rows["target"]["signals"] == rows["target"]["days"] == 1
    assert [rows["target"][k] for k in ("value", "random", "difference")] == [1, 0.5, 0.5]
    assert np.allclose([rows["net"][k] for k in ("value", "random", "difference")], [a, (a + b) / 2, (a - b) / 2])


def test_period_wins_by_hand():
    """Sinyal A menang atas rata-rata di Januari dan kalah di Februari; Maret hanya punya 3 hari sehingga dilewati."""
    dates = pd.bdate_range("2023-01-02", "2023-03-03")
    net = np.stack([np.where(dates.month == 1, 1.0, -1.0), np.zeros(len(dates))], 1)
    signal = np.tile([True, False], (len(dates), 1))
    month, quarter = period_wins(signal, np.ones_like(signal), net, dates)
    assert (month["periods"], month["won"], month["share"]) == (2, 1, 0.5) and quarter["periods"] == 1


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


def toy_project(root, rng):
    """Proyek kecil dengan harga dan prediksi buatan: 2 fold, 2 seed. stgat tahu label sebenarnya, model lain menebak."""
    days, stocks, models = 260, 12, ["class_prior", "lstm", "stgat"]
    variants = ["stgat_no_graph", "stgat_no_gating", "stgat_static_graph", "stgat_basic_features"]
    dates, tickers = pd.bdate_range("2022-01-03", periods=days), np.array([f"S{i:02d}" for i in range(stocks)])
    close = 100 * np.exp(rng.normal(0, 0.02, (days, stocks)).cumsum(0))
    valid, sigma = rng.random(close.shape) > 0.01, np.full(close.shape, 0.02)
    for folder in ("configs", "data/interim", "data/processed", "results/runs"):
        (root / folder).mkdir(parents=True)
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    pd.DataFrame(dict(open=(close * np.exp(rng.normal(0, 0.004, close.shape))).ravel(), close=close.ravel(), adj=1.0, valid=valid.ravel()), index=index).to_parquet(root / "data/interim/panel.parquet")
    np.savez(root / "data/processed/features.npz", dates=dates.to_numpy("datetime64[D]"), tickers=tickers, eligible=valid, valid=valid, price=close, sigma=sigma)
    plan = dict(folds=["fold1", "fold2"], seeds=2, compared_models=models[1:], sha256={},
                runs=[dict(labels="lag_corrected", hyperparameters="lag_corrected", models=models + variants), dict(labels="raw", hyperparameters="raw", models=models), dict(labels="raw", hyperparameters="lag_corrected", models=["stgat"])])
    (root / "configs/FINAL.yaml").write_text(yaml.safe_dump(plan))
    later = np.vstack([close[10:] / close[:-10] - 1, np.full((10, stocks), np.nan)])
    truth, runs = np.where(np.isnan(later), np.nan, np.sign(later) * (np.abs(later) > 0.03)), []
    for name, labels, hyperparameters in final.groups(plan):
        for fold, spans in dict(fold1=((20, 60), (70, 160)), fold2=((110, 150), (160, 250))).items():
            for seed in range(2):
                run_id = f"{name}_{labels}_{hyperparameters}_{fold}_{seed}"
                (root / "results/runs" / run_id).mkdir()
                (root / "results/runs" / run_id / "git_commit.txt").write_text("abc")
                for split, (lo, hi) in zip(("val", "test"), spans):
                    r, c = np.nonzero(valid[lo:hi])
                    y = truth[r + lo, c]
                    p = np.tile([0.3, 0.3, 0.4], (len(r), 1)) if name == "class_prior" else rng.dirichlet([5, 5, 5], len(r))
                    if name == "stgat":
                        p = (p + 2 * np.eye(3)[np.nan_to_num(y).astype(int) + 1]) / 3
                    pd.DataFrame(dict(date=dates[r + lo], ticker=tickers[c], y_raw=y, p_lower=p[:, 0], p_vertical=p[:, 1], p_upper=p[:, 2])).to_parquet(root / "results/runs" / run_id / f"preds_{split}.parquet", index=False)
                runs.append(dict(run_id=run_id, model=name, train_labels=labels, hyperparameters=hyperparameters, fold=fold, seed=seed))
    pd.DataFrame(runs).to_csv(root / "results/FINAL_RUNS.csv", index=False)
    return plan


def test_whole_final_report_on_toy_data(tmp_path, monkeypatch, capsys):
    """Seluruh laporan akhir harus bisa dihitung sebelum test sungguhan dibuka, dan model yang tahu jawabannya harus terlihat unggul."""
    plan, results = toy_project(tmp_path, np.random.default_rng(0)), tmp_path / "results"
    for module in (evaluate_test, backtest, signal_success, draw_figures):
        for name, value in dict(RESULTS=results, RUNS=results / "FINAL_RUNS.csv", OUT=results / "test", TABLES=results / "test", TEST_LOG=results / "TEST_LOG.csv", FINAL=tmp_path / "configs/FINAL.yaml",
                                PANEL=tmp_path / "data/interim/panel.parquet", frozen_plan=lambda: plan, git_state=lambda: "abc").items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(backtest, "OUT", tmp_path / "data/processed")
    monkeypatch.setitem(backtest.RULES["backtest"], "random_draws", 20)
    monkeypatch.setattr("sys.argv", ["x"])
    for module in (evaluate_test, backtest, signal_success, draw_figures):
        module.main()
    assert len(list((results / "test/figures").glob("*.png"))) == 3
    evaluate_test.main()
    assert "tidak ada pembukaan baru" in capsys.readouterr().out
    key = dict(train_labels="lag_corrected", hyperparameters="lag_corrected")
    pick = lambda file, **want: (lambda t: t[(t[list(want)] == pd.Series(want)).all(axis=1)])(pd.read_csv(results / "test" / f"{file}.csv"))
    best = lambda model: float(pick("metrics", model=model, rule="daily_best10", fold="all", metric="entry_precision", **key).ensemble.iloc[0])
    assert best("stgat") > 0.9 > best("lstm") > 0.2 and best("class_prior") == 0
    book = pick("backtest", rule="daily_best10", exit="label", cost_multiplier=1, **key).set_index("model")
    assert book.return_per_signal["stgat"] > book.random_return_per_signal["stgat"] and np.isclose(book.p_random_return_per_signal["stgat"], 1 / 21, atol=1e-6)
    assert set(pd.read_csv(results / "test/backtest.csv").exit.dropna()) == {"label", "success"}
    net = pick("signal_success", rule="daily_best10", measure="net", **key).set_index("model")
    assert net.difference["stgat"] > 0 and len(pd.read_csv(results / "TEST_LOG.csv")) == len(final.groups(plan))
    test = pick("significance", family="stgat_vs_baseline_lag_corrected", b_model="lstm")
    assert test.dm.iloc[0] < 0 and test.p_holm.iloc[0] < 0.01
