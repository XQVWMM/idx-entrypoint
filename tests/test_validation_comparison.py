import numpy as np

from training.compare_seed_ensembles import METRICS, daily, measure
from training.compare_validation_results import block_weights, daily_counts, scores
from training.selective_metrics import best_of_day, choose_tau, daily_ic, metrics


def test_counts_give_the_same_scores_as_metrics():
    rng = np.random.default_rng(0)
    p, y, day = rng.dirichlet([1, 1, 1], 400), rng.integers(0, 3, 400), np.repeat(np.arange(40), 10)
    for tau in (0.0, 0.6):
        macro_f1, gap = scores(daily_counts(p, y, day, tau).sum(0))
        m = metrics(p, y, tau)
        assert np.isclose(macro_f1, m["macro_f1"]) and np.isclose(gap, m["entry_precision"] - m["entry_base_rate"])


def test_every_bootstrap_draw_has_as_many_days_as_the_data():
    assert (block_weights(37, 50, np.random.default_rng(0)).sum(1) == 37).all()


def test_ensemble_scores_match_metrics():
    rng = np.random.default_rng(0)
    p, y, day = rng.dirichlet([1, 1, 1], 400), rng.integers(0, 3, 400), np.repeat(np.arange(40), 10)
    got = dict(zip(METRICS, measure(daily(p, y, day), np.ones((1, 40)))[:, 0]))
    full, selective, best = metrics(p, y), metrics(p, y, choose_tau(p, 0.2)), metrics(p, y, pred=best_of_day(p, day, 0.1))
    want = dict(macro_f1=full["macro_f1"], entry_gap=full["entry_precision"] - full["entry_base_rate"], mse=full["mse"],
                entry_gap_coverage20=selective["entry_precision"] - selective["entry_base_rate"],
                entry_gap_daily_best=best["entry_precision"] - best["entry_base_rate"], ic=daily_ic(p, y, day).mean())
    assert all(np.isclose(got[k], want[k]) for k in METRICS)
