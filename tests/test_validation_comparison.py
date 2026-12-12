import numpy as np

from training.compare_validation_results import block_weights, daily_counts, scores
from training.selective_metrics import metrics


def test_counts_give_the_same_scores_as_metrics():
    rng = np.random.default_rng(0)
    p, y, day = rng.dirichlet([1, 1, 1], 400), rng.integers(0, 3, 400), np.repeat(np.arange(40), 10)
    for tau in (0.0, 0.6):
        macro_f1, gap = scores(daily_counts(p, y, day, tau).sum(0))
        m = metrics(p, y, tau)
        assert np.isclose(macro_f1, m["macro_f1"]) and np.isclose(gap, m["entry_precision"] - m["entry_base_rate"])


def test_every_bootstrap_draw_has_as_many_days_as_the_data():
    assert (block_weights(37, 50, np.random.default_rng(0)).sum(1) == 37).all()
