import numpy as np

from training.compare_seed_ensembles import METRICS, daily, measure
from training.compare_validation_results import block_weights, daily_counts, scores
from training.selective_metrics import best_of_day, choose_tau, daily_ic, metrics
from training.split_leakage_comparison import block_positions, distance_to, reshuffle
from training.validation_block_comparison import nearest_training_label


class ThreeStocks:
    """Hari 0-299 latih dan 320-359 validasi, tiga saham tiap hari."""
    span = {"train": (0, 300), "val": (320, 360)}

    def days(self, split):
        return np.arange(*self.span[split])

    def samples(self, split):
        d = self.days(split)
        return np.repeat(d, 3), np.tile(np.arange(3), len(d)), np.tile([0, 1, 2], len(d))


def test_blocks_give_exactly_the_validation_days_and_respect_the_purge():
    rng = np.random.default_rng(0)
    for length in (1, 5, 21, 53):
        p = block_positions(637, 106, length, rng)
        assert len(np.unique(p)) == 106 and p.min() >= 0 and p.max() < 637
    for kind, gap in (("blocks10", 0), ("blocks10_purge5", 5)):
        data = reshuffle(ThreeStocks(), kind, 0)
        val, train = np.unique(data.samples("val")[0]), data.samples("train")[0]
        assert len(val) == 40 and (distance_to(train, val) > gap).all() and not np.isin(train, val).any()
    assert len(np.unique(reshuffle(ThreeStocks(), "blocks10", 0).samples("train")[0])) == 300


def test_nearest_training_label_prefers_the_earlier_day_on_ties():
    data = ThreeStocks()
    data.samples = lambda split: dict(train=(np.array([0, 10, 4]), np.array([0, 0, 1]), np.array([2, 0, 1])),
                                      val=(np.array([5, 8, 6, 7]), np.array([0, 0, 1, 2]), np.zeros(4, int)))[split]
    distance, label = nearest_training_label(data)
    assert distance.tolist() == [5, 2, 2, np.inf] and label.tolist() == [1, -1, 0, 0]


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
