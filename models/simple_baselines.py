"""Pembanding tanpa deep learning. Semua mengembalikan fungsi (data, split) -> logit (log-peluang)."""
import lightgbm as lgb
import numpy as np


def class_prior(data, config, seed):
    """Peluang = proporsi kelas di train; prediksinya selalu kelas terbanyak."""
    n = np.bincount(data.samples("train")[2], minlength=3)
    return lambda data, split: np.tile(np.log(n / n.sum()), (len(data.samples(split)[2]), 1))


def random_guess(data, config, seed):
    """Kelas diundi menurut proporsi train."""
    prior = class_prior(data, config, seed)
    return lambda data, split: prior(data, split) + np.random.default_rng(seed).gumbel(size=prior(data, split).shape)


def lightgbm(data, config, seed, shuffle_labels=False):
    """Fitur hari terakhir saja, loss multiclass dengan bobot kelas dan uniqueness yang sama."""
    (r, c, y), (rv, cv, yv) = data.samples("train"), data.samples("val")
    weight = data.class_weights()[y] * data.uniqueness[r, c]
    if shuffle_labels:
        y = np.random.default_rng(seed).permutation(y)
    o = dict(config["lightgbm"])
    stop = lgb.early_stopping(o.pop("early_stopping"), verbose=False)
    model = lgb.LGBMClassifier(objective="multiclass", random_state=seed, deterministic=True, force_row_wise=True, verbose=-1, **o)
    model.fit(data.X[r, c], y, sample_weight=weight, eval_X=data.X[rv, cv], eval_y=yv, callbacks=[stop])

    def logits(data, split):
        r, c, _ = data.samples(split)
        return np.log(model.predict_proba(data.X[r, c]).clip(1e-12))

    return logits


SIMPLE = dict(class_prior=class_prior, random_guess=random_guess, lightgbm=lightgbm,
              lightgbm_shuffled_labels=lambda d, c, s: lightgbm(d, c, s, shuffle_labels=True))
