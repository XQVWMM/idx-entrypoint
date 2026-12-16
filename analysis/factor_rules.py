"""Aturan faktor tanpa pelatihan (D55) -> results/factor_rules.csv dan results/factor_model_correlation.csv.

python -m analysis.factor_rules           # validasi pengembangan
python -m analysis.factor_rules --test    # juga test: deskriptif, post-hoc, dicatat di POST_HOC_TEST_LOG.csv
reversal = -(return 5 hari), momentum = return t-60 sampai t-5, low_volatility = -sigma. Nilai kosong diisi median hari itu.
"""
import argparse
import functools

import numpy as np
import pandas as pd

from analysis.rank_ensemble import daily_parts
from analysis.stored_predictions import LABELS, MODELS, WINDOWS, as_score, dev, log_test_look, positions, test
from preprocess.config import OUT
from training.run_experiments import RESULTS
from training.selective_metrics import daily_ic


def lagged(a, k):
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


@functools.cache
def factors():
    f = np.load(OUT / "features.npz")
    price = f["price"]
    return dict(reversal=-(price / lagged(price, 5) - 1), momentum=lagged(price, 5) / lagged(price, 60) - 1, low_volatility=-f["sigma"])


def rule_scores(rows):
    row, column = positions(rows)
    day = pd.factorize(rows.date, sort=True)[0]
    out = {}
    for name, values in factors().items():
        s = pd.Series(values[row, column])
        out[name] = s.fillna(s.groupby(day).transform("median")).fillna(0).to_numpy()
    return out


def levels(rows, scores, **keys):
    out = []
    for name, score in scores.items():
        d = daily_parts(rows, as_score(score))
        out.append(dict(**keys, rule=name, ic=d.ic.mean(), top10_precision=d.hits.sum() / d.picked.sum(), days=len(d)))
    return out


def development():
    rows, correlation = [], []
    for window in WINDOWS:
        table, _ = dev(MODELS[0], LABELS[0], window)
        scores = rule_scores(table)
        rows += levels(table, scores, period="development", part=window)
        day = pd.factorize(table.date, sort=True)[0]
        for model in MODELS:
            for labels in LABELS:
                other, p = dev(model, labels, window)
                assert other.equals(table)
                p = p.mean(0)
                for name, score in scores.items():
                    correlation.append(dict(window=window, model=model, train_labels=labels, rule=name, score_correlation=daily_ic(p, score, day).mean()))
    return rows, pd.DataFrame(correlation)


def test_period():
    table, _ = test(MODELS[0], LABELS[1])
    scores = rule_scores(table)
    rows = levels(table, scores, period="test", part="all")
    for fold, part in table.groupby("fold"):
        rows += levels(part.reset_index(drop=True), {n: s[part.index] for n, s in scores.items()}, period="test", part=fold)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    rows, correlation = development()
    table = pd.DataFrame(rows)
    if a.test:
        seen = test_period()
        log_test_look("D55_factor_rules", seen)
        table = pd.concat([table, seen], ignore_index=True)
    table.to_csv(RESULTS / "factor_rules.csv", index=False, lineterminator="\n", float_format="%.6f")
    correlation.to_csv(RESULTS / "factor_model_correlation.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.round(4).to_string(index=False))
    print(correlation.groupby(["rule", "model"]).score_correlation.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
