"""Ensemble ranking harian 7 model dengan bobot sama (D57) -> results/rank_ensemble_development.csv, results/rank_ensemble_test.csv.

python -m analysis.rank_ensemble           # pengembangan dan keputusan gerbang
python -m analysis.rank_ensemble --test    # test, hanya untuk label yang lolos gerbang; post-hoc, dicatat di POST_HOC_TEST_LOG.csv
Gerbang: IC ensemble rata-rata dua window pengembangan lebih tinggi daripada IC model tunggal terbaik di pengembangan (dev_best).
"""
import argparse

import numpy as np
import pandas as pd

from analysis.stored_predictions import LABELS, MODELS, WINDOWS, as_score, dev, log_test_look, test
from evaluation.significance_tests import holm
from training.compare_validation_results import DRAWS, block_weights
from training.run_experiments import RESULTS
from training.selective_metrics import ENTRY, best_of_day, daily_ic

SHARE = 0.1


def daily_rank(score, day):
    """Ranking dalam hari, dinormalkan ke [0, 1]."""
    s = pd.Series(score).groupby(day)
    return ((s.rank() - 1) / (s.transform("size") - 1).clip(lower=1)).to_numpy()


def combine(rows, probabilities):
    """Skor ensemble per baris dari peluang ensemble seed tiap model (baris semua model sama)."""
    day = pd.factorize(rows.date, sort=True)[0]
    return np.mean([daily_rank(p[:, 2] - p[:, 0], day) for p in probabilities.values()], 0)


def daily_parts(rows, p):
    """Per hari dengan label teramati: IC, entry benar dan sinyal top-10% (seleksi atas semua baris hari itu)."""
    chosen = best_of_day(p, pd.factorize(rows.date, sort=True)[0], SHARE) == ENTRY
    seen = rows.y_raw.notna().to_numpy()
    y, dates = rows.y_raw[seen].to_numpy(int) + 1, rows.date[seen].to_numpy()
    frame = pd.DataFrame(dict(date=dates, hits=chosen[seen] & (y == ENTRY), picked=chosen[seen])).groupby("date").sum().astype(float)
    frame["ic"] = daily_ic(p[seen], y, pd.factorize(dates, sort=True)[0])
    return frame


def development():
    rows, correlation = [], []
    for labels in LABELS:
        for window in WINDOWS:
            loaded = {m: dev(m, labels, window) for m in MODELS}
            table = loaded[MODELS[0]][0]
            assert all(t.equals(table) for t, _ in loaded.values())
            probabilities = {m: p.mean(0) for m, (_, p) in loaded.items()}
            day = pd.factorize(table.date, sort=True)[0]
            scores = {**probabilities, "ensemble": as_score(combine(table, probabilities))}
            for name, p in scores.items():
                d = daily_parts(table, p)
                rows.append(dict(train_labels=labels, window=window, model=name, ic=d.ic.mean(), top10_precision=d.hits.sum() / d.picked.sum()))
            for a in MODELS:
                for b in MODELS:
                    s = probabilities[b]
                    correlation.append(dict(train_labels=labels, window=window, a=a, b=b, score_correlation=daily_ic(probabilities[a], s[:, 2] - s[:, 0], day).mean()))
    table = pd.DataFrame(rows)
    mean = table.groupby(["train_labels", "model"]).ic.mean().unstack()
    gate = {}
    for labels in LABELS:
        single = mean.loc[labels, MODELS]
        gate[labels] = dict(dev_best=single.idxmax(), dev_best_ic=single.max(), ensemble_ic=mean.loc[labels, "ensemble"], opens_test=bool(mean.loc[labels, "ensemble"] > single.max()))
    return table, pd.DataFrame(correlation), gate


def compare(parts, a, b, weights):
    """Selisih a - b untuk IC dan presisi top-10%: titik, CI 95% dan p bootstrap dua sisi."""
    out = []
    for metric in ("ic", "top10_precision"):
        if metric == "ic":
            value = lambda w, g: w @ parts[g].ic.to_numpy() / w.sum(-1)
        else:
            value = lambda w, g: (w @ parts[g].hits.to_numpy()) / (w @ parts[g].picked.to_numpy())
        one = np.ones(len(parts[a]))
        point, drawn = value(one, a) - value(one, b), value(weights, a) - value(weights, b)
        out.append(dict(metric=metric, a=a, b=b, difference=point, ci_low=np.percentile(drawn, 2.5), ci_high=np.percentile(drawn, 97.5),
                        p=min(1.0, 2 * min((drawn <= 0).mean(), (drawn >= 0).mean()))))
    return out


def test_period(labels, dev_best):
    loaded = {m: test(m, labels) for m in MODELS}
    table = loaded[MODELS[0]][0]
    assert all(t.equals(table) for t, _ in loaded.values())
    probabilities = {m: p.mean(0) for m, (_, p) in loaded.items()}
    scores = {"ensemble": as_score(combine(table, probabilities)), dev_best: probabilities[dev_best], "stgat": probabilities["stgat"]}
    parts = {name: daily_parts(table, p) for name, p in scores.items()}
    assert all(part.index.equals(parts["ensemble"].index) for part in parts.values())
    weights = block_weights(len(parts["ensemble"]), DRAWS, np.random.default_rng(0))
    rows = [dict(train_labels=labels, **r) for other in dict.fromkeys([dev_best, "stgat"]) for r in compare(parts, "ensemble", other, weights)]
    fold = table.groupby("date").fold.first().reindex(parts["ensemble"].index).to_numpy()
    for r in rows:
        ic_a, ic_b = (parts[g].ic.groupby(fold).mean() for g in (r["a"], r["b"]))
        r["folds_ensemble_higher_ic"] = int((ic_a > ic_b).sum())
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())
    levels = [dict(train_labels=labels, metric="level", a=name, ic=parts[name].ic.mean(), top10_precision=parts[name].hits.sum() / parts[name].picked.sum()) for name in parts]
    return pd.concat([out, pd.DataFrame(levels)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    table, correlation, gate = development()
    table.to_csv(RESULTS / "rank_ensemble_development.csv", index=False, lineterminator="\n", float_format="%.6f")
    correlation.to_csv(RESULTS / "model_score_correlation.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.pivot_table(index="model", columns=["train_labels", "window"], values=["ic", "top10_precision"]).round(4).to_string())
    off_diagonal = correlation[correlation.a != correlation.b]
    print("korelasi score antar-model (rata-rata):", off_diagonal.groupby("train_labels").score_correlation.mean().round(3).to_dict())
    print(gate)
    if a.test:
        opened = [test_period(labels, g["dev_best"]) for labels, g in gate.items() if g["opens_test"]]
        if opened:
            result = pd.concat(opened, ignore_index=True)
            log_test_look("D57_rank_ensemble", result)
            result.to_csv(RESULTS / "rank_ensemble_test.csv", index=False, lineterminator="\n", float_format="%.6f")
            print(result.round(4).to_string(index=False))
        else:
            print("tidak ada label yang lolos gerbang; test tidak dibuka")


if __name__ == "__main__":
    main()
