"""Rezim pasar dan kapan model punya sinyal (D54) -> results/regimes.csv, results/regime_tests.csv.

python -m analysis.regime_analysis           # variabel rezim dan pola di validasi pengembangan
python -m analysis.regime_analysis --test    # juga H54a dan H54b di test: post-hoc, dicatat di POST_HOC_TEST_LOG.csv
Variabel rezim hari t memakai 20 hari sampai t: dispersi silang return log 20 hari, gerak_bersama = var(return pasar) / rata-rata var(return saham),
volatilitas pasar = std return pasar (rata-rata sama bobot saham yang memenuhi syarat).
"""
import argparse
import functools

import numpy as np
import pandas as pd

from analysis.rank_ensemble import daily_parts
from analysis.stored_predictions import MODELS, WINDOWS, dev, log_test_look, test
from evaluation.significance_tests import holm
from preprocess.config import OUT
from training.compare_validation_results import DRAWS, block_weights
from training.run_experiments import RESULTS

WINDOW = 20
LABELS = "lag_corrected"


@functools.cache
def regimes():
    f = np.load(OUT / "features.npz")
    price, eligible = f["price"], f["eligible"]
    returns = pd.DataFrame(np.log(price / np.vstack([np.full((1, price.shape[1]), np.nan), price[:-1]]))).where(eligible)
    market = returns.mean(axis=1)
    stock_var = returns.rolling(WINDOW, min_periods=15).var().where(eligible)
    long_return = pd.DataFrame(np.log(price / np.vstack([np.full((WINDOW, price.shape[1]), np.nan), price[:-WINDOW]]))).where(eligible)
    table = pd.DataFrame(dict(dispersion=long_return.std(axis=1), comovement=market.rolling(WINDOW).var() / stock_var.mean(axis=1),
                              market_vol=market.rolling(WINDOW).std()))
    table.index = f["dates"]
    return table


def mean_ic(loaded):
    """IC harian rata-rata model (hari dengan label teramati)."""
    return pd.concat([daily_parts(rows, p.mean(0)).ic for rows, p in loaded], axis=1).mean(axis=1)


def split_by_median(values):
    return (values > values.median()).to_numpy()


def high_minus_low(series, high, weights):
    a, b = (weights[:, mask] @ series[mask] / weights[:, mask].sum(1) for mask in (high, ~high))
    return a - b


def precision_gap(a, b, high, weights):
    """(presisi a - presisi b) di hari tinggi dikurangi yang sama di hari rendah, untuk tiap baris bobot."""
    part = lambda d, mask: (weights[:, mask] @ d.hits.to_numpy()[mask]) / (weights[:, mask] @ d.picked.to_numpy()[mask])
    return (part(a, high) - part(b, high)) - (part(a, ~high) - part(b, ~high))


def development():
    rows = []
    for window in WINDOWS:
        ic = mean_ic([dev(m, LABELS, window) for m in MODELS])
        regime = regimes().reindex(ic.index)
        for name in ("dispersion", "comovement", "market_vol"):
            high = split_by_median(regime[name])
            rows.append(dict(period="development", part=window, variable=name, ic_high=ic[high].mean(), ic_low=ic[~high].mean(),
                             value_mean=regime[name].mean(), mean_ic=ic.mean()))
    return rows


def test_period():
    loaded = {m: test(m, LABELS) for m in [*MODELS, "stgat_no_graph"]}
    ic = mean_ic([loaded[m] for m in MODELS])
    regime = regimes().reindex(ic.index)
    weights = block_weights(len(ic), DRAWS, np.random.default_rng(0))
    one = np.ones((1, len(ic)))
    dispersion_high = split_by_median(regime.dispersion)
    a = high_minus_low(ic.to_numpy(), dispersion_high, weights)
    graph, plain = daily_parts(*_ensemble(loaded["stgat"])), daily_parts(*_ensemble(loaded["stgat_no_graph"]))
    assert graph.index.equals(ic.index) and plain.index.equals(ic.index)
    comovement_high = split_by_median(regime.comovement)
    b = precision_gap(graph, plain, comovement_high, weights)
    tests = pd.DataFrame([
        dict(hypothesis="H54a", statistic="mean IC 7 model: dispersi tinggi - rendah", value=high_minus_low(ic.to_numpy(), dispersion_high, one)[0],
             ci_low=np.percentile(a, 2.5), ci_high=np.percentile(a, 97.5), p=(a <= 0).mean()),
        dict(hypothesis="H54b", statistic="(presisi stgat - tanpa graph): gerak_bersama tinggi - rendah", value=precision_gap(graph, plain, comovement_high, one)[0],
             ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5), p=min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))),
    ])
    tests["p_holm"] = holm(tests.p.to_numpy())
    rows = loaded["stgat"][0]
    fold = rows.groupby("date").fold.first().reindex(ic.index)
    per_fold = regime.assign(mean_ic=ic, fold=fold.to_numpy()).groupby("fold").mean().reset_index()
    return tests, per_fold


def _ensemble(loaded):
    rows, p = loaded
    return rows, p.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    table = pd.DataFrame(development())
    print(table.round(4).to_string(index=False))
    if a.test:
        tests, per_fold = test_period()
        log_test_look("D54_regimes", pd.concat([tests, per_fold], ignore_index=True))
        tests.to_csv(RESULTS / "regime_tests.csv", index=False, lineterminator="\n", float_format="%.6f")
        table = pd.concat([table, per_fold.assign(period="test")], ignore_index=True)
        print(tests.round(4).to_string(index=False))
        print(per_fold.round(4).to_string(index=False))
    table.to_csv(RESULTS / "regimes.csv", index=False, lineterminator="\n", float_format="%.6f")


if __name__ == "__main__":
    main()
