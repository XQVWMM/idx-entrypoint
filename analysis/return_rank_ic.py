"""RankIC terhadap return maju dan selisih desil (D52) -> results/return_rank_ic.csv.

python -m analysis.return_rank_ic           # pengembangan
python -m analysis.return_rank_ic --test    # juga test: deskriptif, post-hoc, dicatat di POST_HOC_TEST_LOG.csv
Return maju r_h = price(t+1+h) / price(t+1) - 1 (harga penutupan yang sama dengan label), hanya baris dengan return lengkap.
"""
import argparse
import functools

import numpy as np
import pandas as pd

from analysis.power_and_precision_bounds import newey_west_se
from analysis.stored_predictions import LABELS, MODELS, WINDOWS, dev, log_test_look, positions, test
from preprocess.config import OUT
from training.run_experiments import RESULTS
from training.selective_metrics import daily_ic

HORIZONS = (1, 5, 10)
SHARE = 0.1


@functools.cache
def forward_returns():
    price = np.load(OUT / "features.npz")["price"]
    out = {}
    for h in HORIZONS:
        r = np.full(price.shape, np.nan)
        r[:-(1 + h)] = price[1 + h:] / price[1:-h] - 1
        out[h] = r
    return out


def decile_spread(score, ret, day):
    """Rata-rata harian return 10% skor teratas dikurangi 10% terbawah, dan t Newey-West (lag 9)."""
    frame = pd.DataFrame(dict(day=day, score=score, ret=ret))
    size = np.ceil(SHARE * frame.groupby("day").score.transform("size"))
    top = frame.groupby("day").score.rank(ascending=False, method="first") <= size
    bottom = frame.groupby("day").score.rank(method="first") <= size
    spread = frame[top].groupby("day").ret.mean() - frame[bottom].groupby("day").ret.mean()
    return spread.mean(), spread.mean() / newey_west_se(spread.to_numpy())


def evaluate(rows, p):
    row, column = positions(rows)
    score, out = p[:, 2] - p[:, 0], {}
    for h, r in forward_returns().items():
        ret = r[row, column]
        keep = np.isfinite(ret)
        day = pd.factorize(row[keep], sort=True)[0]
        out[f"rank_ic_{h}"] = daily_ic(p[keep], ret[keep], day).mean()
        if h == 10:
            out["spread_10"], out["spread_10_t"] = decile_spread(score[keep], ret[keep], day)
            out["days"] = day.max() + 1
    return out


def development():
    rows = []
    for model in [*MODELS, "random_guess"]:
        for labels in LABELS:
            for window in WINDOWS:
                table, p = dev(model, labels, window)
                rows.append(dict(period="development", part=window, model=model, train_labels=labels, **evaluate(table, p.mean(0))))
    return pd.DataFrame(rows)


def test_period():
    rows = []
    for model in [*MODELS, "random_guess"]:
        for labels in LABELS:
            table, p = test(model, labels)
            p = p.mean(0)
            rows.append(dict(period="test", part="all", model=model, train_labels=labels, **evaluate(table, p)))
            for fold, part in table.groupby("fold"):
                rows.append(dict(period="test", part=fold, model=model, train_labels=labels, **evaluate(part, p[part.index])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    table = development()
    if a.test:
        seen = test_period()
        log_test_look("D52_return_rank_ic", seen)
        table = pd.concat([table, seen], ignore_index=True)
    table.to_csv(RESULTS / "return_rank_ic.csv", index=False, lineterminator="\n", float_format="%.6f")
    summary = table[table.part.isin(["fold1", "inner1", "all"])]
    print(summary.groupby(["period", "train_labels", "model"], sort=False)[["rank_ic_1", "rank_ic_5", "rank_ic_10", "spread_10", "spread_10_t"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
