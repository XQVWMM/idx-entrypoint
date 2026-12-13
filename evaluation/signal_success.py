"""Seberapa sering sinyal harian terbaik berhasil, dibanding beli acak.

python -m evaluation.signal_success              -> results/test/signal_success.csv dan period_wins.csv
python -m evaluation.signal_success --validation -> results/validation/..., dari dua fold pengembangan; harga dipotong sebelum periode test

Beli di pembukaan t+1, jual di pembukaan setelah penutupan pertama yang mencapai target untung atau batas rugi, paling lambat setelah H hari (success_rule di configs/evaluation.yaml).
- target: target untung tercapai lebih dulu. profit: hasil setelah biaya di atas nol. net: hasil setelah biaya, persen.
- random: rata-rata semua saham yang memenuhi syarat pada hari yang sama, yaitu harapan bila membeli acak.
- Tiap hari berbobot sama; hanya hari yang jendela H harinya sudah selesai. CI 95%: bootstrap blok H hari.
period_wins: bagian bulan dan kuartal saat hasil bersih sinyal dengan aturan jual label tesis di atas rata-rata semua saham; p satu sisi terhadap 50%.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evaluation.backtest import RULES, market, saved_signals, signal_grid, trades
from evaluation.evaluate_test import COVERAGE, read, signals as decisions
from evaluation.train_final_models import GROUP, frozen_plan
from preprocess.config import OUT, SPEC
from training.compare_seed_ensembles import tuned_runs
from training.compare_validation_results import DRAWS, block_weights
from training.run_experiments import RESULTS
from training.selective_metrics import choose_tau

LABEL_RULE = {k: SPEC["label"][k] for k in ("k_up", "k_dn", "horizon")}
PERIODS = {"month": ("M", 15), "quarter": ("Q", 40)}


def outcomes(m, rule, buy, sell):
    """{ukuran: [hari x saham]}; NaN bila tidak terbeli atau jendelanya belum selesai."""
    trade = trades(m, buy, sell, **rule)
    done = np.isfinite(trade["final"]) & (np.arange(len(m["dates"]))[:, None] + rule["horizon"] + 1 < len(m["dates"]))
    found = dict(target=trade["barrier_return"] >= rule["k_up"] * m["sigma"] - 1e-12, profit=trade["final"] > 1, net=100 * (trade["final"] - 1))
    return {name: np.where(done, a, np.nan) for name, a in found.items()}


def daily_average(values, chosen):
    use = chosen & np.isfinite(values)
    return np.where(use, values, 0).sum(1) / np.where(use.any(1), use.sum(1), np.nan)


def success(signal, eligible, found, horizon):
    """Nilai sinyal, nilai beli acak, dan selisihnya untuk tiap ukuran, dengan CI bootstrap."""
    rows = []
    for name, values in found.items():
        mine, everyone = daily_average(values, signal), daily_average(values, eligible)
        days = np.isfinite(mine) & np.isfinite(everyone)
        pair = np.stack([mine[days], everyone[days], (mine - everyone)[days]])
        weights = block_weights(pair.shape[1], DRAWS, np.random.default_rng(0), horizon)
        low, high = np.percentile(pair @ weights.T / pair.shape[1], [2.5, 97.5], axis=1)
        rows.append(dict(measure=name, signals=int((signal & np.isfinite(values)).sum()), days=int(days.sum()), value=pair[0].mean(), ci_low=low[0], ci_high=high[0],
                         random=pair[1].mean(), difference=pair[2].mean(), difference_ci_low=low[2], difference_ci_high=high[2]))
    return rows


def period_wins(signal, eligible, net, dates):
    """Bagian bulan dan kuartal saat hasil rata-rata sinyal di atas rata-rata semua saham; periode dengan terlalu sedikit hari dilewati."""
    gap, rows = pd.Series(daily_average(net, signal) - daily_average(net, eligible), index=dates).dropna(), []
    for name, (code, least) in PERIODS.items():
        table = gap.groupby(gap.index.to_period(code)).agg(["mean", "size"])
        won = table["mean"][table["size"] >= least] > 0
        rows.append(dict(period=name, periods=len(won), won=int(won.sum()), share=won.mean(), p=binomtest(int(won.sum()), len(won), 0.5, "greater").pvalue))
    return rows


def validation_signals(m):
    """Nama dan sinyal [strategi, hari, saham] dari gabungan seed di validasi kedua fold pengembangan, dan indeks hari test pertama."""
    names, grids = [], []
    for group, runs in tuned_runs().groupby(GROUP, sort=False):
        both = {}
        for _, part in runs.groupby("fold"):
            rows, p = read(part.run_id, "val")
            for rule, pred in decisions(rows, p.mean(0), choose_tau(p.mean(0), COVERAGE)).items():
                both[rule] = both.get(rule, False) | signal_grid(m, rows, pred)
        names += [dict(zip(GROUP, group)) | dict(rule=rule) for rule in both]
        grids += both.values()
    return names, np.stack(grids), int(np.load(OUT / "split_fold1.npz")["test"][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", action="store_true")
    validation, m = ap.parse_args().validation, market()
    if validation:
        names, signals, stop = validation_signals(m)
    else:
        names, signals, _, stop = saved_signals(frozen_plan(), m)
    m, costs, rule = {k: v if k == "tickers" else v[:stop] for k, v in m.items()}, (RULES["backtest"]["buy"], RULES["backtest"]["sell"]), RULES["success_rule"]
    found, net, rates, wins = outcomes(m, rule, *costs), outcomes(m, LABEL_RULE, *costs)["net"], [], []
    for name, signal in zip(names, signals[:, :stop]):
        if name["rule"].startswith("daily_best") and signal.any():
            rates += [name | row for row in success(signal, m["eligible"], found, rule["horizon"])]
            wins += [name | row for row in period_wins(signal, m["eligible"], net, m["dates"])]
    folder = RESULTS / ("validation" if validation else "test")
    folder.mkdir(exist_ok=True)
    for file, table in (("signal_success", pd.DataFrame(rates)), ("period_wins", pd.DataFrame(wins))):
        table.to_csv(folder / f"{file}.csv", index=False, float_format="%.6f", lineterminator="\n")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
