"""Apakah tetangga graph membawa informasi tentang label (D53) -> results/neighbour_information.csv.

python -m analysis.neighbour_information
Hari latih + validasi fold 1 (baris 142-798), hanya pengembangan. Skor = rata-rata return 5 hari terakhir dari 10 tetangga graph (graph.npz),
atau dari 10 saham acak yang memenuhi syarat hari itu (kontrol, seed 0-4). IC terhadap label raw, sebelum dan sesudah dikurangi pengaruh
return 5 hari saham itu sendiri (regresi silang harian dengan intersep).
"""
import numpy as np
import pandas as pd

from analysis.factor_rules import lagged
from analysis.power_and_precision_bounds import newey_west_se
from analysis.stored_predictions import as_score
from preprocess.config import OUT
from training.run_experiments import RESULTS
from training.selective_metrics import daily_ic

FIRST, LAST, NEIGHBOURS, SEEDS = 142, 799, 10, 5


def residual(signal, own, day):
    """Sisa regresi silang harian signal ~ 1 + own."""
    frame = pd.DataFrame(dict(day=day, s=signal, o=own))
    centred = frame[["s", "o"]] - frame.groupby("day")[["s", "o"]].transform("mean")
    slope = (centred.s * centred.o).groupby(day).sum() / (centred.o ** 2).groupby(day).sum()
    return (centred.s - slope.reindex(day).to_numpy() * centred.o).to_numpy()


def main():
    f, peers = np.load(OUT / "features.npz"), np.load(OUT / "graph.npz")["neighbors"][:, :, :NEIGHBOURS].astype(int)
    price, eligible, y = f["price"], f["eligible"], np.load(OUT / "labels_raw.npz")["y"]
    own = price / lagged(price, 5) - 1
    rows = {"own_5d_return": [], "graph_neighbours": [], **{f"random_neighbours_seed{s}": [] for s in range(SEEDS)}}
    days, labels, owns = [], [], []
    rngs = [np.random.default_rng(s) for s in range(SEEDS)]
    for t in range(FIRST, LAST):
        stocks = np.nonzero(eligible[t] & np.isfinite(y[t]) & np.isfinite(own[t]))[0]
        if len(stocks) < 20:
            continue
        pool = np.nonzero(eligible[t] & np.isfinite(own[t]))[0]
        graph = np.where(peers[t, stocks] >= 0, own[t][peers[t, stocks]], np.nan)
        rows["graph_neighbours"].append(np.nanmean(np.where(np.isfinite(graph), graph, np.nan), 1))
        for s, rng in enumerate(rngs):
            keys = rng.random((len(stocks), len(pool)))
            keys[pool[None, :] == stocks[:, None]] = np.inf
            rows[f"random_neighbours_seed{s}"].append(own[t][pool[np.argsort(keys, 1)[:, :NEIGHBOURS]]].mean(1))
        rows["own_5d_return"].append(own[t, stocks])
        days.append(np.full(len(stocks), t))
        labels.append(y[t, stocks])
        owns.append(own[t, stocks])
    day, label, mine = (np.concatenate(a) for a in (days, labels, owns))
    day = pd.factorize(day, sort=True)[0]
    out = []

    def summary(name, adjusted, score, keep):
        ic = daily_ic(as_score(score), label[keep], day[keep])
        return dict(signal=name, adjusted_for_own_return=adjusted, ic=ic.mean(), t_newey_west=ic.mean() / newey_west_se(ic), days=len(ic))

    for name, parts in rows.items():
        signal = np.concatenate(parts)
        have = np.isfinite(signal)
        out.append(summary(name, False, signal[have], have))
        if name != "own_5d_return":
            out.append(summary(name, True, residual(signal[have], mine[have], day[have]), have))
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "neighbour_information.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
