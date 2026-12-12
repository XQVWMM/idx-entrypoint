"""Pilih jendela korelasi W pada train fold 1: seberapa bertahan korelasi tetangga terpilih pada 20 hari berikutnya."""
import numpy as np
import pandas as pd

from preprocess.config import ROOT, SPEC
from preprocess.correlation_graph import dynamic_graph, pairwise_correlation
from preprocess.run_preprocessing import arrays
from preprocess.walk_forward_split import folds

AHEAD, K = 20, 5


def main():
    a = arrays()
    returns, active = a["returns"], a["use"]
    start, end = folds(a["dates"], SPEC["split"], SPEC["label"]["horizon"])[0]["train"]
    days = range(start, end - AHEAD, 5)
    future = {t: pairwise_correlation(returns[t + 1:t + 1 + AHEAD], AHEAD / 2) for t in days}
    rows = []
    for window in (20, 40, 60, 90, 120):
        chosen = np.zeros_like(active)
        chosen[[d for t in days for d in (t - 5, t)]] = True
        neighbors, weights = dynamic_graph(returns, active & chosen, window, SPEC["graph"]["min_overlap"], K)
        later, kept, inside = [], [], []
        for t in days:
            i, j = np.nonzero(neighbors[t] >= 0)
            later.append(np.nanmean(future[t][i, neighbors[t][i, j]]))
            inside.append(np.nanmean(weights[t]))
            for s in np.nonzero(active[t] & active[t - 5])[0]:
                kept.append(len(set(neighbors[t, s]) & set(neighbors[t - 5, s])) / K)
        rows.append(dict(window=window, korelasi_dalam_window=np.mean(inside), korelasi_20_hari_berikutnya=np.mean(later),
                         tetangga_sama_setelah_5_hari=np.mean(kept)))
    everyone = np.mean([np.nanmean(future[t][np.ix_(active[t], active[t])][~np.eye(active[t].sum(), dtype=bool)]) for t in days])
    rows.append(dict(window="semua pasangan", korelasi_20_hari_berikutnya=everyone))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(ROOT / "results/correlation_window_sensitivity.csv", index=False, lineterminator="\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
