"""Tebakan tanpa model (D45): skor = label raw sampel latih terdekat dari saham yang sama -> results/label_copy_baseline.csv.

python -m analysis.label_copy_baseline
Pembagian sama persis dengan run D41, D43 dan D44 (seed sama). Juga persistensi label y(t) vs y(t+k) -> results/label_persistence.csv.
Hanya hari pengembangan. Desain: configs/post_test_analyses.yaml.
"""
import numpy as np
import pandas as pd

from preprocess.config import OUT
from training.run_experiments import RESULTS
from training.selective_metrics import ENTRY, daily_ic
from training.split_leakage_comparison import SPLITS
from training.validation_block_comparison import PLAN, REUSED, nearest_training_label, splits

PROTOCOLS = {"fold1": (SPLITS + PLAN["fold1"][0], PLAN["fold1"][1]), "inner1": (REUSED["inner1"] + PLAN["inner1"][0], PLAN["inner1"][1])}
LAST_DEV_ROW, HORIZON = 798, 10


def as_score(values):
    """Peluang palsu yang score-nya (p(+1) - p(-1)) sama dengan `values`, untuk fungsi evaluasi yang sama."""
    p = np.zeros((len(values), 3))
    p[:, ENTRY] = values
    return p


def copy_scores():
    rows = []
    for window, (protocols, seeds) in PROTOCOLS.items():
        for kind, seed, data in splits(window, protocols, seeds):
            distance, label = nearest_training_label(data)
            r, _, y = data.samples("val")
            up = label == 1
            rows.append(dict(window=window, protocol=kind, seed=seed, ic=daily_ic(as_score(label), y, pd.factorize(r, sort=True)[0]).mean(),
                             median_distance=np.median(distance), entry_base_rate=(y == ENTRY).mean(),
                             entry_precision_when_copy_is_entry=(y[up] == ENTRY).mean()))
    return pd.DataFrame(rows)


def persistence(max_lag=30):
    """Rata-rata Spearman harian antara label hari t dan t+k dari saham yang sama, hari latih + validasi fold 1."""
    y, start = np.load(OUT / "labels_raw.npz")["y"], int(np.load(OUT / "split_fold1.npz")["train"][0])
    rows = []
    for k in range(1, max_lag + 1):
        t = np.arange(start, LAST_DEV_ROW - HORIZON - k + 1)
        now, later = y[t], y[t + k]
        day, stock = np.nonzero(np.isfinite(now) & np.isfinite(later))
        rows.append(dict(lag=k, ic=daily_ic(as_score(now[day, stock]), later[day, stock], day).mean(), days=len(t)))
    return pd.DataFrame(rows)


def main():
    table, curve = copy_scores(), persistence()
    table.to_csv(RESULTS / "label_copy_baseline.csv", index=False, lineterminator="\n", float_format="%.6f")
    curve.to_csv(RESULTS / "label_persistence.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.groupby(["window", "protocol"], sort=False)[["ic", "median_distance", "entry_precision_when_copy_is_entry", "entry_base_rate"]].agg(["mean", "std"]).round(3).to_string())
    print(curve.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
