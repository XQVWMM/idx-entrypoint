"""Gabungan 5 seed (rata-rata peluang) di dua fold pengembangan -> results/seed_ensemble_comparison.csv.

Satu kelompok = model, label latih, dan asal hyperparameter. Kolom selisih:
- stgat_minus_model: ST-GAT dikurangi model itu, label dan asal hyperparameter sama.
- minus_raw: model itu dikurangi model yang sama dengan label raw, hyperparameter sama.
- minus_raw_own: seperti minus_raw, tetapi masing-masing memakai hyperparameter hasil tuning dengan labelnya sendiri.
CI 95% dari bootstrap blok hari; kelima seed dianggap tetap, tanpa koreksi banyak perbandingan.
"""
import numpy as np
import pandas as pd

from training.compare_validation_results import DRAWS, block_weights, daily_counts, scores
from training.run_experiments import CONFIG, REGISTRY, RESULTS, UNTUNED
from training.selective_metrics import best_of_day, choose_tau, daily_ic

METRICS = ("macro_f1", "entry_gap", "entry_gap_coverage20", "entry_gap_daily_best", "ic", "mse")
SEEDS = 5


def daily(p, y, day, tau=None, best=None):
    """Jumlah prediksi per hari untuk tiga aturan (tanpa abstain, coverage 20%, terbaik tiap hari), IC, dan kesalahan kuadrat.

    Bila `tau` dan `best` kosong, keduanya dihitung dari `p` sendiri (validasi).
    """
    rules = CONFIG["selective"]
    tau = choose_tau(p, rules["target_coverage"]) if tau is None else tau
    best = best_of_day(p, day, rules["daily_share"]) if best is None else best
    return daily_counts(p, y, day), daily_counts(p, y, day, tau), daily_counts(p, y, day, pred=best), daily_ic(p, y, day), np.bincount(day, ((p - np.eye(3)[y]) ** 2).sum(1))


def measure(parts, weights):
    """METRICS untuk tiap baris bobot hari: [metrik, baris]."""
    *counts, ic, error = parts
    full, selective, best = (np.einsum("bd,dyc->byc", weights, c) for c in counts)
    macro_f1, gap = scores(full)
    return np.stack([macro_f1, gap, scores(selective)[1], scores(best)[1], weights @ ic / weights.sum(1), weights @ error / full.sum((1, 2))])


def tuned_runs():
    """Run dengan hyperparameter hasil tuning per label; run ulang terakhir yang dipakai."""
    registry = pd.read_csv(REGISTRY).query("hyperparameters in ('raw', 'lag_corrected') and fold in ('fold1', 'inner1')")
    return registry[~registry.model.isin(UNTUNED)].drop_duplicates(["model", "train_labels", "hyperparameters", "fold", "seed"], keep="last")


def main():
    rng, weights, point, boot, single = np.random.default_rng(0), {}, {}, {}, {}
    for (*group, fold), runs in tuned_runs().groupby(["model", "train_labels", "hyperparameters", "fold"], sort=False):
        assert len(runs) == SEEDS, (group, fold)
        tables = [pd.read_parquet(RESULTS / "runs" / run_id / "preds_val.parquet") for run_id in runs.run_id]
        y, day = tables[0].y_raw.to_numpy() + 1, pd.factorize(tables[0].date, sort=True)[0]
        P = np.stack([q[["p_lower", "p_vertical", "p_upper"]].to_numpy() for q in tables])
        one, key = np.ones((1, day.max() + 1)), (*group, fold)
        w = weights.setdefault(fold, block_weights(one.shape[1], DRAWS, rng))
        together = daily(P.mean(0), y, day)
        point[key], boot[key] = measure(together, one)[:, 0], measure(together, w)
        single[key] = np.stack([measure(daily(p, y, day), one)[:, 0] for p in P])
    folds = list(weights)
    for group in {key[:3]: None for key in point}:
        if all((*group, fold) in point for fold in folds):
            for table in (point, boot, single):
                table[(*group, "mean")] = np.mean([table[(*group, fold)] for fold in folds], 0)
    rows = []
    for key in point:
        row = dict(model=key[0], train_labels=key[1], hyperparameters=key[2], fold=key[3])
        others = dict(stgat_minus_model=("stgat", *key[1:]), minus_raw=(key[0], "raw", *key[2:]))
        if key[1] == key[2]:
            others["minus_raw_own"] = (key[0], "raw", "raw", key[3])
        for i, metric in enumerate(METRICS):
            low, high = np.percentile(boot[key][i], [2.5, 97.5])
            values = dict(metric=metric, ensemble=point[key][i], ci_low=low, ci_high=high, seed_mean=single[key][:, i].mean(), seed_std=single[key][:, i].std(ddof=1))
            for name, other in others.items():
                sign = -1 if name == "stgat_minus_model" else 1
                if other != key and other in point:
                    low, high = np.percentile(sign * (boot[key] - boot[other])[i], [2.5, 97.5])
                    values |= {name: sign * (point[key] - point[other])[i], f"{name}_ci_low": low, f"{name}_ci_high": high}
            rows.append({**row, **values})
    out = pd.DataFrame(rows).sort_values(["hyperparameters", "metric", "fold", "train_labels"], kind="stable")
    out.to_csv(RESULTS / "seed_ensemble_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(out[(out.fold == "mean") & (out.metric != "mse")].drop(columns="fold").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
