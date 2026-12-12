"""Pengaruh label latih (denoised, raw, varian denoiser) di dua fold pengembangan -> results/training_label_comparison.csv.

Selisih = label itu dikurangi label denoised bawaan, pada model dan fold yang sama.
stgat_minus_model = ST-GAT dikurangi model itu, dengan label latih dan fold yang sama. CI 95%: bootstrap blok hari dan seed, tanpa koreksi banyak perbandingan.
"""
import numpy as np
import pandas as pd

from training.compare_validation_results import DRAWS, block_weights, daily_counts, scores
from training.run_experiments import REGISTRY, RESULTS

BASE = "denoised"
MODELS = ("lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master", "stgat")


def main():
    registry = pd.read_csv(REGISTRY).query("hyperparameters == 'denoised'").replace({"model": {"stgat_raw_labels": "stgat"}})
    registry = registry[registry.model.isin(MODELS)]
    rng, weights, point, boot = np.random.default_rng(0), {}, {}, {}
    for key, runs in registry.groupby(["model", "fold", "train_labels"], sort=False):
        assert len(runs) == 5 and runs.seed.nunique() == 5, key
        counts = []
        for run_id in runs.run_id:
            q = pd.read_parquet(RESULTS / "runs" / run_id / "preds_val.parquet")
            counts.append(daily_counts(q[["p_lower", "p_vertical", "p_upper"]].to_numpy(), q.y_raw.to_numpy() + 1, pd.factorize(q.date, sort=True)[0], 0.0))
        counts = np.stack(counts)
        w = weights.setdefault(key[1], block_weights(counts.shape[1], DRAWS, rng))
        point[key] = np.array(scores(counts.sum(1))).mean(1)
        seeds = rng.integers(0, 5, (DRAWS, 5))
        boot[key] = np.array([np.take_along_axis(s, seeds, 1).mean(1) for s in scores(np.einsum("bd,sdyc->bsyc", w, counts))])
    folds = list(weights)
    point.update({(m, "mean", l): np.mean([point[m, f, l] for f in folds], 0) for m, f, l in list(point) if f == folds[0]})
    boot.update({(m, "mean", l): np.mean([boot[m, f, l] for f in folds], 0) for m, f, l in list(boot) if f == folds[0]})
    rows = []
    for (model, fold, labels), value in point.items():
        for i, metric in enumerate(("macro_f1", "entry_gap")):
            base = (model, fold, BASE)
            low, high = np.percentile(boot[model, fold, labels][i], [2.5, 97.5])
            dlow, dhigh = np.percentile((boot[model, fold, labels] - boot[base])[i], [2.5, 97.5])
            glow, ghigh = np.percentile((boot["stgat", fold, labels] - boot[model, fold, labels])[i], [2.5, 97.5])
            rows.append(dict(metric=metric, model=model, fold=fold, train_labels=labels, value=value[i], ci_low=low, ci_high=high,
                             minus_denoised=value[i] - point[base][i], diff_ci_low=dlow, diff_ci_high=dhigh,
                             stgat_minus_model=point["stgat", fold, labels][i] - value[i], stgat_ci_low=glow, stgat_ci_high=ghigh))
    out = pd.DataFrame(rows).sort_values(["metric", "model", "fold", "train_labels"], kind="stable")
    out.to_csv(RESULTS / "training_label_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
