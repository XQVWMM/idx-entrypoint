"""Bandingkan model hasil tuning di validasi fold 1 -> results/tuned_validation_comparison.csv.

CI 95% dari bootstrap: blok 10 hari (sepanjang horizon label) dan seed diambil ulang bersama. CI tidak dikoreksi untuk banyak perbandingan.
"""
import json

import numpy as np
import pandas as pd

from training.run_experiments import REGISTRY, RESULTS
from training.selective_metrics import ENTRY, decide

REFERENCE = "stgat"
BLOCK = 10
DRAWS = 5000


def daily_counts(p, y, day, tau=0.0, pred=None):
    """Jumlah [hari, label, prediksi]; kolom prediksi terakhir = abstain."""
    out = np.zeros((day.max() + 1, 3, 4))
    np.add.at(out, (day, y, decide(p, tau) if pred is None else pred), 1)
    return out


def scores(counts):
    """Macro-F1 dan (presisi entry - base rate) dari jumlah [..., label, prediksi]."""
    hit = np.stack([counts[..., c, c] for c in range(3)], -1)
    given, actual = counts[..., :3].sum(-2), counts.sum(-1)
    gap = hit[..., ENTRY] / np.maximum(given[..., ENTRY], 1) - actual[..., ENTRY] / actual.sum(-1)
    return (2 * hit / np.maximum(given + actual, 1)).mean(-1), gap


def block_weights(days, draws, rng, block=BLOCK):
    """Berapa kali tiap hari terambil pada tiap bootstrap."""
    starts = rng.integers(0, days, (draws, -(-days // block)))
    index = ((starts[..., None] + np.arange(block)) % days).reshape(draws, -1)[:, :days]
    return np.stack([np.bincount(i, minlength=days) for i in index]).astype(float)


def main():
    registry = pd.read_csv(REGISTRY)
    registry = registry[(registry.hyperparameters == "denoised") & (registry.fold == "fold1") & ((registry.train_labels == "denoised") | (registry.model == "stgat_raw_labels")) & ~registry.model.isin(["class_prior", "lightgbm_shuffled_labels"])]
    rng = np.random.default_rng(0)
    weights, point, boot = None, {}, {}
    for model, runs in registry.groupby("model", sort=False):
        full, selective = [], []
        for run_id in runs.run_id:
            folder = RESULTS / "runs" / run_id
            q = pd.read_parquet(folder / "preds_val.parquet")
            p, y, day = q[["p_lower", "p_vertical", "p_upper"]].to_numpy(), q.y_raw.to_numpy() + 1, pd.factorize(q.date, sort=True)[0]
            full.append(daily_counts(p, y, day, 0.0))
            selective.append(daily_counts(p, y, day, json.loads((folder / "metrics.json").read_text())["tau"]))
        if weights is None:
            weights = block_weights(len(full[0]), DRAWS, rng)
        seeds = rng.integers(0, len(full), (DRAWS, len(full)))
        for rule, counts in (("macro_f1", full), ("entry_gap", full), ("entry_gap_coverage20", selective)):
            part = 0 if rule == "macro_f1" else 1
            counts = np.stack(counts)
            point[model, rule] = scores(counts.sum(1))[part].mean()
            drawn = scores(np.einsum("bd,sdyc->bsyc", weights, counts))[part]
            boot[model, rule] = np.take_along_axis(drawn, seeds, 1).mean(1)
    rows = []
    for (model, rule), value in point.items():
        low, high = np.percentile(boot[model, rule], [2.5, 97.5])
        difference = boot[REFERENCE, rule] - boot[model, rule]
        dlow, dhigh = (np.nan, np.nan) if model == REFERENCE else np.percentile(difference, [2.5, 97.5])
        rows.append(dict(model=model, metric=rule, value=value, ci_low=low, ci_high=high,
                         stgat_minus_model=point[REFERENCE, rule] - value, diff_ci_low=dlow, diff_ci_high=dhigh))
    out = pd.DataFrame(rows).sort_values("metric", kind="stable")
    out.to_csv(RESULTS / "tuned_validation_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
