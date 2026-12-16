"""Skor validasi dengan hari validasi berupa blok berurutan (D43) dan ulangan di inner1 (D44) -> results/validation_block_comparison.csv.

python -m training.validation_block_comparison
Run yang sudah ada di registry dilewati, jadi perintah yang sama melanjutkan proses yang terhenti.
Pembanding: split kronologis dan random_days dari D41 di fold1; run inner1 biasa sebagai split kronologis inner1.
Hanya hari pengembangan; periode test tidak dimuat. Desain: configs/post_test_analyses.yaml.
"""
import argparse
import copy

import numpy as np
import pandas as pd

from training.run_experiments import REGISTRY, RESULTS, load_data, model_config, run
from training.split_leakage_comparison import MEASURES, reshuffle

MODELS = ["lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master"]
PLAN = {"fold1": (["blocks5", "blocks10", "blocks21", "blocks53", "blocks53_purge10"], 5), "inner1": (["random_days", "blocks53_purge10"], 3)}
REUSED = {"fold1": ["chronological_purged", "random_days"], "inner1": ["chronological_purged"]}
HORIZON = 10


def splits(window, kinds, seeds):
    """(protokol, seed, dataset) untuk tiap pembagian; sampelnya sama untuk semua model dengan label raw."""
    base = load_data("lightgbm", model_config("lightgbm", "raw"), window, "raw")
    for kind in kinds:
        for seed in range(seeds):
            yield kind, seed, base if kind == "chronological_purged" else reshuffle(copy.copy(base), kind, seed)


def nearest_training_label(data):
    """Tiap sampel validasi: jarak hari ke sampel latih terdekat dari saham yang sama dan label raw-nya (-1/0/+1).

    Jarak sama: yang lebih awal. Saham tanpa sampel latih: jarak tak hingga dan label 0.
    """
    (rt, ct, yt), (rv, cv, _) = data.samples("train"), data.samples("val")
    distance, label = np.full(len(rv), np.inf), np.zeros(len(rv))
    for stock in np.unique(cv):
        here, mine = cv == stock, ct == stock
        if not mine.any():
            continue
        order = np.argsort(rt[mine], kind="stable")
        days, labels = rt[mine][order], yt[mine][order] - 1
        i = np.searchsorted(days, rv[here])
        before = np.where(i > 0, rv[here] - days[np.maximum(i - 1, 0)], np.inf)
        after = np.where(i < len(days), days[np.minimum(i, len(days) - 1)] - rv[here], np.inf)
        distance[here] = np.minimum(before, after)
        label[here] = labels[np.where(before <= after, np.maximum(i - 1, 0), np.minimum(i, len(days) - 1))]
    return distance, label


def registry_runs():
    """Run terakhir per window, protokol, model dan seed; run window biasa (tanpa akhiran) = split kronologis."""
    runs = pd.read_csv(REGISTRY).query("train_labels == 'raw' and hyperparameters == 'raw' and feature_set == 'extended'")
    parts = runs.fold.str.partition("_")
    runs = runs.assign(window=parts[0], protocol=parts[2].replace("", "chronological_purged"))
    runs = runs[runs.model.isin(MODELS) & runs.window.isin(list(PLAN))]
    return runs.drop_duplicates(["window", "protocol", "model", "seed"], keep="last")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    a = ap.parse_args()
    done = set(registry_runs()[["window", "protocol", "model", "seed"]].itertuples(index=False, name=None))
    for window, (kinds, seeds) in PLAN.items():
        for name in a.models:
            config = model_config(name, "raw")
            for kind in kinds:
                for seed in range(seeds):
                    if (window, kind, name, seed) not in done:
                        data = reshuffle(load_data(name, config, window, "raw"), kind, seed)
                        row = run(name, seed, data, config, "raw", f"{window}_{kind}", "raw")
                        print({k: row[k] for k in ("model", "fold", "seed", "seconds", "epochs", *MEASURES)}, flush=True)
    summarize()


def summarize():
    runs, rows = registry_runs(), []
    for window, (kinds, seeds) in PLAN.items():
        exposure = pd.DataFrame([dict(protocol=kind, exposure=np.clip(1 - nearest_training_label(data)[0] / HORIZON, 0, None).mean())
                                 for kind, _, data in splits(window, REUSED[window] + kinds, seeds)]).groupby("protocol").exposure.mean()
        for (kind, model), group in runs[(runs.window == window) & (runs.seed < seeds)].groupby(["protocol", "model"]):
            if kind in exposure:
                rows.append(dict(window=window, protocol=kind, model=model, seeds=len(group), exposure=exposure[kind],
                                 **{f"{m}_{s}": getattr(group[m], s)() for m in MEASURES for s in ("mean", "std")}))
    table = pd.DataFrame(rows)
    base = table[table.protocol == "chronological_purged"].set_index(["window", "model"])
    for m in MEASURES:
        table[f"{m}_minus_chronological"] = table[f"{m}_mean"].to_numpy() - base[f"{m}_mean"].reindex(pd.MultiIndex.from_frame(table[["window", "model"]])).to_numpy()
    table.to_csv(RESULTS / "validation_block_comparison.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.pivot_table(index=["window", "protocol", "exposure"], columns="model", values="ic_mean").round(3).to_string())
    incomplete = table[table.seeds < table.window.map({w: s for w, (_, s) in PLAN.items()})]
    if len(incomplete):
        print("belum lengkap:", incomplete[["window", "protocol", "model", "seeds"]].to_string(index=False))


if __name__ == "__main__":
    main()
