"""Skor validasi di bawah split kronologis ber-purge, hari acak, dan baris acak (D41) -> results/split_leakage_comparison.csv.

python -m training.split_leakage_comparison --seeds 5
Run yang sudah ada di registry dilewati, jadi perintah yang sama melanjutkan proses yang terhenti. --restart menjalankan semuanya lagi;
run lama tetap tercatat, dan ringkasan dari registry memakai run terakhir per model, pembagian dan seed.
Hanya hari pengembangan fold 1; periode test tidak dimuat. Ketiga split memakai sampel, label raw, scaler dan hyperparameter yang sama.
"""
import argparse

import numpy as np
import pandas as pd

from training.run_experiments import REGISTRY, RESULTS, load_data, model_config, run

MODELS = ["lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master", "stgat"]
SPLITS = ["chronological_purged", "random_days", "random_rows"]
MEASURES = ["ic", "daily_best_entry_precision", "accuracy", "macro_f1"]


def block_positions(n, total, length, rng):
    """`total` posisi dari 0..n-1 dalam blok berurutan sepanjang `length` (blok terakhir boleh lebih pendek), diletakkan acak tanpa tumpang-tindih."""
    sizes = [length] * (-(-total // length) - 1)
    sizes.append(total - sum(sizes))
    free = np.sort(rng.choice(n - total + len(sizes), len(sizes), replace=False)) - np.arange(len(sizes))  # hari bebas sebelum tiap blok
    starts = free + np.concatenate([[0], np.cumsum(sizes)[:-1]])
    return np.concatenate([s + np.arange(z) for s, z in zip(starts, sizes)])


def distance_to(days, targets):
    """Jarak hari bursa dari tiap hari ke hari terdekat di `targets` (terurut)."""
    i = np.searchsorted(targets, days)
    return np.minimum(np.abs(days - targets[np.maximum(i - 1, 0)]), np.abs(targets[np.minimum(i, len(targets) - 1)] - days))


def reshuffle(data, kind, seed):
    """Bagi ulang sampel train + val secara acak; ukuran validasi (hari atau baris) sama dengan split kronologis.

    blocksL (D43): hari validasi dalam blok L hari berurutan; blocksL_purgeG juga membuang hari latih yang berjarak G hari atau kurang dari validasi.
    """
    parts = [data.samples(s) for s in ("train", "val")]
    r, c, y = (np.concatenate(a) for a in zip(*parts))
    rng, n_val = np.random.default_rng(seed), len(parts[1][0])
    pool = np.concatenate([data.days("train"), data.days("val")])
    if kind == "random_days":
        in_val = np.isin(r, rng.choice(pool, len(data.days("val")), replace=False))
        in_train = ~in_val
    elif kind.startswith("blocks"):
        length, _, gap = kind.removeprefix("blocks").partition("_purge")
        chosen_days = np.sort(pool[block_positions(len(pool), len(data.days("val")), int(length), rng)])
        in_val = np.isin(r, chosen_days)
        in_train = ~in_val & (distance_to(r, chosen_days) > int(gap or 0))
    else:
        in_val = np.zeros(len(r), bool)
        in_val[rng.choice(len(r), n_val, replace=False)] = True
        in_train = ~in_val
    order = np.lexsort((c, r))
    r, c, y, in_val, in_train = r[order], c[order], y[order], in_val[order], in_train[order]
    chosen = dict(train=in_train, val=in_val)
    span = np.arange(r.min(), r.max() + 1)
    # train: hanya hari yang punya sampel latih (batch kosong membuat loss NaN); val: rentang utuh karena predict mengindeks grid dari hari pertama
    days = dict(train=np.unique(r[in_train]), val=span)
    data.samples = lambda split: (r[chosen[split]], c[chosen[split]], y[chosen[split]])
    data.days = lambda split: days[split]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--restart", action="store_true", help="jalankan ulang walau sudah ada di registry")
    a = ap.parse_args()
    for name in a.models:
        config = model_config(name, "raw")
        for kind in SPLITS:
            for seed in range(a.seeds):
                if not a.restart and (name, kind, seed) in finished():
                    continue
                data = load_data(name, config, "fold1", "raw")
                if kind != "chronological_purged":
                    data = reshuffle(data, kind, seed)
                row = run(name, seed, data, config, "raw", f"fold1_{kind}", "raw")
                print({k: row[k] for k in ("model", "fold", "seed", "n", *MEASURES)}, flush=True)
    summarize(a.seeds)


def registry_runs():
    """Run D41 terakhir per model, pembagian dan seed (run dari percobaan yang terhenti tetap tercatat di registry)."""
    runs = pd.read_csv(REGISTRY).query("fold.str.startswith('fold1_') and train_labels == 'raw' and hyperparameters == 'raw'", engine="python")
    return runs.assign(protocol=runs.fold.str.removeprefix("fold1_")).drop_duplicates(["model", "protocol", "seed"], keep="last")


def finished():
    return set(registry_runs()[["model", "protocol", "seed"]].itertuples(index=False, name=None))


def summarize(seeds):
    runs = registry_runs().query("seed < @seeds")
    complete = runs.groupby("model").size() == len(SPLITS) * seeds
    runs = runs[runs.model.isin(complete[complete].index)]
    table = runs.groupby(["model", "protocol"])[MEASURES].agg(["mean", "std"]).reindex(pd.MultiIndex.from_product([[m for m in MODELS if m in set(runs.model)], SPLITS]))
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    base = table.xs("chronological_purged", level=1)
    for m in MEASURES:
        table[f"{m}_minus_chronological"] = table[f"{m}_mean"] - base[f"{m}_mean"].reindex(table.index, level=0).to_numpy()
    table.rename_axis(["model", "protocol"]).reset_index().to_csv(RESULTS / "split_leakage_comparison.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.round(4).to_string())
    missing = sorted(set(MODELS) - set(complete[complete].index))
    if missing:
        print("belum lengkap:", missing)

if __name__ == "__main__":
    main()
