"""Skor yang sama dinilai terhadap target raw, denoised dan lag_corrected (D46) -> results/denoised_target_inflation*.csv.

python -m analysis.denoised_target_inflation
Prediksi validasi yang tersimpan (ensemble 5 seed). Target denoised hari validasi fold1 dari denoiser fold 2, inner1 dari denoiser fold 1;
hanya untuk menilai. Hanya sampel yang punya ketiga label. Desain dan hipotesis: configs/post_test_analyses.yaml.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from preprocess.config import OUT
from training.run_experiments import REGISTRY, RESULTS
from training.selective_metrics import ENTRY, best_of_day, daily_ic, metrics

MODELS = ["lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master", "stgat"]
SETS = {"A_extended": ("extended", None, ["raw", "lag_corrected"]), "B_basic": ("basic", "denoised", ["raw", "denoised", "lag_corrected"])}
TARGET_SOURCE = {"fold1": "fold2", "inner1": "fold1"}
TARGETS = ["raw", "denoised", "lag_corrected"]


def runs():
    """Run per kelompok; stgat_raw_labels = ST-GAT dengan label latih raw di set B fold1."""
    table = pd.read_csv(REGISTRY).query("fold in ('fold1', 'inner1')").replace({"model": {"stgat_raw_labels": "stgat"}})
    for name, (features, hyperparameters, labels) in SETS.items():
        for label in labels:
            chosen = table[(table.feature_set == features) & (table.train_labels == label) & table.model.isin(MODELS)
                           & (table.hyperparameters == (hyperparameters or label))].drop_duplicates(["model", "fold", "seed"], keep="last")
            for (model, window), group in chosen.groupby(["model", "fold"]):
                assert len(group) == 5, (name, label, model, window)
                yield name, label, model, window, group.run_id


def targets(window, dates, tickers):
    """Kelas 0/1/2 untuk tiap target pada baris prediksi; NaN bila label tidak ada."""
    f = np.load(OUT / "features.npz")
    row, column = pd.Index(f["dates"]).get_indexer(dates), pd.Index(f["tickers"]).get_indexer(tickers)
    assert (row >= 0).all() and (column >= 0).all()
    files = dict(raw=OUT / "labels_raw.npz", **{t: OUT / f"labels_{t}_{TARGET_SOURCE[window]}.npz" for t in TARGETS[1:]})
    return {t: np.load(path)["y"][row, column] + 1 for t, path in files.items()}


def score(p, y, day):
    best = best_of_day(p, day, 0.1) == ENTRY
    return dict(ic=daily_ic(p, y, day).mean(), top10_precision=(y[best] == ENTRY).mean(), macro_f1=metrics(p, y)["macro_f1"])


def sign_test(differences, alternative="greater"):
    wins = int((np.asarray(differences) > 0).sum())
    return dict(positive=wins, pairs=len(differences), p=binomtest(wins, len(differences), alternative=alternative).pvalue)


def main():
    rows, cache = [], {}
    for name, label, model, window, run_ids in runs():
        tables = [pd.read_parquet(RESULTS / "runs" / i / "preds_val.parquet") for i in run_ids]
        p = np.mean([t[["p_lower", "p_vertical", "p_upper"]].to_numpy() for t in tables], 0)
        key = (window, tuple(tables[0].date), tuple(tables[0].ticker))
        cache.setdefault(key, targets(window, tables[0].date, tables[0].ticker))
        y = cache[key]
        assert np.array_equal(y["raw"], tables[0].y_raw.to_numpy() + 1, equal_nan=True)
        keep = np.all([np.isfinite(v) for v in y.values()], 0)
        day = pd.factorize(tables[0].date[keep], sort=True)[0]
        for target in TARGETS:
            rows.append(dict(set=name, train_labels=label, model=model, window=window, target=target, n=int(keep.sum()),
                             **score(p[keep], y[target][keep].astype(int), day)))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "denoised_target_inflation.csv", index=False, lineterminator="\n", float_format="%.6f")
    ic = table[table.set == "B_basic"].pivot_table(index=["model", "window"], columns=["train_labels", "target"], values="ic")
    inflation = {lab: ic[(lab, lab)] - ic[(lab, "raw")] for lab in ("denoised", "lag_corrected")}
    tests = pd.DataFrame([
        dict(hypothesis="H46a", **sign_test(inflation["denoised"])),
        dict(hypothesis="H46b", **sign_test((ic[("denoised", "denoised")] - ic[("raw", "denoised")]) - (ic[("denoised", "raw")] - ic[("raw", "raw")]))),
        dict(hypothesis="H46c", **sign_test(inflation["denoised"] - inflation["lag_corrected"])),
    ])
    tests.to_csv(RESULTS / "denoised_target_inflation_tests.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.groupby(["set", "train_labels", "target"], sort=False)[["ic", "top10_precision", "macro_f1"]].mean().round(4).to_string())
    print(pd.DataFrame(inflation).round(4).to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
