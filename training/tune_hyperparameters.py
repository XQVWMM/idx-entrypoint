"""Tuning tiap model untuk tiap label latih: python -m training.tune_hyperparameters --models all --labels raw lag_corrected.

Skor = rata-rata korelasi peringkat harian antara harapan label dan label raw (IC) di dua fold dalam (validasi inner1 dan fold 1).
1. Optuna TPE, jumlah percobaan sama untuk tiap model, satu seed, tanpa pruning -> results/tuning/<label>/<model>_trials.csv.
2. Kandidat teratas dilatih lagi dengan seed baru -> <model>_finalists.csv. Rata-rata tertinggi masuk configs/tuned_models.yaml.
Model yang sudah punya berkas finalis dilewati, jadi perintah yang sama dipakai untuk melanjutkan.
"""
import argparse
import functools
import itertools
import time

import optuna
import pandas as pd
import torch
import yaml
from optuna.trial import TrialState

from training.run_experiments import CONFIG, RESULTS, TUNED, load_data, train, with_parameters
from training.selective_metrics import best_of_day, calibrated, daily_ic, metrics

INNER_FOLDS = ("inner1", "fold1")
MODELS = ("lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master", "stgat")
USES = dict(lstm={"blocks"}, transformer={"blocks", "heads"}, tft={"heads"}, gat_lstm={"blocks", "heads", "neighbors"}, master={"heads"}, stgat={"blocks", "heads", "neighbors"})


def suggest(trial, name):
    if name == "lightgbm":
        return {"lightgbm.learning_rate": trial.suggest_float("lightgbm.learning_rate", 0.005, 0.1, log=True),
                "lightgbm.num_leaves": trial.suggest_int("lightgbm.num_leaves", 4, 64, log=True),
                "lightgbm.min_child_samples": trial.suggest_int("lightgbm.min_child_samples", 50, 1000, log=True),
                "lightgbm.subsample": trial.suggest_float("lightgbm.subsample", 0.4, 1.0),
                "lightgbm.colsample_bytree": trial.suggest_float("lightgbm.colsample_bytree", 0.3, 1.0)}
    chosen = {"lookback": trial.suggest_categorical("lookback", [10, 20, 40]),
              "loss.gamma": trial.suggest_categorical("loss.gamma", [0.0, 1.0, 2.0]),
              "optimizer.lr": trial.suggest_float("optimizer.lr", 3e-5, 3e-3, log=True),
              "optimizer.weight_decay": trial.suggest_float("optimizer.weight_decay", 1e-5, 1e-1, log=True),
              "model.hidden": trial.suggest_categorical("model.hidden", [16, 32, 64]),
              "model.dropout": trial.suggest_float("model.dropout", 0.1, 0.5)}
    for key, options in dict(blocks=[1, 2, 3], heads=[2, 4], neighbors=[3, 5, 10]).items():
        if key in USES[name]:
            chosen[f"model.{key}"] = trial.suggest_categorical(f"model.{key}", options)
    return chosen


def evaluate(name, labels, chosen, seed):
    """Metrik validasi dan jumlah epoch di tiap fold dalam."""
    config, result = with_parameters(CONFIG, chosen), {}
    for fold in INNER_FOLDS:
        data = cached_data(name, labels, config["lookback"], config["model"]["neighbors"], fold)
        predictor, log = train(name, seed, data, config)
        p, (day, _, y) = calibrated(predictor(data, "val"), 1.0), data.samples("val")
        best = best_of_day(p, day, config["selective"]["daily_share"])
        m = metrics(p, y) | dict(ic=daily_ic(p, y, day).mean(), daily_best=metrics(p, y, pred=best)["entry_precision"], epochs=len(log))
        result.update({f"{fold}_{k}": m[k] for k in ("ic", "daily_best", "macro_f1", "auc_ovr", "epochs")})
    return result


def score(result):
    return sum(result[f"{fold}_ic"] for fold in INNER_FOLDS) / len(INNER_FOLDS)


def objective(trial, name, labels):
    result = evaluate(name, labels, suggest(trial, name), seed=0)
    for key, value in result.items():
        trial.set_user_attr(key, value)
    return score(result)


@functools.lru_cache(maxsize=6)
def cached_data(name, labels, lookback, neighbors, fold):
    return load_data(name, dict(lookback=lookback, model=dict(neighbors=neighbors)), fold, labels)


def run_finalists(study, name, labels):
    """Skor kandidat teratas pada seed yang belum dipakai, agar pilihan tidak ditentukan keberuntungan satu seed."""
    top = sorted(study.get_trials(states=(TrialState.COMPLETE,)), key=lambda t: t.value, reverse=True)[:CONFIG["tuning"]["finalists"]]
    rows = []
    for t in top:
        for seed in CONFIG["tuning"]["finalist_seeds"]:
            result = evaluate(name, labels, t.params, seed)
            rows.append(dict(trial=t.number, trial_score=t.value, seed=seed, score=score(result), **result))
    return pd.DataFrame(rows)


def open_study(name, folder):
    """Studi baru atau lanjutan, dan jumlah percobaan selesai; percobaan yang terpotong ditandai gagal dan diulang."""
    storage = f"sqlite:///{(folder / name).as_posix()}.db"
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True, direction="maximize")
    # Seed berbeda saat melanjutkan agar sampler tidak mengulang titik acak yang sama.
    study.sampler = optuna.samplers.TPESampler(seed=len(study.trials))
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
    return study, len(study.get_trials(states=(TrialState.COMPLETE,)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"], choices=["all", *MODELS])
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--trials", type=int, default=CONFIG["tuning"]["trials"])
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for labels, name in itertools.product(a.labels, MODELS if "all" in a.models else a.models):
        folder = RESULTS / "tuning" / labels
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / f"{name}_finalists.csv").exists():
            continue
        started = time.time()
        study, done = open_study(name, folder)
        study.optimize(lambda t: objective(t, name, labels), n_trials=max(a.trials - done, 0), catch=(RuntimeError,))
        study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs")).to_csv(folder / f"{name}_trials.csv", index=False, float_format="%.6g", lineterminator="\n")
        table = run_finalists(study, name, labels)
        mean = table.groupby("trial").score.mean()
        best = study.trials[int(mean.idxmax())].params
        tuned = yaml.safe_load(TUNED.read_text(encoding="utf8"))
        tuned.setdefault(labels, {})[name] = best
        TUNED.write_text(yaml.safe_dump(tuned), encoding="utf8", newline="\n")
        table.to_csv(folder / f"{name}_finalists.csv", index=False, float_format="%.6g", lineterminator="\n")
        cached_data.cache_clear()
        torch.cuda.empty_cache()
        print(labels, name, f"{len(study.trials)} percobaan, {(time.time() - started) / 60:.1f} menit, skor satu seed {study.best_value:.4f}, finalis terpilih {mean.max():.4f}", best, flush=True)


if __name__ == "__main__":
    main()
