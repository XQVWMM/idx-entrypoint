"""Optuna TPE dengan jumlah percobaan sama untuk tiap model: python -m training.tune_hyperparameters --models all.

Skor = rata-rata macro-F1 tanpa abstain pada dua fold dalam (validasi inner1 dan fold 1), label raw, tanpa pruning.
Semua percobaan ditulis ke results/tuning/<model>_trials.csv; nilai terbaik ke configs/tuned_models.yaml.
"""
import argparse
import functools
import time

import optuna
import torch
import yaml
from optuna.trial import TrialState

from training.run_experiments import CONFIG, RESULTS, TUNED, load_data, train_and_predict, with_parameters
from training.selective_metrics import metrics, calibrated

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


def objective(trial, name):
    config = with_parameters(CONFIG, suggest(trial, name))
    scores = []
    for fold in INNER_FOLDS:
        data = cached_data(name, config["lookback"], config["model"]["neighbors"], fold)
        logits, log = train_and_predict(name, 0, data, config)
        m = metrics(calibrated(logits, 1.0), data.samples("val")[2])
        scores.append(m["macro_f1"])
        for k in ("macro_f1", "entry_precision", "auc_ovr"):
            trial.set_user_attr(f"{fold}_{k}", m[k])
        trial.set_user_attr(f"{fold}_epochs", len(log))
    return sum(scores) / len(scores)


@functools.lru_cache(maxsize=6)
def cached_data(name, lookback, neighbors, fold):
    return load_data(name, dict(lookback=lookback, model=dict(neighbors=neighbors)), fold)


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
    ap.add_argument("--trials", type=int, default=CONFIG["tuning"]["trials"])
    a = ap.parse_args()
    folder = RESULTS / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for name in MODELS if "all" in a.models else a.models:
        started = time.time()
        study, done = open_study(name, folder)
        study.optimize(lambda t: objective(t, name), n_trials=max(a.trials - done, 0), catch=(RuntimeError,))
        study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs")).to_csv(folder / f"{name}_trials.csv", index=False, float_format="%.6g", lineterminator="\n")
        tuned = yaml.safe_load(TUNED.read_text(encoding="utf8")) if TUNED.exists() else {}
        tuned[name] = study.best_params
        TUNED.write_text(yaml.safe_dump(tuned), encoding="utf8", newline="\n")
        cached_data.cache_clear()
        torch.cuda.empty_cache()
        print(name, f"{len(study.trials)} percobaan, {(time.time() - started) / 60:.1f} menit, terbaik {study.best_value:.4f}", study.best_params, flush=True)


if __name__ == "__main__":
    main()
