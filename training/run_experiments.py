"""Latih model dan nilai di validasi fold pengembangan.

python -m training.run_experiments --models stgat lstm --seeds 5 --folds fold1 inner1 --labels raw --hyperparameters raw
Hanya fold 1 dan inner1 yang dipakai: validasi fold berikutnya beririsan dengan periode test fold sebelumnya.
"""
import argparse
import datetime
import functools
import itertools
import json
import os
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import pandas as pd
import torch
import yaml

from models.baseline_models import BASELINES
from models.simple_baselines import SIMPLE
from models.stgat_model import DATA_VARIANT, STGAT
from preprocess.config import ROOT
from training.fold_dataset import FoldDataset
from training.selective_metrics import best_of_day, calibrated, choose_tau, daily_ic, fit_temperature, metrics
from training.train_neural_model import fit, predict, set_seed

RESULTS = ROOT / "results"
REGISTRY = RESULTS / "RESULTS_REGISTRY.csv"
CONFIG = yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf8"))
TUNED = ROOT / "configs/tuned_models.yaml"
NEURAL = {**BASELINES, **STGAT}
UNTUNED = {"class_prior", "random_guess", "lightgbm_shuffled_labels"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def with_parameters(config, chosen):
    """Salinan config dengan nilai `chosen` ("bagian.nama" atau "nama") diganti."""
    config = json.loads(json.dumps(config))
    for key, value in chosen.items():
        *section, name = key.split(".")
        target = config[section[0]] if section else config
        assert name in target, key
        target[name] = value
    return config


def model_config(name, hyperparameters):
    """`hyperparameters`: "default", atau label latih yang dipakai saat tuning.

    Ablation ST-GAT memakai hyperparameter model penuh, sehingga hanya satu komponen yang berbeda.
    """
    if hyperparameters == "default" or name in UNTUNED:
        return CONFIG
    chosen = yaml.safe_load(TUNED.read_text(encoding="utf8"))[hyperparameters]
    return with_parameters(CONFIG, chosen["stgat" if name in STGAT else name])


def load_data(name, config, fold, train_labels="denoised", splits=("train", "val")):
    return FoldDataset(fold, config["lookback"], config["model"]["neighbors"], DEVICE, splits=splits, **{"train_labels": train_labels, **DATA_VARIANT.get(name, {})})


def train(name, seed, data, config):
    """Fungsi (data, split) -> logit, dan log per epoch."""
    set_seed(seed)
    if name in SIMPLE:
        return SIMPLE[name](data, config, seed), []
    model = NEURAL[name](data.x.shape[-1], config["model"]).to(data.device)
    log = fit(model, data, config, seed)
    return functools.partial(predict, model), log


def git_state():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD") + (" (ada perubahan yang belum di-commit)" if run("status", "--porcelain", "--", "configs", "evaluation", "models", "preprocess", "training") else "")


def save_predictions(path, data, split, p):
    r, c, y = data.samples(split)
    pd.DataFrame(dict(date=data.dates[r], ticker=data.tickers[c], y_raw=pd.Series(y - 1).where(y >= 0), p_lower=p[:, 0], p_vertical=p[:, 1], p_upper=p[:, 2])).to_parquet(path, index=False)


def run(name, seed, data, config, hyperparameters, fold, train_labels, test=None, registry=REGISTRY):
    """Latih, nilai di validasi, simpan. `test`: dataset test; prediksinya hanya disimpan, tidak dinilai di sini."""
    started = time.time()
    predictor, log = train(name, seed, data, config)
    logits, (day, _, y) = predictor(data, "val"), data.samples("val")
    temperature = fit_temperature(logits, y) if name not in ("class_prior", "random_guess") else 1.0
    p = calibrated(logits, temperature)
    tau = choose_tau(p, config["selective"]["target_coverage"])
    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{name}_{fold}_{train_labels}_seed{seed}"
    folder = RESULTS / "runs" / run_id
    folder.mkdir(parents=True)
    result = dict(split="val", temperature=temperature, tau=tau, ic=float(daily_ic(p, y, day).mean()), no_abstention=metrics(p, y), selective=metrics(p, y, tau),
                  daily_best=metrics(p, y, pred=best_of_day(p, day, config["selective"]["daily_share"])))
    save_predictions(folder / "preds_val.parquet", data, "val", p)
    if test is not None:
        save_predictions(folder / "preds_test.parquet", test, "test", calibrated(predictor(test, "test"), temperature))
    (folder / "metrics.json").write_text(json.dumps(result, indent=1), newline="\n")
    (folder / "config.yaml").write_text(yaml.safe_dump(dict(model_name=name, seed=seed, hyperparameters=hyperparameters, fold=fold, train_labels=train_labels, feature_set=data.feature_set, **config), sort_keys=False), newline="\n")
    (folder / "git_commit.txt").write_text(git_state() + "\n", newline="\n")
    pd.DataFrame(log, columns=["epoch", "train_loss", "val_loss"]).to_csv(folder / "train_log.csv", index=False, lineterminator="\n")
    row = dict(run_id=run_id, model=name, fold=fold, seed=seed, split="val", seconds=round(time.time() - started, 1),
               epochs=len(log), temperature=temperature, tau=tau, **result["no_abstention"],
               **{f"selective_{k}": result["selective"][k] for k in ("coverage", "macro_f1", "entry_precision", "entry_signals", "false_entry_rate")}, hyperparameters=hyperparameters, train_labels=train_labels,
               ic=result["ic"], **{f"daily_best_{k}": result["daily_best"][k] for k in ("entry_precision", "entry_signals", "false_entry_rate")}, feature_set=data.feature_set)
    pd.DataFrame([row]).to_csv(registry, mode="a", header=not registry.exists(), index=False, lineterminator="\n", float_format="%.6f")
    return row


def main():
    every = [*SIMPLE, *NEURAL]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"], choices=["all", *every])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--hyperparameters", default="default", help="default, atau label latih di configs/tuned_models.yaml")
    ap.add_argument("--folds", nargs="+", default=[f"fold{CONFIG['development_fold']}"], choices=["fold1", "inner1"])
    ap.add_argument("--labels", nargs="+", default=["denoised"])
    a = ap.parse_args()
    rows = []
    for name in every if "all" in a.models else a.models:
        config = model_config(name, a.hyperparameters)
        for fold, labels in itertools.product(a.folds, a.labels):
            data = load_data(name, config, fold, labels)
            labels = DATA_VARIANT.get(name, {}).get("train_labels", labels)
            for seed in range(a.seeds):
                rows.append(run(name, seed, data, config, a.hyperparameters, fold, labels))
                print({k: rows[-1][k] for k in ("model", "fold", "train_labels", "seed", "seconds", "epochs", "macro_f1", "ic", "daily_best_entry_precision")}, flush=True)
    table = pd.DataFrame(rows).groupby(["model", "fold", "train_labels"], sort=False)[["macro_f1", "entry_precision", "entry_pr_auc", "auc_ovr", "mse", "selective_entry_precision", "ic", "daily_best_entry_precision"]].agg(["mean", "std"])
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
