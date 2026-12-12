"""Latih baseline dan nilai di validasi fold pengembangan: python -m training.run_baselines --models all --seeds 5.

Hanya fold 1 yang dipakai: validasi fold berikutnya beririsan dengan periode test fold sebelumnya.
"""
import argparse
import datetime
import json
import os
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
import yaml

from models.baseline_models import BASELINES
from models.simple_baselines import SIMPLE
from preprocess.config import ROOT
from training.fold_dataset import FoldDataset
from training.selective_metrics import calibrated, choose_tau, fit_temperature, metrics
from training.train_neural_model import fit, predict, set_seed

RESULTS = ROOT / "results"
REGISTRY = RESULTS / "RESULTS_REGISTRY.csv"
CONFIG = yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf8"))


def git_state():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD") + (" (ada perubahan yang belum di-commit)" if run("status", "--porcelain", "--", "configs", "models", "preprocess", "training") else "")


def run(name, seed, data, config):
    started = time.time()
    set_seed(seed)
    if name in SIMPLE:
        logits, log = SIMPLE[name](data, config, seed), []
    else:
        model = BASELINES[name](data.x.shape[-1], config["model"]).to(data.device)
        log = fit(model, data, config, seed)
        logits = predict(model, data, "val")
    r, c, y = data.samples("val")
    temperature = fit_temperature(logits, y) if name not in ("class_prior", "random_guess") else 1.0
    p = calibrated(logits, temperature)
    tau = choose_tau(p, y, config["selective"]["min_coverage"], config["selective"]["tau_step"])
    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}_{name}_fold{config['development_fold']}_seed{seed}"
    folder = RESULTS / "runs" / run_id
    folder.mkdir(parents=True)
    result = dict(split="val", temperature=temperature, tau=tau, no_abstention=metrics(p, y), selective=metrics(p, y, tau))
    pd.DataFrame(dict(date=data.dates[r], ticker=data.tickers[c], y_raw=y - 1, p_lower=p[:, 0], p_vertical=p[:, 1], p_upper=p[:, 2])).to_parquet(folder / "preds_val.parquet", index=False)
    (folder / "metrics.json").write_text(json.dumps(result, indent=1), newline="\n")
    (folder / "config.yaml").write_text(yaml.safe_dump(dict(model_name=name, seed=seed, **config), sort_keys=False), newline="\n")
    (folder / "git_commit.txt").write_text(git_state() + "\n", newline="\n")
    pd.DataFrame(log, columns=["epoch", "train_loss", "val_loss"]).to_csv(folder / "train_log.csv", index=False, lineterminator="\n")
    row = dict(run_id=run_id, model=name, fold=config["development_fold"], seed=seed, split="val", seconds=round(time.time() - started, 1),
               epochs=len(log), temperature=temperature, tau=tau, **result["no_abstention"],
               **{f"selective_{k}": result["selective"][k] for k in ("coverage", "macro_f1", "entry_precision", "entry_signals", "false_entry_rate")})
    pd.DataFrame([row]).to_csv(REGISTRY, mode="a", header=not REGISTRY.exists(), index=False, lineterminator="\n", float_format="%.6f")
    return row


def main():
    every = [*SIMPLE, *BASELINES]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"], choices=["all", *every])
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = FoldDataset(CONFIG["development_fold"], CONFIG["lookback"], CONFIG["model"]["neighbors"], device)
    rows = []
    for name in every if "all" in a.models else a.models:
        for seed in range(a.seeds):
            rows.append(run(name, seed, data, CONFIG))
            print({k: rows[-1][k] for k in ("model", "seed", "seconds", "epochs", "macro_f1", "entry_precision", "mse")}, flush=True)
    table = pd.DataFrame(rows).groupby("model", sort=False)[["macro_f1", "entry_precision", "entry_recall", "entry_pr_auc", "auc_ovr", "mse", "mae", "tau"]].agg(["mean", "std"])
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
