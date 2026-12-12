"""Latih model akhir di semua fold walk-forward dan simpan prediksi test: python -m evaluation.train_final_models.

Metrik test tidak dihitung atau dicetak di sini. Perintah yang sama melanjutkan bila terpotong.
"""
import hashlib
import itertools

import pandas as pd
import yaml

from preprocess.config import ROOT
from training.run_experiments import RESULTS, git_state, load_data, model_config, run

FINAL = ROOT / "configs/FINAL.yaml"
RUNS = RESULTS / "FINAL_RUNS.csv"
GROUP = ["model", "train_labels", "hyperparameters"]


def frozen_plan():
    """Isi FINAL.yaml, setelah dipastikan semua kode dan config sudah di-commit dan config tidak berubah sejak dibekukan."""
    plan = yaml.safe_load(FINAL.read_text(encoding="utf8"))
    assert " " not in git_state(), "commit dulu configs/FINAL.yaml dan kode"
    for path, digest in plan["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"{path} berubah setelah dibekukan"
    return plan


def groups(plan):
    """(model, label latih, asal hyperparameter)"""
    return [(model, part["labels"], part["hyperparameters"]) for part in plan["runs"] for model in part["models"]]


def main():
    plan = frozen_plan()
    done = set(pd.read_csv(RUNS)[[*GROUP, "fold", "seed"]].itertuples(index=False, name=None)) if RUNS.exists() else set()
    for (name, labels, hyperparameters), fold in itertools.product(groups(plan), plan["folds"]):
        seeds = [seed for seed in range(plan["seeds"]) if (name, labels, hyperparameters, fold, seed) not in done]
        if not seeds:
            continue
        config = model_config(name, hyperparameters)
        data, test = (load_data(name, config, fold, labels, splits) for splits in (("train", "val"), ("test",)))
        for seed in seeds:
            row = run(name, seed, data, config, hyperparameters, fold, labels, test, RUNS)
            print(row["run_id"], row["seconds"], "detik", row["epochs"], "epoch", flush=True)


if __name__ == "__main__":
    main()
