"""Prediksi yang tersimpan untuk analisis pasca-test: validasi pengembangan dan test, dipetakan ke grid hari x saham.

Test hanya dibaca lewat `test()`, dan hasil analisis test dicatat dengan `log_test_look()` di results/POST_HOC_TEST_LOG.csv.
"""
import datetime
import functools
import hashlib
import subprocess

import numpy as np
import pandas as pd

from evaluation.evaluate_test import load_group
from evaluation.train_final_models import RUNS, frozen_plan
from preprocess.config import OUT, ROOT
from training.run_experiments import REGISTRY, RESULTS
from training.selective_metrics import ENTRY

MODELS = ["lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master", "stgat"]
LABELS = ["raw", "lag_corrected"]
WINDOWS = ["fold1", "inner1"]
PREREGISTRATION = ROOT / "configs/post_test_analyses.yaml"
POST_HOC_LOG = RESULTS / "POST_HOC_TEST_LOG.csv"


@functools.cache
def grid():
    f = np.load(OUT / "features.npz")
    return pd.Index(f["dates"]), pd.Index(f["tickers"])


def positions(rows):
    """Nomor baris dan kolom grid untuk tiap (date, ticker)."""
    dates, tickers = grid()
    row, column = dates.get_indexer(rows.date), tickers.get_indexer(rows.ticker)
    assert (row >= 0).all() and (column >= 0).all()
    return row, column


def as_score(values):
    """Peluang palsu dengan p(+1) - p(-1) = `values`, agar fungsi evaluasi yang sama bisa dipakai."""
    p = np.zeros((len(values), 3))
    p[:, ENTRY] = values
    return p


def dev(model, labels, window):
    """Baris validasi dan peluang [seed, baris, kelas]; fitur extended, hyperparameter hasil tuning dengan label yang sama."""
    runs = pd.read_csv(REGISTRY).query("fold == @window and model == @model and train_labels == @labels and hyperparameters == @labels and feature_set == 'extended'")
    runs = runs.drop_duplicates("seed", keep="last").sort_values("seed")
    assert runs.seed.tolist() == [0, 1, 2, 3, 4], (model, labels, window)
    tables = [pd.read_parquet(RESULTS / "runs" / i / "preds_val.parquet") for i in runs.run_id]
    assert all(t[["date", "ticker"]].equals(tables[0][["date", "ticker"]]) for t in tables)
    return tables[0][["date", "ticker", "y_raw"]], np.stack([t[["p_lower", "p_vertical", "p_upper"]].to_numpy() for t in tables])


@functools.cache
def plan():
    return frozen_plan()


def test(model, labels):
    """Baris test keenam fold (termasuk yang labelnya belum teramati) dan peluang [seed, baris, kelas]."""
    rows, p, _ = load_group(pd.read_csv(RUNS), [model, labels, labels], plan())
    return rows, p


def log_test_look(analysis, table):
    """Satu baris saat analisis test pertama kali dijalankan; menjalankan ulang hanya memastikan angkanya sama."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "analysis", "configs"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    assert not dirty, "commit dulu kode analisis dan pra-registrasi sebelum melihat test"
    digest = hashlib.sha256(table.to_csv(index=False, float_format="%.6f", lineterminator="\n").encode()).hexdigest()
    log = pd.read_csv(POST_HOC_LOG) if POST_HOC_LOG.exists() else pd.DataFrame()
    if len(log) and analysis in set(log.analysis):
        assert log.set_index("analysis").output_sha256[analysis] == digest, f"{analysis}: angka test berbeda dari saat pertama dilihat"
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    row = dict(opened_at=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", analysis=analysis, git_commit=commit,
               preregistration_sha256=hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest(), output_sha256=digest)
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(POST_HOC_LOG, index=False, lineterminator="\n")
