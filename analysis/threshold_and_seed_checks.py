"""Pergeseran ambang antar-fold (D58) dan IC menurut jumlah seed (D59) -> results/threshold_drift.csv, results/seed_count.csv.

python -m analysis.threshold_and_seed_checks           # D59 di pengembangan
python -m analysis.threshold_and_seed_checks --test    # juga D58 dan D59 di test: deskriptif, post-hoc, dicatat di POST_HOC_TEST_LOG.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from analysis.stored_predictions import LABELS, MODELS, WINDOWS, dev, log_test_look, plan, test
from evaluation.evaluate_test import read
from evaluation.train_final_models import GROUP, RUNS
from training.run_experiments import CONFIG, RESULTS
from training.selective_metrics import ENTRY, choose_tau, daily_ic, decide


def seed_curve(rows, p, **keys):
    """IC gabungan k seed untuk semua kombinasi k dari 5 (hanya baris berlabel)."""
    seen = rows.y_raw.notna().to_numpy()
    y, day = rows.y_raw[seen].to_numpy(int) + 1, pd.factorize(rows.date[seen], sort=True)[0]
    out = []
    for k in range(1, len(p) + 1):
        ic = [daily_ic(p[list(c)].mean(0)[seen], y, day).mean() for c in itertools.combinations(range(len(p)), k)]
        out.append(dict(**keys, k=k, combinations=len(ic), ic_mean=np.mean(ic), ic_min=np.min(ic), ic_max=np.max(ic)))
    return out


def threshold_drift(labels="lag_corrected"):
    runs, out = pd.read_csv(RUNS), []
    for model in MODELS:
        for fold in plan()["folds"]:
            chosen = runs[(runs[GROUP] == [model, labels, labels]).all(axis=1) & (runs.fold == fold)].sort_values("seed")
            (val_rows, p_val), (test_rows, p_test) = read(chosen.run_id, "val"), read(chosen.run_id, "test")
            pv, pt = p_val.mean(0), p_test.mean(0)
            tau = choose_tau(pv, CONFIG["selective"]["target_coverage"])
            seen = test_rows.y_raw.notna().to_numpy()
            out.append(dict(model=model, fold=fold, tau=tau, val_base_rate=(val_rows.y_raw == 1).mean(), test_base_rate=(test_rows.y_raw[seen] == 1).mean(),
                            val_mean_p_up=pv[:, ENTRY].mean(), test_mean_p_up=pt[:, ENTRY].mean(),
                            val_coverage=(decide(pv, tau) >= 0).mean(), test_coverage=(decide(pt, tau) >= 0).mean(),
                            val_entry_calls=int((decide(pv, tau) == ENTRY).sum()), test_entry_calls=int((decide(pt, tau) == ENTRY).sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    curve = [r for m in MODELS for lab in LABELS for w in WINDOWS for r in seed_curve(*dev(m, lab, w), period="development", part=w, model=m, train_labels=lab)]
    if a.test:
        drift = threshold_drift()
        seen = pd.DataFrame([r for m in MODELS for lab in LABELS for r in seed_curve(*test(m, lab), period="test", part="all", model=m, train_labels=lab)])
        log_test_look("D58_threshold_drift", drift)
        log_test_look("D59_seed_count", seen)
        drift.to_csv(RESULTS / "threshold_drift.csv", index=False, lineterminator="\n", float_format="%.6f")
        print(drift.groupby("fold")[["val_base_rate", "test_base_rate", "val_mean_p_up", "test_mean_p_up", "val_coverage", "test_coverage", "test_entry_calls"]].mean().round(3).to_string())
        curve += seen.to_dict("records")
    table = pd.DataFrame(curve)
    table.to_csv(RESULTS / "seed_count.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.groupby(["period", "k"])[["ic_mean", "ic_min", "ic_max"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
