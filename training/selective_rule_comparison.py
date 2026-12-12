"""Bandingkan aturan pemilihan tau dari prediksi validasi yang tersimpan -> results/selective_rule_comparison.csv.

Yang dipakai: coverage tetap. Pembanding: pers. (11) naskah (macro-F1 tertinggi) dan precision entry tertinggi, keduanya dengan coverage minimal 5%.
Angka dihitung pada data yang sama dengan pemilihan tau, jadi hanya menunjukkan perilaku aturan, bukan kinerja di luar sampel.
"""
import numpy as np
import pandas as pd

from training.run_experiments import RESULTS
from training.selective_metrics import ENTRY, choose_tau, class_scores, decide, metrics

MIN_SIGNALS = 100
MIN_COVERAGE = 0.05
GRID = np.arange(0, 1, 0.01)
LEVELS = (0.05, 0.1, 0.2, 0.5, 1.0)


def tau_for_macro_f1(p, y):
    best = max((class_scores(y, decide(p, t))[2].mean(), -t) for t in GRID if (p.max(1) >= t).mean() >= MIN_COVERAGE)
    return float(round(-best[1], 6))


def tau_for_entry_precision(p, y):
    ok = []
    for t in GRID:
        entry = decide(p, t) == ENTRY
        if (p.max(1) >= t).mean() >= MIN_COVERAGE and entry.sum() >= MIN_SIGNALS:
            ok.append(((y[entry] == ENTRY).mean(), -t))
    return float(round(-max(ok)[1], 6)) if ok else 0.0


def summary(p, y, tau):
    m = metrics(p, y, tau)
    return dict(tau=tau, **{k: m[k] for k in ("coverage", "macro_f1", "entry_precision", "entry_signals", "false_entry_rate")})


def main():
    rows = []
    registry = pd.read_csv(RESULTS / "RESULTS_REGISTRY.csv").query("fold == 'fold1' and train_labels == 'denoised' and hyperparameters == 'default'").drop_duplicates(["model", "seed"], keep="last")
    for r in registry.itertuples():
        q = pd.read_parquet(RESULTS / "runs" / r.run_id / "preds_val.parquet")
        p, y = q[["p_lower", "p_vertical", "p_upper"]].to_numpy(), q.y_raw.to_numpy() + 1
        for rule, tau in (("pers_11_macro_f1", tau_for_macro_f1(p, y)),
                          ("precision_entry", tau_for_entry_precision(p, y))):
            rows.append(dict(model=r.model, seed=r.seed, rule=rule, **summary(p, y, tau)))
        for level in LEVELS:
            rows.append(dict(model=r.model, seed=r.seed, rule=f"coverage_{level:.0%}", **summary(p, y, choose_tau(p, level))))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "selective_rule_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(out.groupby(["model", "rule"], sort=False)[["tau", "coverage", "macro_f1", "entry_precision", "entry_signals"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
