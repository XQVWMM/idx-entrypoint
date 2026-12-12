"""Bandingkan aturan pemilihan tau dari prediksi validasi yang tersimpan -> results/selective_rule_comparison.csv.

Aturan naskah: pers. (11), macro-F1 tertinggi. Aturan alternatif: precision entry tertinggi. Keduanya butuh coverage minimal.
Angka dihitung pada data yang sama dengan pemilihan tau, jadi hanya menunjukkan perilaku aturan, bukan kinerja di luar sampel.
"""
import numpy as np
import pandas as pd

from training.run_baselines import CONFIG, RESULTS
from training.selective_metrics import ENTRY, choose_tau, decide, metrics

MIN_SIGNALS = 100
LEVELS = (0.05, 0.1, 0.2, 0.5, 1.0)


def tau_for_entry_precision(p, y, min_coverage, step):
    ok = []
    for t in np.arange(0, 1, step):
        entry = decide(p, t) == ENTRY
        if (p.max(1) >= t).mean() >= min_coverage and entry.sum() >= MIN_SIGNALS:
            ok.append(((y[entry] == ENTRY).mean(), -t))
    return float(round(-max(ok)[1], 6)) if ok else 0.0


def summary(p, y, tau):
    m = metrics(p, y, tau)
    return dict(tau=tau, **{k: m[k] for k in ("coverage", "macro_f1", "entry_precision", "entry_signals", "false_entry_rate")})


def main():
    s, rows = CONFIG["selective"], []
    registry = pd.read_csv(RESULTS / "RESULTS_REGISTRY.csv").drop_duplicates(["model", "seed"], keep="last")
    for r in registry.itertuples():
        q = pd.read_parquet(RESULTS / "runs" / r.run_id / "preds_val.parquet")
        p, y = q[["p_lower", "p_vertical", "p_upper"]].to_numpy(), q.y_raw.to_numpy() + 1
        for rule, tau in (("pers_11_macro_f1", choose_tau(p, y, s["min_coverage"], s["tau_step"])),
                          ("precision_entry", tau_for_entry_precision(p, y, s["min_coverage"], s["tau_step"]))):
            rows.append(dict(model=r.model, seed=r.seed, rule=rule, **summary(p, y, tau)))
        confidence = np.sort(p.max(1))[::-1]
        for level in LEVELS:
            tau = confidence[int(np.ceil(level * len(y))) - 1]
            rows.append(dict(model=r.model, seed=r.seed, rule=f"coverage_{level:.0%}", **summary(p, y, tau)))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "selective_rule_comparison.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(out.groupby(["model", "rule"], sort=False)[["tau", "coverage", "macro_f1", "entry_precision", "entry_signals"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
