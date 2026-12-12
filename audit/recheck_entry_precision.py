"""Presisi entry dikurangi base rate di validasi fold 1: rata-rata 5 seed, CI 95% dari bootstrap blok 10 hari."""
import numpy as np
import pandas as pd

R = pd.read_csv("results/RESULTS_REGISTRY.csv").drop_duplicates(["model", "seed"], keep="last")
rng = np.random.default_rng(0)
for name in ["lightgbm", "lstm", "transformer", "tft", "gat_lstm", "master"]:
    S = []
    for r in R[R.model == name].run_id:
        q = pd.read_parquet(f"results/runs/{r}/preds_val.parquet")
        entry, up = q[["p_lower", "p_vertical", "p_upper"]].to_numpy().argmax(1) == 2, (q.y_raw == 1).to_numpy()
        S.append(pd.DataFrame(dict(d=q.date, tp=entry & up, entry=entry, up=up, n=1)).groupby("d").sum().to_numpy())
    S = np.stack(S)
    n = S.shape[1]
    gap = lambda i: np.mean([s[i, 0].sum() / max(s[i, 1].sum(), 1) - s[i, 2].sum() / s[i, 3].sum() for s in S])
    draws = [gap(((rng.integers(0, n, -(-n // 10))[:, None] + np.arange(10)) % n).ravel()[:n]) for _ in range(2000)]
    print(name, round(gap(np.arange(n)), 4), np.percentile(draws, [2.5, 97.5]).round(4))
