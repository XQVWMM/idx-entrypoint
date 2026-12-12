"""Uji kepekaan parameter label. Hanya memakai data sebelum validasi fold 1. Jalankan: python -m preprocess.label_sensitivity"""
import numpy as np
import pandas as pd

from preprocess.config import PANEL, ROOT, SPEC
from preprocess.price_autoencoder import denoise
from preprocess.technical_features import eligible, features
from preprocess.triple_barrier_label import triple_barrier
from preprocess.run_preprocessing import arrays
from preprocess.walk_forward_split import folds

a, panel = arrays(), pd.read_parquet(PANEL)
price, valid, use, sigma = a["price"], a["valid"], a["use"], a["sigma"]
f = folds(a["dates"], SPEC["split"], SPEC["label"]["horizon"])[0]
lo, hi = f["train"]
U, rows = use[lo:hi], []
grid = lambda s: s.to_numpy().reshape(price.shape)


def lab(path=price, s=sigma, k=2.0, h=10):
    return np.where(U, triple_barrier(path, s, k, k, h, valid & np.isfinite(path))[0][lo:hi], np.nan)


def add(name, y, **extra):
    q, both = y[np.isfinite(y)], np.isfinite(y) & np.isfinite(base)
    rows.append(dict(pengaturan=name, n=len(q), p_upper=(q == 1).mean(), p_vertical=(q == 0).mean(), p_lower=(q == -1).mean(),
                     label_berubah=(y != base)[both].mean(), **extra))


base = lab()
add("dasar: H=10 k=2 lambda=0.94", base)
for h in (5, 10, 20):
    for k in (1.0, 1.5, 2.0, 2.5):
        add(f"H={h} k={k}", lab(k=k, h=h))
for lam in (0.90, 0.97):
    add(f"lambda={lam}", lab(s=grid(features(panel, lam).ewma_vol)))
no_div = np.exp(np.log(panel.close / panel.ref).fillna(0).unstack("ticker").cumsum()).to_numpy()
add("tanpa penyesuaian dividen", lab(np.where(valid, no_div, np.nan)))
d = SPEC["denoiser"]
for name, c in {"default": {}, "seed=1": dict(seed=1), "seed=2": dict(seed=2), "mask=eta=0.1": dict(mask_prob=.1, noise_eta=.1),
                "mask=0.3 eta=0.5": dict(mask_prob=.3, noise_eta=.5), "latent=2": dict(latent=2), "latent=4": dict(latent=4), "latent=14": dict(latent=14)}.items():
    add(f"denoiser {name}", lab(denoise(price, valid, use, f["train_span"], f["val"][0], {**d, **c})[0]))
member = grid(panel.member)[lo:hi] & valid[lo:hi]
for L in (60, 120, 250):
    for v in (1e9, 5e9, 1e10):
        e = grid(eligible(panel, L, v))[lo:hi]
        rows.append(dict(pengaturan=f"l_min={L} likuiditas=Rp{v / 1e9:.0f} miliar", n=int(e.sum()), saham_hari_terpakai=e.sum() / member.sum(), saham_per_hari_min=int(e.sum(1).min())))
r = pd.DataFrame(rows).round(4)
r.to_csv(ROOT / "results/label_sensitivity.csv", index=False, lineterminator="\n")
print(a["dates"][lo].date(), a["dates"][hi - 1].date())
print(r.to_string())
