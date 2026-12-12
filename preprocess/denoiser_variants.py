"""Label latih dari beberapa pengaturan denoiser, dan seberapa jauh labelnya mencerminkan keterlambatan filter.

python -m preprocess.denoiser_variants -> data/processed/labels_<varian>_<fold>.npz dan results/denoiser_variants.csv
Hanya data sebelum validasi tiap fold yang dipakai.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from preprocess.config import OUT, ROOT, SPEC
from preprocess.price_autoencoder import denoise
from preprocess.run_preprocessing import arrays, label
from preprocess.triple_barrier_label import uniqueness

VARIANTS = dict(denoised={}, window10=dict(window_q=10), light_noise=dict(mask_prob=0.1, noise_eta=0.1), latent14=dict(latent=14),
                delay5=dict(delay=5), delay10=dict(delay=10))


def main():
    a, rows = arrays(), []
    raw = np.load(OUT / "labels_raw.npz")["y"]
    for fold in ("inner1", "fold1"):
        s = np.load(OUT / f"split_{fold}.npz")
        (lo, hi), upto = s["train"], int(s["val"][0])
        for name, change in [*VARIANTS.items(), ("lag_corrected", None)]:
            if name == "lag_corrected":
                y = np.load(OUT / f"labels_lag_corrected_{fold}.npz")["y"]
            else:
                smooth, _ = denoise(a["price"], a["valid"], a["use"], (lo, upto), upto, {**SPEC["denoiser"], **change})
                y, t1 = label(a, smooth)
            if name not in ("denoised", "lag_corrected"):
                y[hi:] = np.nan
                np.savez_compressed(OUT / f"labels_{name}_{fold}.npz", y=y, t1=t1, uniqueness=uniqueness(y, t1))
            part = slice(lo, hi)
            if name == "denoised":
                # Selisih harga dan harga terdenoise bawaan sudah diketahui pada hari t, jadi label yang sehat tidak bisa ditebak darinya.
                gap = np.full(smooth.shape, np.nan)
                np.divide(np.log(a["price"] / smooth), a["sigma"], out=gap, where=a["sigma"] > 0)
            ok = np.isfinite(y[part]) & np.isfinite(raw[part]) & np.isfinite(gap[part])
            d, r, g = y[part][ok], raw[part][ok], gap[part][ok]
            rows.append(dict(fold=fold, variant=name, n=len(d), p_upper=(d == 1).mean(), p_vertical=(d == 0).mean(), p_lower=(d == -1).mean(), label_changed=(d != r).mean(),
                             auc_gap_to_denoised_entry=roc_auc_score(d == 1, g), auc_gap_to_raw_entry=roc_auc_score(r == 1, g)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/denoiser_variants.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
