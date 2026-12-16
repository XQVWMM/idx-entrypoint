"""Label raw mana yang diubah denoiser (D47) -> results/flipped_labels.csv.

python -m analysis.flipped_labels
Label latih fold 1 (denoised dan lag_corrected) dibanding raw pada hari latih fold 1 yang punya ketiga label; hanya pengembangan.
Return 10 hari = price(t+10) / price(t) - 1. Tersil sigma dihitung dari semua sampel yang dipakai.
"""
import numpy as np
import pandas as pd

from preprocess.config import OUT
from training.run_experiments import RESULTS


def main():
    f, span = np.load(OUT / "features.npz"), np.load(OUT / "split_fold1.npz")["train"]
    rows = slice(*map(int, span))
    raw = np.load(OUT / "labels_raw.npz")["y"][rows]
    targets = {t: np.load(OUT / f"labels_{t}_fold1.npz")["y"][rows] for t in ("denoised", "lag_corrected")}
    price = f["price"]
    ret10 = (np.vstack([price[10:], np.full((10, price.shape[1]), np.nan)]) / price - 1)[rows]
    keep = np.isfinite(raw) & np.all([np.isfinite(v) for v in targets.values()], 0)
    sigma = f["sigma"][rows][keep]
    tercile = np.digitize(sigma, np.nanquantile(sigma, [1 / 3, 2 / 3]))
    out = []
    for name, target in targets.items():
        before, after, ret = raw[keep], target[keep], ret10[keep]
        for c in (-1, 0, 1):
            here = before == c
            for d in (-1, 0, 1):
                moved = here & (after == d)
                out.append(dict(target=name, raw_class=c, new_class=d, n=int(moved.sum()), share_of_raw_class=moved.sum() / here.sum(),
                                mean_ret10=np.nanmean(ret[moved]) if moved.any() else np.nan,
                                share_low_sigma=(tercile[moved] == 0).mean() if moved.any() else np.nan,
                                share_high_sigma=(tercile[moved] == 2).mean() if moved.any() else np.nan))
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "flipped_labels.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(table.round(4).to_string(index=False))
    print("sampel:", int(keep.sum()), "berubah:", {n: float((raw[keep] != t[keep]).mean().round(4)) for n, t in targets.items()})


if __name__ == "__main__":
    main()
