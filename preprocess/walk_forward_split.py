"""Walk-forward dengan purge (H) dan embargo (e), serta scaler yang hanya melihat train span."""
import numpy as np
import pandas as pd

from preprocess.config import SPEC
from preprocess.technical_features import BINARY_OR_BAND


def folds(dates, s, horizon):
    """Indeks [awal, akhir) tiap window pada kalender penuh + batas sampel setelah purge (H) dan embargo (e)."""
    first = int(dates.searchsorted(pd.Timestamp(SPEC["data"]["start"])))
    end = int(dates.searchsorted(pd.Timestamp(SPEC["data"]["end"]), side="right"))
    k = (end - first - s["min_train"] - s["val"]) // s["test"]
    cut, out = horizon + s["embargo"], []
    for i in range(k):
        te0 = end - (k - i) * s["test"]
        va0 = te0 - s["val"]
        tr0 = max(va0 - s["train"], first)
        out.append(dict(fold=i + 1, train=(tr0, va0 - cut), val=(va0, te0 - cut), test=(te0, te0 + s["test"]), train_span=(tr0, va0)))
    return out


def scaler(X, use, span, names):
    """Rata-rata dan simpangan baku dari train span saja; flag biner dan lebar band dibiarkan (mu=0, sd=1)."""
    rows = X[span[0]:span[1]][use[span[0]:span[1]]]
    mu, sd = np.nanmean(rows, 0), np.nanstd(rows, 0)
    skip = np.isin(names, BINARY_OR_BAND)
    mu[skip], sd[skip] = 0, 1
    return mu.astype("float32"), np.where(sd > 0, sd, 1).astype("float32")


def standardize(X, mu, sd, clip=SPEC["features"]["clip_sd"]):
    """NaN -> 0 (= rata-rata train); gunakan bersama mask `eligible`."""
    return np.nan_to_num(np.clip((X - mu) / sd, -clip, clip))
