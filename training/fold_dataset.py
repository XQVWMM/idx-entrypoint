"""Tensor satu fold: fitur terstandardisasi, graph, dan label latih (denoised atau raw) serta label penilaian (raw)."""
import numpy as np
import torch

from preprocess.config import OUT
from preprocess.walk_forward_split import standardize


class FoldDataset:
    def __init__(self, fold, lookback, neighbors, device, train_labels="denoised"):
        f, g, s = np.load(OUT / "features.npz"), np.load(OUT / "graph.npz"), np.load(OUT / f"split_fold{fold}.npz")
        raw = np.load(OUT / "labels_raw.npz")
        train = raw if train_labels == "raw" else np.load(OUT / f"labels_denoised_fold{fold}.npz")
        test_start = int(s["test"][0])
        self.dates, self.tickers, self.lookback = f["dates"][:test_start], f["tickers"], lookback
        self.X = standardize(f["X"][:test_start], s["mu"], s["sd"])
        self.span = {k: tuple(map(int, s[k])) for k in ("train", "val")}
        self.y_train, self.y_raw = train["y"][:test_start], raw["y"][:test_start]
        self.uniqueness = np.nan_to_num(train["uniqueness"][:test_start])
        put = lambda a: torch.as_tensor(a, device=device)
        self.x = put(self.X.astype("float32"))
        self.active = put(f["eligible"][:test_start])
        self.neighbors = put(g["neighbors"][:test_start, :, :neighbors].astype("int64"))
        self.device = device

    def days(self, split):
        return np.arange(*self.span[split])

    def inputs(self, days):
        """Jendela look-back yang berakhir di tiap hari."""
        t = torch.as_tensor(np.asarray(days)[:, None] + np.arange(1 - self.lookback, 1), device=self.device)
        return self.x[t], self.neighbors[t], self.active[t]

    def samples(self, split):
        """Posisi (hari, saham) dan kelas 0/1/2 untuk label -1/0/+1; validasi selalu memakai label raw."""
        y = self.y_train if split == "train" else self.y_raw
        lo, hi = self.span[split]
        r, c = np.nonzero(np.isfinite(y[lo:hi]))
        return r + lo, c, y[r + lo, c].astype("int64") + 1

    def class_weights(self):
        """Kebalikan frekuensi kelas di train, rata-rata 1."""
        n = np.bincount(self.samples("train")[2], minlength=3)
        return n.sum() / (3 * n)
