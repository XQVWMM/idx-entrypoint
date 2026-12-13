"""Tensor satu fold: fitur terstandardisasi, graph, dan label latih (denoised atau raw) serta label penilaian (raw)."""
import numpy as np
import torch

from preprocess.config import OUT, SPEC
from preprocess.correlation_graph import top_neighbors
from preprocess.walk_forward_split import standardize

BASIC = SPEC["features"]["count"]
FEATURE_SETS = dict(basic=slice(0, BASIC), extended=slice(BASIC, None))


class FoldDataset:
    """`fold`: "fold1".."fold6", atau "inner1" untuk tuning. `train_labels`: "raw", "lag_corrected", "denoised", atau varian dari preprocess/denoiser_variants.py.

    `feature_set`: "extended" = masukan model (preprocess/extended_features.py); "basic" = 30 fitur Tabel 3.1, untuk ablation.
    `splits`: ("train", "val") tidak memuat apa pun dari periode test; ("test",) hanya untuk evaluasi akhir.
    """

    def __init__(self, fold, lookback, neighbors, device, train_labels="denoised", static_graph=False, splits=("train", "val"), feature_set="extended"):
        f, g, s = np.load(OUT / "features.npz"), np.load(OUT / "graph.npz"), np.load(OUT / f"split_{fold}.npz")
        raw = np.load(OUT / "labels_raw.npz")
        train = raw if train_labels == "raw" else np.load(OUT / f"labels_{train_labels}_{fold}.npz")
        end = int(s["test"][1 if "test" in splits else 0])
        self.span = {k: tuple(map(int, s[k])) for k in splits}
        used = np.nonzero(f["eligible"][self.span[splits[0]][0] + 1 - lookback:self.span[splits[-1]][1]].any(0))[0]
        cut = lambda a: a[:end][:, used]
        active = cut(f["eligible"])
        if static_graph:
            fixed = (s["static_correlation"] if fold == "inner1" else g["static_correlation"][int(fold.removeprefix("fold")) - 1])[np.ix_(used, used)]
            peers = np.stack([top_neighbors(fixed, a, neighbors)[0] for a in active]).astype("int64")
        else:
            position = np.full(len(f["tickers"]) + 1, -1)
            position[used] = np.arange(len(used))
            peers = position[cut(g["neighbors"])[:, :, :neighbors].astype("int64")]
        self.dates, self.tickers, self.lookback, self.device, self.feature_set = f["dates"][:end], f["tickers"][used], lookback, device, feature_set
        columns = FEATURE_SETS[feature_set]
        self.X, self.eligible = standardize(cut(f["X"])[..., columns], s["mu"][columns], s["sd"][columns]), active
        self.y_train, self.y_raw = cut(train["y"]), cut(raw["y"])
        self.uniqueness = np.nan_to_num(cut(train["uniqueness"]))
        put = lambda a: torch.as_tensor(a, device=device)
        self.x, self.active, self.neighbors = put(self.X.astype("float32")), put(active), put(peers)
        seen = np.pad(active.cumsum(0), ((lookback, 0), (0, 0)))
        recent = seen[lookback:] > seen[:end]  # pernah memenuhi syarat di jendela yang berakhir hari itu
        # lebar tetap: ukuran batch yang berubah-ubah membuat GPU memesan memori dua kali lipat
        self.width, self.order = int(recent.sum(1)[self.span[splits[0]][0]:].max()), put(np.argsort(~recent, axis=1, kind="stable"))

    def days(self, split):
        return np.arange(*self.span[split])

    def inputs(self, days):
        """Jendela look-back yang berakhir di tiap hari: fitur, tetangga, mask, dan nomor saham yang dimuat [hari, saham jendela].

        Saham yang tidak pernah memenuhi syarat di jendela itu dibuang: tidak dinilai dan bukan tetangga siapa pun, jadi hanya menambah hitungan.
        """
        stocks = self.order[days, :self.width]
        t = torch.as_tensor(np.asarray(days)[:, None] + np.arange(1 - self.lookback, 1), device=self.device)[..., None]
        window, (B, W) = (t, stocks[:, None]), stocks.shape
        place = torch.full((B, len(self.tickers) + 1), -1, device=self.device).scatter(1, stocks, torch.arange(W, device=self.device).expand(B, W))
        peers = self.neighbors[window]  # -1 (tanpa tetangga) jatuh ke kolom terakhir `place`, yang berisi -1
        return self.x[window], place.gather(1, (peers % place.shape[1]).flatten(1)).view_as(peers), self.active[window], stocks

    def samples(self, split):
        """Posisi (hari, saham) dan kelas 0/1/2 untuk label -1/0/+1; validasi dan test selalu memakai label raw.

        Test berisi semua saham-hari yang memenuhi syarat; kelas -1 = label tidak teramati (tidak dinilai, tetapi tetap bisa dibeli di backtest).
        """
        y = self.y_train if split == "train" else self.y_raw
        lo, hi = self.span[split]
        r, c = np.nonzero((self.eligible if split == "test" else np.isfinite(y))[lo:hi])
        return r + lo, c, np.nan_to_num(y[r + lo, c], nan=-2).astype("int64") + 1

    def class_weights(self):
        """Kebalikan frekuensi kelas di train, rata-rata 1."""
        n = np.bincount(self.samples("train")[2], minlength=3)
        return n.sum() / (3 * n)
