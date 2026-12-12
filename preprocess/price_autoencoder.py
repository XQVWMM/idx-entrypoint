"""Denoising autoencoder Bab 3.2 (pers. 2). Harga terdenoise hari t hanya memakai q penutupan terakhir s.d. t."""
import numpy as np
import torch


class Denoiser(torch.nn.Module):
    def __init__(self, q, hidden, latent):
        super().__init__()
        L, G = torch.nn.Linear, torch.nn.GELU
        self.net = torch.nn.Sequential(L(q, hidden), G(), L(hidden, latent), G(), L(latent, hidden), G(), L(hidden, q))

    def forward(self, w):
        return self.net(w)


def windows(price, valid, q):
    """Untuk tiap (t, i) valid: q log-harga terakhir yang diperdagangkan s.d. t. Mengembalikan W, rata-rata, (t, i), hari awal window."""
    W, at, t0 = [], [], []
    for i in range(price.shape[1]):
        d = np.nonzero(valid[:, i])[0]
        if len(d) < q:
            continue
        W.append(np.lib.stride_tricks.sliding_window_view(np.log(price[d, i]), q))
        at.append(np.column_stack([d[q - 1:], np.full(len(d) - q + 1, i)]))
        t0.append(d[:len(d) - q + 1])
    W, at, t0 = np.concatenate(W), np.concatenate(at), np.concatenate(t0)
    mean = W.mean(1, keepdims=True)
    return (W - mean).astype("float32"), mean[:, 0], at, t0


def denoise(price, valid, use, span, upto, c):
    """Latih DAE hanya pada window yang seluruhnya di dalam train span; kembalikan harga terdenoise s.d. hari `upto`.

    c["delay"] = k (bawaan 0): harga hari t diambil dari window yang berakhir k hari bursa setelah t, sehingga tidak tertinggal
    tetapi memakai data s.d. t+k. Hanya sah untuk label latih, dengan `upto` paling jauh awal validasi.
    """
    W, mean, at, t0 = windows(price[:upto], valid[:upto], c["window_q"])
    train = (t0 >= span[0]) & (at[:, 0] < span[1]) & use[at[:, 0], at[:, 1]]
    scale = float(W[train].std())  # satu konstanta agar skala input wajar; tidak mengubah pers. (2)
    torch.manual_seed(c["seed"])
    gen = torch.Generator().manual_seed(c["seed"])
    X = torch.from_numpy(W[train] / scale)
    net = Denoiser(c["window_q"], c["hidden"], c["latent"])
    net.scale = scale
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"])
    for _ in range(c["epochs"]):
        for b in torch.randperm(len(X), generator=gen).split(c["batch"]):
            w = X[b]
            keep = (torch.rand(w.shape, generator=gen) >= c["mask_prob"]).float()
            noisy = keep * w + c["noise_eta"] * w.std(1, keepdim=True) * torch.randn(w.shape, generator=gen)
            loss = ((net(noisy) - w) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        k = c.get("delay", 0)
        last = net(torch.from_numpy(W / scale))[:, -1 - k].numpy() * scale
    out = np.full(price.shape, np.nan)
    end = np.arange(k, len(at))
    end = end[at[end, 1] == at[end - k, 1]]
    out[at[end - k, 0], at[end, 1]] = np.exp(last + mean)[end]
    return out, net


def lag_corrected_path(price, valid, net, q, upto):
    """path(s): harga hari t ditambah perubahan harga terdenoise s.d. t+s yang berasal dari pergerakan setelah t saja.

    Dalam log: denoise(window s.d. t+s) - denoise(window yang sama bila harga diam sejak t). Kejaran filter terhadap pergerakan
    sebelum t ada di kedua suku, jadi saling menghapus. Berlaku bila t+1..t+s semuanya hari perdagangan; memakai harga sebelum `upto`.
    """
    W, mean, at, _ = windows(price[:upto], valid[:upto], q)
    W = W + mean[:, None]
    row = np.full(price.shape, -1)
    row[at[:, 0], at[:, 1]] = np.arange(len(at))

    def last(w):
        m = w.mean(1, keepdims=True)
        with torch.no_grad():
            return net(torch.from_numpy(((w - m) / net.scale).astype("float32")))[:, -1].numpy() * net.scale + m[:, 0]

    def path(s):
        out = np.full(price.shape, np.nan)
        t, i = np.nonzero(row[s:] >= 0)
        moved = W[row[t + s, i]]
        still = moved.copy()
        still[:, -min(s, q):] = np.log(price[t, i])[:, None]
        out[t, i] = price[t, i] * np.exp(last(moved) - last(still))
        return out

    return path
