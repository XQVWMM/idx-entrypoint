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
