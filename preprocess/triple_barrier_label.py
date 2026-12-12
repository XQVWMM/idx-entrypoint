"""Label triple-barrier (Bab 3.2, pers. 3-4): sentuhan pertama harga PENUTUPAN pada t+1..t+H."""
import numpy as np
import pandas as pd


def triple_barrier(price, sigma, k_up, k_dn, horizon, valid, path=None):
    """price, sigma, valid: array [T x N]. path(s): harga pada t+s yang diuji terhadap barrier hari t; bawaan: price.

    label NaN bila t tidak valid, horizon melewati akhir data, atau ada hari tanpa perdagangan sebelum sentuhan pertama
    (jalurnya tidak teramati). t1 = indeks hari barrier pertama tersentuh, dipakai untuk purging.
    """
    T, N = price.shape
    up, dn = price * (1 + k_up * sigma), price * (1 - k_dn * sigma)
    label = np.full((T, N), np.nan)
    t1 = np.full((T, N), -1)
    live = valid & np.isfinite(sigma) & np.isfinite(price)
    live[max(T - horizon, 0):] = False
    for s in range(1, horizon + 1):
        ahead, seen = np.full((T, N), np.nan), np.zeros((T, N), bool)
        ahead[:-s], seen[:-s] = price[s:], valid[s:]
        if path is not None:
            ahead = path(s)
            seen &= np.isfinite(ahead)
        live &= seen
        hit = np.where(ahead >= up, 1, np.where(ahead <= dn, -1, 0))
        done = live & (hit != 0)
        row = np.nonzero(done)[0]
        label[done], t1[done] = hit[done], row + s
        live &= ~done
    label[live] = 0
    t1[live] = np.nonzero(live)[0] + horizon
    return label, t1


def wide(panel, column):
    return panel[column].unstack("ticker")


def uniqueness(label, t1):
    """Average uniqueness (Lopez de Prado): rata-rata 1/jumlah label sesaham yang aktif pada t+1..t1."""
    T, N = label.shape
    out = np.full((T, N), np.nan)
    for i in range(N):
        r = np.nonzero(np.isfinite(label[:, i]))[0]
        c = np.zeros(T + 1)
        np.add.at(c, r + 1, 1)
        np.add.at(c, t1[r, i] + 1, -1)
        c = np.cumsum(c)
        for a in r:
            out[a, i] = (1 / c[a + 1:t1[a, i] + 1]).mean()
    return out
