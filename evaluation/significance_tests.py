import numpy as np
from scipy.stats import t as student


def diebold_mariano(difference, horizon):
    """Statistik Diebold-Mariano dengan koreksi sampel kecil Harvey-Leybourne-Newbold, dan p dua sisi dari t(T-1).

    `difference`: selisih kerugian harian. Label hari berurutan tumpang tindih, jadi autokovarians dihitung sampai lag horizon-1 (bobot sama);
    bila jumlahnya tidak positif, dipakai bobot Bartlett yang selalu positif.
    """
    T, x = len(difference), difference - np.mean(difference)
    covariance = np.array([x[k:] @ x[:T - k] for k in range(horizon)]) / T
    variance = covariance[0] + 2 * covariance[1:].sum()
    if variance <= 0:
        variance = covariance[0] + 2 * (1 - np.arange(1, horizon) / horizon) @ covariance[1:]
    small_sample = (T + 1 - 2 * horizon + horizon * (horizon - 1) / T) / T
    statistic = np.mean(difference) / np.sqrt(variance / T) * np.sqrt(small_sample)
    return statistic, 2 * student.sf(abs(statistic), T - 1)


def holm(p):
    """Nilai p yang dikoreksi Holm untuk satu keluarga uji."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1)
    return out
