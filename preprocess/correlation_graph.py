"""Graph korelasi dinamis (Bab 3.3 pers. 5, Bab 4.1): tetangga hari t hanya memakai return s.d. penutupan hari t."""
import numpy as np


def pairwise_correlation(returns, min_days):
    """Korelasi tiap pasangan pada hari keduanya punya return; NaN bila hari bersamanya kurang dari min_days."""
    traded = np.isfinite(returns).astype(float)
    r = np.nan_to_num(returns)
    days = traded.T @ traded
    total = r.T @ traded
    with np.errstate(divide="ignore", invalid="ignore"):
        covariance = r.T @ r - total * total.T / days
        variance = (r**2).T @ traded - total**2 / days
        variance[variance < 1e-12] = np.nan
        correlation = covariance / np.sqrt(variance * variance.T)
    correlation[days < min_days] = np.nan
    return correlation


def top_neighbors(correlation, active, count):
    """Indeks dan korelasi `count` tetangga terkuat, urut menurun; -1 bila saham aktif yang memenuhi syarat kurang."""
    score = np.where(active[:, None] & active[None, :], correlation, np.nan)
    np.fill_diagonal(score, np.nan)
    order = np.argsort(-np.nan_to_num(score, nan=-np.inf), axis=1, kind="stable")[:, :count]
    value = np.take_along_axis(score, order, axis=1)
    return np.where(np.isfinite(value), order, -1).astype("int16"), value.astype("float32")


def dynamic_graph(returns, active, window, min_overlap, count):
    """returns, active: [T x N]. Hasil [T x N x count]; model memakai k_g kolom pertama dan menambah self-loop."""
    T, N = returns.shape
    neighbors = np.full((T, N, count), -1, "int16")
    weights = np.full((T, N, count), np.nan, "float32")
    for t in np.nonzero(active.any(1))[0]:
        correlation = pairwise_correlation(returns[max(t + 1 - window, 0):t + 1], min_overlap * window)
        neighbors[t], weights[t] = top_neighbors(correlation, active[t], count)
    return neighbors, weights


def static_correlation(returns, span, min_overlap):
    """Korelasi tetap dari train span satu fold, untuk ablation A4."""
    return pairwise_correlation(returns[span[0]:span[1]], min_overlap * (span[1] - span[0])).astype("float32")
