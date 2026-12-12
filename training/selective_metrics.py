"""Kalibrasi temperatur, ambang tau, sinyal peringkat harian, dan metrik Bab 3.5 dan 4.3. Kelas 0/1/2 = -1/0/+1; ENTRY = 2, abstain = -1."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ENTRY = 2


def fit_temperature(logits, y):
    nll = lambda log_t: -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def calibrated(logits, temperature):
    return softmax(logits / temperature, axis=1)


def decide(p, tau=0.0):
    """Pers. (10): argmax bila peluang terbesar mencapai tau, selain itu abstain."""
    return np.where(p.max(1) >= tau, p.argmax(1), -1)


def best_of_day(p, day, share):
    """ENTRY untuk `share` saham terbaik tiap hari menurut harapan label (p_naik - p_turun), selain itu abstain.

    Nilai sama: baris pertama didahulukan. Hari saat semua saham bernilai sama tidak memberi sinyal.
    """
    by_day = pd.Series(p[:, ENTRY] - p[:, 0]).groupby(np.asarray(day))
    chosen = by_day.rank(ascending=False, method="first") <= np.ceil(share * by_day.transform("size"))
    return np.where(chosen & (by_day.transform("nunique") > 1), ENTRY, -1)


def daily_ic(p, y, day):
    """Korelasi peringkat antara harapan label dan label untuk tiap hari (urut tanggal); 0 bila semua saham hari itu bernilai sama."""
    table = pd.DataFrame(dict(score=p[:, ENTRY] - p[:, 0], label=y))
    centered = table.groupby(day).rank().pipe(lambda r: r - r.groupby(day).transform("mean"))
    total = lambda a, b: (centered[a] * centered[b]).groupby(day).sum()
    return (total("score", "label") / np.sqrt(total("score", "score") * total("label", "label"))).fillna(0).to_numpy()


def class_scores(y, pred):
    """Precision pada prediksi yang diberikan; abstain dihitung salah di recall."""
    hit = np.array([((pred == c) & (y == c)).sum() for c in range(3)])
    given = np.array([(pred == c).sum() for c in range(3)])
    actual = np.bincount(y, minlength=3)
    precision, recall = hit / np.maximum(given, 1), hit / np.maximum(actual, 1)
    return precision, recall, 2 * hit / np.maximum(given + actual, 1)


def choose_tau(p, coverage):
    """Ambang yang menyisakan `coverage` prediksi paling yakin. Dipilih di validasi, dibekukan untuk test."""
    confidence = np.sort(p.max(1))[::-1]
    return float(confidence[int(np.ceil(coverage * len(p))) - 1])


def risk_coverage_area(p, y):
    order = np.argsort(-p.max(1), kind="stable")
    wrong = (p.argmax(1) != y)[order]
    return float((wrong.cumsum() / np.arange(1, len(y) + 1)).mean())


def metrics(p, y, tau=0.0, pred=None):
    """`pred`: keputusan siap pakai, misalnya dari best_of_day; bila kosong dipakai ambang tau."""
    pred, onehot = decide(p, tau) if pred is None else pred, np.eye(3)[y]
    precision, recall, f1 = class_scores(y, pred)
    entry = pred == ENTRY
    return {
        "n": len(y), "coverage": float((pred >= 0).mean()), "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()), "balanced_accuracy": float(recall.mean()),
        "auc_ovr": float(roc_auc_score(onehot, p, average="macro")), "mcc": float(matthews_corrcoef(y, pred)),
        "entry_precision": float(precision[ENTRY]), "entry_recall": float(recall[ENTRY]), "entry_f1": float(f1[ENTRY]),
        "entry_signals": int(entry.sum()), "entry_base_rate": float((y == ENTRY).mean()),
        "false_entry_rate": float((y[entry] == 0).mean()) if entry.any() else float("nan"),
        "entry_pr_auc": float(average_precision_score(y == ENTRY, p[:, ENTRY])),
        "mae": float(np.abs(p - onehot).sum(1).mean()), "mse": float(((p - onehot) ** 2).sum(1).mean()),
        "aurc": risk_coverage_area(p, y),
    }
