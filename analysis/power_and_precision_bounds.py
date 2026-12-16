"""Seberapa besar efek yang masih bisa dideteksi, dan batas Brier dan presisi dari IC (D49, D50, D51).

python -m analysis.power_and_precision_bounds -> results/equivalence_bounds.csv, results/brier_bound.csv, results/precision_bound_analytic.csv
D49 memakai CI test yang sudah ada (tanpa evaluasi baru). D50 dan D51: model laten normal berurut dengan pangsa kelas validasi fold 1;
SE Brier harian dari validasi fold 1, diskalakan ke jumlah hari test menurut file split (tanpa membuka prediksi test).
"""
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm, spearmanr

from preprocess.config import OUT
from training.run_experiments import REGISTRY, RESULTS

FOLD1_VAL = (693, 799)
LAGS = 9
RHOS = np.round(np.arange(0, 0.951, 0.05), 2)
FINE = np.round(np.arange(0, 0.301, 0.005), 3)
TESTED = {"ic": "ic", "entry_gap_daily_best": "top10_precision", "mse": "brier"}


def equivalence():
    s = pd.read_csv(RESULTS / "test" / "significance.csv")
    chosen = s[((s.family == "denoised_vs_raw_labels") & (s.a_model != "random_guess")) | ((s.family == "ablation") & (s.b_model == "stgat_no_graph"))]
    rows = []
    for _, r in chosen.iterrows():
        for column, name in TESTED.items():
            se = (r[f"{column}_ci_high"] - r[f"{column}_ci_low"]) / 3.92
            rows.append(dict(family=r.family, a_model=r.a_model, a_train_labels=r.a_train_labels, b_model=r.b_model, b_train_labels=r.b_train_labels,
                             metric=name, difference=r[column], ci_low=r[f"{column}_ci_low"], ci_high=r[f"{column}_ci_high"], se=se, mde80=2.8 * se))
    return pd.DataFrame(rows)


def latent_model():
    """Ambang laten (kelas -1 | 0 | +1) dari pangsa kelas validasi fold 1."""
    y = np.load(OUT / "labels_raw.npz")["y"][slice(*FOLD1_VAL)]
    share = np.array([(y == c).sum() for c in (-1, 0, 1)]) / np.isfinite(y).sum()
    return share, norm.ppf(np.cumsum(share)[:2])


def implied_ic(rho, cuts, n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    return spearmanr(rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n), np.digitize(z, cuts)).statistic


def bayes_brier(rho, cuts):
    """Brier peluang Bayes-optimal P(kelas | skor) = 1 - E[sum p^2], dihitung dengan kuadratur Gauss-Hermite atas skor."""
    s, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()
    sd = np.sqrt(1 - rho ** 2)
    edges = norm.cdf((np.array([-np.inf, *cuts, np.inf])[:, None] - rho * s) / sd)
    p = np.diff(edges, axis=0)
    return 1 - (w * (p ** 2).sum(0)).sum()


def newey_west_se(x, lags=LAGS):
    x = np.asarray(x) - np.mean(x)
    gamma = [x[k:] @ x[:len(x) - k] / len(x) for k in range(lags + 1)]
    return np.sqrt((gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))) / len(x))


def daily_brier(model):
    """Brier harian ensemble 5 seed di validasi fold 1 (label dan hyperparameter lag_corrected, fitur extended)."""
    runs = pd.read_csv(REGISTRY).query("fold == 'fold1' and model == @model and train_labels == 'lag_corrected' and hyperparameters == 'lag_corrected' and feature_set == 'extended'")
    runs = runs.drop_duplicates("seed", keep="last")
    assert len(runs) == 5
    tables = [pd.read_parquet(RESULTS / "runs" / i / "preds_val.parquet") for i in runs.run_id]
    p = np.mean([t[["p_lower", "p_vertical", "p_upper"]].to_numpy() for t in tables], 0)
    error = ((p - np.eye(3)[tables[0].y_raw.to_numpy().astype(int) + 1]) ** 2).sum(1)
    return pd.Series(error).groupby(tables[0].date.to_numpy()).mean()


def test_days():
    spans = [np.load(OUT / f"split_fold{k}.npz")["test"] for k in range(1, 7)]
    return len(np.unique(np.concatenate([np.arange(*map(int, s)) for s in spans])))


def brier_bound(share, cuts):
    prior = 1 - (share ** 2).sum()
    curve = pd.DataFrame(dict(rho=FINE))
    curve["ic"] = [implied_ic(r, cuts) for r in FINE]
    curve["brier_gain"] = prior - np.array([bayes_brier(r, cuts) for r in FINE])
    curve["brier_gain_relative"] = curve.brier_gain / prior
    difference = daily_brier("stgat") - daily_brier("stgat_no_graph")
    se_dev, days = newey_west_se(difference), test_days()
    se_test = se_dev * np.sqrt(len(difference) / days)
    at = pd.DataFrame(dict(ic=np.round(np.arange(0.02, 0.101, 0.01), 2)))
    at["brier_gain"] = np.interp(at.ic, curve.ic, curve.brier_gain)
    at["brier_gain_relative"] = np.interp(at.ic, curve.ic, curve.brier_gain_relative)
    at = at.assign(brier_prior=prior, dev_days=len(difference), test_days=days, se_dev=se_dev, se_test=se_test, mde80_test=2.8 * se_test)
    return curve, at


def precision_bound(share, cuts):
    c = norm.ppf(0.9)
    rows = []
    for rho in RHOS:
        both = 1 - norm.cdf(cuts[1]) - norm.cdf(c) + multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([cuts[1], c])
        rows.append(dict(rho=rho, ic=implied_ic(rho, cuts), precision=both / 0.1, base_rate=share[2]))
    table = pd.DataFrame(rows)
    d42 = pd.read_csv(RESULTS / "precision_ceiling.csv").query("days == 'validation' and rho == rho").set_index("rho")
    table["d42_ic"], table["d42_precision"] = table.rho.map(d42.ic), table.rho.map(d42.precision)
    table["precision_minus_d42_points"] = 100 * (table.precision - table.d42_precision)
    needed = {t: np.interp(t, table.precision, table.ic) for t in (0.5, 0.6, 0.7, 0.8)}
    return table, needed


def main():
    share, cuts = latent_model()
    bounds = equivalence()
    curve, at = brier_bound(share, cuts)
    analytic, needed = precision_bound(share, cuts)
    bounds.to_csv(RESULTS / "equivalence_bounds.csv", index=False, lineterminator="\n", float_format="%.6f")
    pd.concat([curve.assign(kind="curve"), at.assign(kind="at_ic")], ignore_index=True).to_csv(RESULTS / "brier_bound.csv", index=False, lineterminator="\n", float_format="%.6f")
    analytic.assign(**{f"ic_for_{int(100 * t)}": v for t, v in needed.items()}).to_csv(RESULTS / "precision_bound_analytic.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(bounds.round(4).to_string(index=False))
    print(at.round(5).to_string(index=False))
    print(analytic.round(4).to_string(index=False))
    print({f"IC untuk presisi {t}": round(v, 3) for t, v in needed.items()}, "pangsa kelas", share.round(4))


if __name__ == "__main__":
    main()
