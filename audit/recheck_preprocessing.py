"""Cek mandiri S1-S3 menurut daftar Auditor. Tidak mengimpor kode preprocess/; hanya membaca data mentah, panel, dan hasil."""
import csv, glob, hashlib, io, json, zipfile
import numpy as np, pandas as pd, yaml
R = np.random.default_rng(20261212)
C = yaml.safe_load(open("configs/preprocessing.yaml", encoding="utf8"))
p = pd.read_parquet("data/interim/panel.parquet")
F, G, L = np.load("data/processed/features.npz"), np.load("data/processed/graph.npz"), np.load("data/processed/labels_raw.npz")
dates, tick = pd.DatetimeIndex(F["dates"]), list(F["tickers"])
wide = lambda c: p[c].unstack("ticker").reindex(index=dates, columns=tick)
close, adj, valid = wide("close"), wide("adj"), wide("valid").astype(bool)
P = close * adj
print("A2 hash cocok:", all(hashlib.sha256(open(r["file"], "rb").read()).hexdigest() == r["sha256"] for r in csv.DictReader(open("data/DATA_MANIFEST.csv", encoding="utf8"))))
z = zipfile.ZipFile("data/raw/idx_github/Dataset-Saham-IDX.zip"); names = {n.rsplit("/", 1)[-1][:-4]: n for n in z.namelist() if "/Saham/Semua/" in n and n.endswith(".csv")}
def bei(t):
    b = pd.read_csv(io.BytesIO(z.read(names[t]))); b.index = pd.to_datetime(b.date.str[:10]); return b
def yahoo(t):
    r = json.load(open(f"data/raw/yahoo/{t}.JK.json"))["chart"]["result"][0]; q = r["indicators"]["quote"][0]
    i = (pd.to_datetime(r["timestamp"], unit="s") + pd.Timedelta(hours=7)).normalize(); y = pd.DataFrame(q, index=i)
    f = pd.Series(1.0, index=i)
    for e in r.get("events", {}).get("splits", {}).values():
        d = (pd.to_datetime(e["date"], unit="s") + pd.Timedelta(hours=7)).normalize(); f[i < d] *= e["numerator"] / e["denominator"]
    return y.close * f, y.volume / f
print("A3 BEI vs Yahoo, 5 saham x 5 tanggal")
for t in R.choice([t for t in tick if t in names and t not in ("SRIL", "WSKT")], 5, replace=False):
    b, (yc, yv) = bei(t), yahoo(t); d = b.index[(b.volume > 0) & (b.index >= "2021-01-04") & (b.index <= "2025-02-21")].intersection(yc.dropna().index)
    for x in R.choice(d, min(5, len(d)), replace=False):
        x = pd.Timestamp(x); print(f"  {t} {x.date()} close {b.close[x]:.0f}/{yc[x]:.0f} vol {b.volume[x]:.0f}/{yv[x]:.0f} panel {close.loc[x, t]:.0f} selisih {abs(yc[x]/b.close[x]-1):.2%}")
v = p[p.valid]
print("A4 harga<=0:", int((v[["high", "low", "close"]] <= 0).any(axis=1).sum()), "| di luar [low,high] close:", int(((v.close > v.high) | (v.close < v.low)).sum()), "open:", int(((v.open > v.high + 1e-9) | (v.open < v.low - 1e-9)).sum()),
      "| akhir pekan:", int((dates.dayofweek > 4).sum()), "| volume pecahan:", int((v.volume % 1 != 0).sum()))
step = np.select([v.close < 200, v.close < 500, v.close < 2000, v.close < 5000], [1, 2, 5, 10], 25)
bad = v[(v.close % step) != 0]; print("A4 close di luar fraksi:", len(bad), "dari", len(v), bad.reset_index().groupby("ticker").size().sort_values(ascending=False).head(8).to_dict())
r = np.log(P).diff(); kurt = r.kurt(); print("A4 kurtosis median", round(kurt.median(), 2), "min", round(kurt.min(), 2), "| return nol:", round(float((r == 0).sum().sum() / r.notna().sum().sum()), 3))
h = pd.Series({t: hashlib.md5(r[t].round(8).to_numpy().tobytes()).hexdigest() for t in tick}); c = r.corr(min_periods=250).to_numpy(copy=True); np.fill_diagonal(c, np.nan); print("A4 deret kembar:", int(h.duplicated().sum()), "| korelasi maks:", round(float(np.nanmax(c)), 3))
runs = 0
for t in tick:
    s = v.xs(t, level="ticker").volume; runs += int(((s == s.shift()) & (s == s.shift(2))).sum())
print("A4 volume sama 3 hari beruntun:", runs)
print("B1 raw BEI vs panel, 5 saham (semua hari)")
for t in R.choice([t for t in tick if t in names], 5, replace=False):
    b = bei(t); b = b[(b.index >= dates[0]) & (b.index <= "2025-02-21")]; j = b.join(close[t].rename("panel"), how="left"); live = j.volume > 0
    print(f"  {t}: hari {len(b)}, close berbeda {int((j.panel[live] != j.close[live]).sum())}, tanpa transaksi tapi terisi {int(j.panel[~live].notna().sum())}")
ref = wide("ref"); ret = (close / ref - 1).stack(); print("B2 lompatan >35% setelah penyesuaian:", int((ret.abs() > .35 + 1e-9).sum()))
lam, k, H = C["label"]["vol_lambda"], C["label"]["k_up"], C["label"]["horizon"]
def sigma(t, i):
    x = P[t].to_numpy()[:i + 1]; q = np.log(x[1:] / x[:-1]); n = np.arange(len(q))[::-1]; w = lam ** n; ok = np.isfinite(q); return np.sqrt((w[ok] * q[ok] ** 2).sum() / w[ok].sum())
def label(path, i, s, t):
    for d in range(i + 1, i + H + 1):
        if not valid[t].iloc[d]: return None
        if path[d] >= path[i] * (1 + k * s): return 1, d
        if path[d] <= path[i] * (1 - k * s): return -1, d
    return 0, i + H
I, J = np.nonzero(np.isfinite(L["y"])); pick = R.choice(len(I), 500, replace=False)
ok = sum(label(P[tick[j]].to_numpy(), i, sigma(tick[j], i), tick[j]) == (L["y"][i, j], L["t1"][i, j]) for i, j in zip(I[pick], J[pick])); print("B4 label raw cocok:", ok, "/ 500")
q = pd.read_csv("data/processed/label_distribution.csv"); print("B5 entry train:", q[q.split == "train"].p_upper.min(), "-", q[q.split == "train"].p_upper.max(), "| entry val min:", q[q.split == "val"].n_entry.min())
X, use = F["X"], F["eligible"]; print("B6 inf:", int(np.isinf(X).sum()), "| NaN pada baris layak per fitur maks:", round(float(np.isnan(X[use]).mean(0).max()), 4), F["features"][np.isnan(X[use]).mean(0).argmax()])
rc = X[:, :, list(F["features"]).index("ret_cc")].astype(float); bad = 0
for i in R.choice(np.nonzero(use.any(1))[0], 40, replace=False):
    w = pd.DataFrame(rc[i - C["graph"]["window"] + 1:i + 1]).corr(min_periods=30).to_numpy(copy=True); np.fill_diagonal(w, -9); w[:, ~use[i]] = -9; w = np.nan_to_num(w, nan=-9)
    for j in np.nonzero(use[i])[0]:
        nb = G["neighbors"][i, j]; nb = nb[nb >= 0]; best = np.sort(w[j])[::-1][:len(nb)]; bad += not np.allclose(np.sort(w[j, nb])[::-1], best, atol=1e-5)
print("B7 graph berbeda:", bad)
sets = []
for f in range(1, C["split"]["folds"] + 1):
    S, D = np.load(f"data/processed/split_fold{f}.npz"), np.load(f"data/processed/labels_denoised_fold{f}.npz")
    a, b, te = S["train"], S["val"], S["test"]; sets.append(range(*te))
    for lab in (L, D):
        m = np.isfinite(lab["y"]); assert (lab["t1"][a[0]:a[1]][m[a[0]:a[1]]] < b[0]).all() and (lab["t1"][b[0]:b[1]][m[b[0]:b[1]]] < te[0]).all()
    rows = X[a[0]:b[0]][use[a[0]:b[0]]].astype(float); skip = np.isin(F["features"], ["ara_lock", "arb_lock", "ara_fail", "lim_up", "lim_dn"])
    assert np.allclose(np.nanmean(rows, 0)[~skip], S["mu"][~skip], rtol=1e-3, atol=1e-3 * np.nanstd(rows, 0)[~skip])
print("B8 t1 train < val < test di semua fold, scaler = statistik train: ok | hari test ganda:", sum(map(len, sets)) - len(set().union(*sets)))
