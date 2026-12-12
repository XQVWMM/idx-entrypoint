import io, zipfile, numpy as np, pandas as pd, sys
sys.path.insert(0, ".")
p = pd.read_parquet("data/interim/panel.parquet"); cal = p.index.get_level_values("date").unique()
z = zipfile.ZipFile("data/raw/idx_github/Dataset-Saham-IDX.zip"); names = {n.rsplit("/", 1)[-1][:-4]: n for n in z.namelist() if "/Saham/Semua/" in n}
total = {}
for t in p.index.get_level_values("ticker").unique():
    if t not in names: continue
    b = pd.read_csv(io.BytesIO(z.read(names[t]))); b.index = pd.to_datetime(b.date.str[:10]); b = b[(b.index >= cal[0]) & (b.index <= "2025-02-21") & (b.volume > 0)]
    j = b.join(p.close.xs(t, level="ticker").rename("panel")); d = j[j.panel != j.close]
    for x in d.index: total.setdefault(str(x.date()), []).append(t)
print("close BEI != panel, semua saham:", {k: len(v) for k, v in total.items()})
v = p[p.valid].reset_index(); g = v.groupby("ticker").volume; s = v[(v.volume == g.shift()) & (v.volume == g.shift(2))]; print(s[["date", "ticker", "close", "volume", "member"]].to_string())
from preprocess.config import SPEC
from preprocess.price_autoencoder import denoise
from preprocess.walk_forward_split import folds
F = np.load("data/processed/features.npz"); P, ok, use = F["price"], F["valid"], F["eligible"]; f = folds(pd.DatetimeIndex(F["dates"]), SPEC["split"], 10)[0]
D, _ = denoise(P, ok, use, f["train_span"], f["test"][0], SPEC["denoiser"]); a, b = f["train"]
lp, ld = np.log(P), np.log(D); m = use[a:b]
print("selisih |log| median:", round(float(np.nanmedian(np.abs(ld - lp)[a:b][m])), 4))
for k in range(4): print(f"korelasi return 5 hari denoised(t) dengan raw(t-{k}):", round(float(pd.Series((ld[a:b] - ld[a-5:b-5])[m]).corr(pd.Series((lp[a-k:b-k] - lp[a-k-5:b-k-5])[m]))), 3))
