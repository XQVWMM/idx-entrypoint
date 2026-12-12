"""Entry point: python -m preprocess.run_preprocessing --stage {data,label,features,graph,inner,all}."""
import argparse
import json

import numpy as np
import pandas as pd

from preprocess.config import OUT, PANEL, SPEC
from preprocess.correlation_graph import dynamic_graph, static_correlation
from preprocess import build_price_panel, compare_price_sources, convert_raw_to_csv, download_raw_data
from preprocess.build_price_panel import band_widths
from preprocess.extended_features import extended_features, load_flow
from preprocess.price_autoencoder import denoise, lag_corrected_path
from preprocess.technical_features import eligible, features
from preprocess.triple_barrier_label import triple_barrier, uniqueness, wide
from preprocess.walk_forward_split import folds, scaler

LB = SPEC["label"]
STAGES = ["data", "label", "features", "graph", "inner"]


def arrays():
    """Panel sebagai array [hari x saham], plus fitur dan mask sampel yang memenuhi syarat."""
    panel = pd.read_parquet(PANEL)
    feat = features(panel, LB["vol_lambda"])
    P = wide(panel.assign(P=panel.close * panel.adj), "P")
    dates, tickers = P.index, P.columns
    assert panel.index.equals(pd.MultiIndex.from_product([dates, tickers]).set_names(["date", "ticker"])) and feat.index.equals(panel.index)
    grid = lambda s: s.to_numpy().reshape(len(dates), len(tickers))
    use = grid(eligible(panel, SPEC["data"]["l_min"], SPEC["data"]["min_median_value"]))
    use &= ((dates >= SPEC["data"]["start"]) & (dates <= SPEC["data"]["end"]))[:, None]
    return dict(dates=dates, tickers=tickers, feat=feat, use=use, close=grid(panel.close), valid=grid(panel.valid), price=P.to_numpy(), high=grid(panel.high * panel.adj), low=grid(panel.low * panel.adj),
                sigma=grid(feat.ewma_vol), returns=grid(feat.ret_cc))


def label(a, price, path=None):
    y, t1 = triple_barrier(price, a["sigma"], LB["k_up"], LB["k_dn"], LB["horizon"], a["valid"] & np.isfinite(price), path)
    y[~a["use"]] = np.nan
    return y, t1


def lag_corrected_label(a, net, train_end, upto):
    """Label latih terdenoise tanpa efek keterlambatan filter. Hanya sampel train, dan hanya harga sebelum `upto` (awal validasi)."""
    y, t1 = label(a, a["price"], lag_corrected_path(a["price"], a["valid"], net, SPEC["denoiser"]["window_q"], upto))
    u = uniqueness(y, t1)
    y[train_end:] = np.nan
    return dict(y=y, t1=t1, uniqueness=u)


def stage_data():
    download_raw_data.main()
    convert_raw_to_csv.main()
    build_price_panel.main()
    compare_price_sources.main()


def stage_label():
    a = arrays()
    dates, price = a["dates"], a["price"]
    OUT.mkdir(parents=True, exist_ok=True)
    y, t1 = label(a, price)
    u = uniqueness(y, t1)
    r, c = np.nonzero(np.isfinite(y))
    hit = pd.Series(y[r, c]).map({1: "upper", -1: "lower", 0: "vertical"})
    pd.DataFrame(dict(t0=dates[r], ticker=a["tickers"][c], t1=dates[t1[r, c]], barrier_hit=hit, y_raw=y[r, c].astype(int), sigma=a["sigma"][r, c],
                      ret=price[t1[r, c], c] / price[r, c] - 1, uniqueness=u[r, c])).to_parquet(OUT / "labels_raw.parquet", index=False)
    np.savez_compressed(OUT / "labels_raw.npz", y=y, t1=t1, uniqueness=u)
    arb = band_widths(dates[r], a["close"][r, c])[1]
    wide_lower = LB["k_dn"] * a["sigma"][r, c] > arb
    era = np.select([dates[r] < "2023-06-05", dates[r] < "2023-09-04", dates[r] < "2025-04-08"], ["ARB 7%", "ARB 15% (2023)", "simetris"], "ARB 15% (2025-)")
    q = pd.DataFrame(dict(era=era, lebih_lebar=wide_lower)).groupby("era").lebih_lebar.agg(label="size", barrier_bawah_lebih_lebar_dari_ARB="sum", proporsi="mean").round(4)
    q.loc["semua"] = [len(r), wide_lower.sum(), round(wide_lower.mean(), 4)]
    q["tie_satu_bar"] = 0  # sentuhan diukur pada satu harga (penutupan), jadi dua barrier tidak mungkin tersentuh bersamaan
    q.to_csv(OUT / "barrier_vs_arb.csv", lineterminator="\n")
    print(q.to_string())
    dist, meta = [], []
    for f in folds(dates, SPEC["split"], LB["horizon"]):
        tr, te = f["train"], f["test"]
        smooth, net = denoise(price, a["valid"], a["use"], f["train_span"], te[0], SPEC["denoiser"])
        corrected = lag_corrected_label(a, net, tr[1], f["val"][0])
        np.savez_compressed(OUT / f"labels_lag_corrected_fold{f['fold']}.npz", **corrected)
        yd, t1d = label(a, smooth)
        yd[te[0]:] = np.nan  # label terdenoise hanya untuk latih/validasi; test selalu dinilai dengan label raw
        np.savez_compressed(OUT / f"labels_denoised_fold{f['fold']}.npz", y=yd, t1=t1d, uniqueness=uniqueness(yd, t1d))
        for split in ("train", "val", "test"):
            lo, hi = f[split]
            for kind, lab in (("raw", y), ("denoised", yd), ("lag_corrected", corrected["y"])):
                q = lab[lo:hi][np.isfinite(lab[lo:hi])]
                if len(q):
                    dist.append(dict(fold=f["fold"], split=split, label=kind, n=len(q), n_entry=int((q == 1).sum()),
                                     **{n: round((q == v).mean(), 4) for n, v in (("p_upper", 1), ("p_vertical", 0), ("p_lower", -1))}))
        both = np.isfinite(yd[slice(*tr)]) & np.isfinite(y[slice(*tr)])
        meta.append(dict(fold=f["fold"], **{n: [str(dates[f[n][0]].date()), str(dates[f[n][1] - 1].date())] for n in ("train", "val", "test")},
                         label_train_berubah_oleh_denoiser=round(float((yd[slice(*tr)] != y[slice(*tr)])[both].mean()), 4)))
    pd.DataFrame(dist).to_csv(OUT / "label_distribution.csv", index=False, lineterminator="\n")
    (OUT / "folds.json").write_text(json.dumps(meta, indent=1), newline="\n")
    print(pd.DataFrame(dist).to_string(), "\nrata-rata uniqueness:", round(np.nanmean(u), 4))


def stage_features():
    a, count = arrays(), SPEC["features"]
    basic = {name: column.to_numpy().reshape(a["use"].shape) for name, column in a["feat"].items()}
    extended = extended_features(basic, a["high"], a["low"], a["price"], load_flow(a["dates"], a["tickers"]), a["use"])
    assert (len(basic), len(extended)) == (count["count"], count["extended_count"])
    names, X = np.array([*basic, *extended]), np.stack([*basic.values(), *extended.values()], -1).astype("float32")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features.npz", X=X, eligible=a["use"], valid=a["valid"], price=a["price"], sigma=a["sigma"],
                        dates=a["dates"].values.astype("datetime64[D]"), tickers=a["tickers"].to_numpy(str), features=names.astype(str))
    for f in folds(a["dates"], SPEC["split"], LB["horizon"]):
        mu, sd = scaler(X, a["use"], f["train_span"], names)
        np.savez_compressed(OUT / f"split_fold{f['fold']}.npz", mu=mu, sd=sd, train=f["train"], val=f["val"], test=f["test"])
    print("fitur", X.shape)


def stage_graph():
    a, g = arrays(), SPEC["graph"]
    neighbors, weights = dynamic_graph(a["returns"], a["use"], g["window"], g["min_overlap"], g["max_neighbors"])
    static = [static_correlation(a["returns"], f["train_span"], g["min_overlap"]) for f in folds(a["dates"], SPEC["split"], LB["horizon"])]
    np.savez_compressed(OUT / "graph.npz", neighbors=neighbors, correlation=weights, static_correlation=np.stack(static))
    found = (neighbors >= 0).sum(2)[a["use"]]
    print("graph", neighbors.shape, "- saham-hari dengan tetangga lengkap:", round(float((found == g["max_neighbors"]).mean()), 4), "- tanpa tetangga:", int((found == 0).sum()))


def stage_inner():
    """Fold dalam untuk tuning (Bab 3.6): validasinya 126 hari terakhir train span fold 1, dengan denoiser dan scaler sendiri."""
    a, s = arrays(), SPEC["split"]
    first = folds(a["dates"], s, LB["horizon"])[0]
    begin, end = first["train_span"]
    val, cut = end - s["val"], LB["horizon"] + s["embargo"]
    smooth, net = denoise(a["price"], a["valid"], a["use"], (begin, val), end, SPEC["denoiser"])
    np.savez_compressed(OUT / "labels_lag_corrected_inner1.npz", **lag_corrected_label(a, net, val - cut, val))
    y, t1 = label(a, smooth)
    y[end:] = np.nan
    np.savez_compressed(OUT / "labels_denoised_inner1.npz", y=y, t1=t1, uniqueness=uniqueness(y, t1))
    f = np.load(OUT / "features.npz")
    mu, sd = scaler(f["X"], a["use"], (begin, val), f["features"])
    np.savez_compressed(OUT / "split_inner1.npz", mu=mu, sd=sd, train=(begin, val - cut), val=(val, end - cut), test=(end, end),
                        static_correlation=static_correlation(a["returns"], (begin, val), SPEC["graph"]["min_overlap"]))
    print("fold dalam: train", a["dates"][begin].date(), "-", a["dates"][val - cut - 1].date(), "| val", a["dates"][val].date(), "-", a["dates"][end - cut - 1].date())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    stage = ap.parse_args().stage
    for name in STAGES if stage == "all" else [stage]:
        globals()["stage_" + name]()
