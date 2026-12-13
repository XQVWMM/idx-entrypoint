"""Nilai prediksi test yang tersimpan: python -m evaluation.evaluate_test -> results/test/*.csv dan results/TEST_LOG.csv.

Test dibuka di sini, sekali. Menjalankan ulang hanya memeriksa bahwa angkanya sama dengan catatan di TEST_LOG.csv.
Hasil utama = gabungan 5 seed (rata-rata peluang). Aturan sinyal: no_abstention, coverage20 (tau dari validasi fold itu),
daily_best10 dan daily_best20 (10% dan 20% saham terbaik tiap hari). CI 95%: bootstrap blok 10 hari, tanpa koreksi.
significance.csv: semua selisih = A dikurangi B; dm negatif berarti kesalahan A lebih kecil.
"""
import datetime
import hashlib

import numpy as np
import pandas as pd

from evaluation.significance_tests import diebold_mariano, holm
from evaluation.train_final_models import FINAL, GROUP, RUNS, frozen_plan, groups
from preprocess.config import SPEC
from training.compare_seed_ensembles import METRICS, daily, measure
from training.compare_validation_results import DRAWS, block_weights
from training.run_experiments import CONFIG, RESULTS, git_state
from training.selective_metrics import best_of_day, choose_tau, daily_ic, decide, metrics

OUT = RESULTS / "test"
TEST_LOG = RESULTS / "TEST_LOG.csv"
COVERAGE, SHARE = CONFIG["selective"]["target_coverage"], CONFIG["selective"]["daily_share"]
MAIN_RULE = "daily_best10"
LEVELS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def read(run_ids, split):
    """Baris prediksi dan peluang [seed, baris, kelas]."""
    tables = [pd.read_parquet(RESULTS / "runs" / i / f"preds_{split}.parquet") for i in run_ids]
    assert all(t[["date", "ticker"]].equals(tables[0][["date", "ticker"]]) for t in tables)
    return tables[0][["date", "ticker", "y_raw"]], np.stack([t[["p_lower", "p_vertical", "p_upper"]].to_numpy() for t in tables])


def load_group(runs, group, plan):
    """Baris test semua fold, peluang test [seed, baris, kelas], dan peluang validasi tiap fold."""
    rows, p_test, p_val = [], [], {}
    for fold in plan["folds"]:
        chosen = runs[(runs[GROUP] == group).all(axis=1) & (runs.fold == fold)].sort_values("seed")
        assert chosen.seed.tolist() == list(range(plan["seeds"])), (group, fold)
        table, p = read(chosen.run_id, "test")
        rows.append(table.assign(fold=fold))
        p_test.append(p)
        p_val[fold] = read(chosen.run_id, "val")[1]
    return pd.concat(rows, ignore_index=True), np.concatenate(p_test, 1), p_val


def thresholds(rows, p_val, level):
    """tau untuk tiap baris test. p_val: {fold: peluang validasi [baris, kelas]}."""
    return rows.fold.map({fold: choose_tau(p, level) for fold, p in p_val.items()}).to_numpy()


def signals(rows, p, tau):
    """Keputusan tiap aturan untuk semua baris, termasuk yang labelnya belum teramati."""
    day = pd.factorize(rows.date)[0]
    return dict(no_abstention=decide(p), coverage20=decide(p, tau), daily_best10=best_of_day(p, day, SHARE), daily_best20=best_of_day(p, day, 2 * SHARE))


def comparisons(plan):
    """(keluarga, A, B). Holm berlaku di dalam satu keluarga."""
    models, main = plan["compared_models"], ("stgat", "lag_corrected", "lag_corrected")
    yield "ablation", main, ("stgat", "raw", "lag_corrected")
    for variant in ("stgat_no_graph", "stgat_no_gating", "stgat_static_graph", "stgat_basic_features"):
        yield "ablation", main, (variant, *main[1:])
    for labels in ("lag_corrected", "raw"):
        full = ("stgat", labels, labels)
        for model in models:
            if model != "stgat":
                yield f"stgat_vs_baseline_{labels}", full, (model, labels, labels)
            yield f"model_vs_class_prior_{labels}", (model, labels, labels), ("class_prior", labels, labels)
    for model in models:
        yield "denoised_vs_raw_labels", (model, "lag_corrected", "lag_corrected"), (model, "raw", "raw")


def score_group(rows, p_test, p_val):
    """Metrik tiap aturan dan fold: gabungan seed, rata-rata, dan std antar-seed."""
    seen = rows.y_raw.notna().to_numpy()
    y, fold, out = rows.y_raw[seen].to_numpy(int) + 1, rows.fold[seen].to_numpy(), []
    together = (p_test.mean(0), {f: p.mean(0) for f, p in p_val.items()})
    day = pd.factorize(rows.date[seen])[0]
    for source, (p, val) in {"ensemble": together, **{seed: (p_test[seed], {f: v[seed] for f, v in p_val.items()}) for seed in range(len(p_test))}}.items():
        chosen = signals(rows, p, thresholds(rows, val, COVERAGE))
        for part in ["all", *p_val]:
            use = np.ones(len(y), bool) if part == "all" else fold == part
            ic = daily_ic(p[seen][use], y[use], day[use]).mean()
            for rule, pred in chosen.items():
                out.append(dict(rule=rule, fold=part, source=source, ic=ic, **metrics(p[seen][use], y[use], pred=pred[seen][use])))
    table = pd.DataFrame(out).melt(["rule", "fold", "source"], var_name="metric").pivot(index=["rule", "fold", "metric"], columns="source", values="value")
    seeds = table.drop(columns="ensemble").astype(float)
    return pd.DataFrame(dict(ensemble=table.ensemble, seed_mean=seeds.mean(axis=1), seed_std=seeds.std(axis=1))).reset_index()


def coverage_curve(rows, p_test, p_val):
    """Kinerja gabungan seed untuk berbagai coverage: tau dipilih di validasi (threshold), atau saham terbaik tiap hari (daily_best)."""
    seen = rows.y_raw.notna().to_numpy()
    y, fold, p, out = rows.y_raw[seen].to_numpy(int) + 1, rows.fold[seen].to_numpy(), p_test.mean(0), []
    for level in LEVELS:
        tau = thresholds(rows, {f: v.mean(0) for f, v in p_val.items()}, level)
        for rule, pred in dict(threshold=decide(p, tau), daily_best=best_of_day(p, pd.factorize(rows.date)[0], level)).items():
            for part in ["all", *p_val]:
                use = np.ones(len(y), bool) if part == "all" else fold == part
                m = metrics(p[seen][use], y[use], pred=pred[seen][use])
                out.append(dict(rule=rule, target_coverage=level, fold=part, tau=np.nan if part == "all" or rule == "daily_best" else tau[seen][use][0],
                                **{k: m[k] for k in ("coverage", "accuracy", "macro_f1", "entry_precision", "entry_base_rate", "entry_signals", "false_entry_rate")}))
    return pd.DataFrame(out)


def compare(plan, parts):
    """Uji DM pada MSE harian (Holm per keluarga) dan selisih METRICS dengan CI bootstrap. parts: {kelompok: daily(...)}."""
    one = np.ones((1, len(next(iter(parts.values()))[2])))
    weights = block_weights(one.shape[1], DRAWS, np.random.default_rng(0))
    point, boot = ({g: measure(v, w) for g, v in parts.items()} for w in (one, weights))
    rows = []
    for family, a, b in comparisons(plan):
        per_day = parts[a][0].sum((1, 2))
        statistic, p = diebold_mariano((parts[a][-1] - parts[b][-1]) / per_day, SPEC["label"]["horizon"])
        row = dict(family=family, **{f"a_{k}": v for k, v in zip(GROUP, a)}, **{f"b_{k}": v for k, v in zip(GROUP, b)}, dm=statistic, p=p)
        for i, metric in enumerate(METRICS):
            low, high = np.percentile((boot[a] - boot[b])[i], [2.5, 97.5])
            if metric == "mse" or b[0] != "class_prior":  # class_prior memberi nilai sama untuk semua saham
                row |= {metric: (point[a] - point[b])[i, 0], f"{metric}_ci_low": low, f"{metric}_ci_high": high}
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("family", kind="stable")
    table.insert(table.columns.get_loc("p") + 1, "p_holm", table.groupby("family").p.transform(holm))
    intervals = []
    for group in parts:
        values = dict(zip(METRICS, boot[group])) | {"selective_gain": boot[group][METRICS.index("entry_gap_coverage20")] - boot[group][METRICS.index("entry_gap")]}
        centre = dict(zip(METRICS, point[group][:, 0]))
        centre["selective_gain"] = centre["entry_gap_coverage20"] - centre["entry_gap"]
        for metric, drawn in values.items():
            low, high = np.percentile(drawn, [2.5, 97.5])
            intervals.append(dict(zip(GROUP, group)) | dict(metric=metric, ensemble=centre[metric], ci_low=low, ci_high=high))
    return table, pd.DataFrame(intervals)


def log_opening(scores):
    """Satu baris per kelompok saat test pertama kali dibuka; setelah itu hanya pemeriksaan."""
    whole = scores[scores.fold == "all"]
    wanted = pd.concat([whole[(whole.rule == "no_abstention") & whole.metric.isin(["macro_f1", "entry_precision", "entry_base_rate", "auc_ovr", "mse", "ic"])],
                        whole[(whole.rule == MAIN_RULE) & (whole.metric == "entry_precision")].assign(metric=f"{MAIN_RULE}_entry_precision")])
    table = wanted.pivot(index=GROUP, columns="metric", values="ensemble").astype(float).round(6).reset_index()
    if TEST_LOG.exists():
        pd.testing.assert_frame_equal(pd.read_csv(TEST_LOG)[table.columns], table, check_names=False, check_exact=False, atol=1e-6)
        return print("angka sama dengan TEST_LOG.csv; tidak ada pembukaan baru")
    table.insert(0, "opened_at", f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    table["git_commit"], table["final_yaml_sha256"] = git_state(), hashlib.sha256(FINAL.read_bytes()).hexdigest()
    table.to_csv(TEST_LOG, index=False, lineterminator="\n")


def main():
    plan, runs = frozen_plan(), pd.read_csv(RUNS)
    parts, scores, curves, first = {}, [], [], None
    for group in groups(plan):
        rows, p_test, p_val = load_group(runs, list(group), plan)
        first = rows if first is None else first
        assert rows.equals(first), group
        seen = rows.y_raw.notna().to_numpy()
        tau, p = thresholds(rows, {f: v.mean(0) for f, v in p_val.items()}, COVERAGE), p_test.mean(0)
        parts[group] = daily(p[seen], rows.y_raw[seen].to_numpy(int) + 1, pd.factorize(rows.date[seen], sort=True)[0], tau[seen], signals(rows, p, tau)[MAIN_RULE][seen])
        scores.append(score_group(rows, p_test, p_val).assign(**dict(zip(GROUP, group))))
        curves.append(coverage_curve(rows, p_test, p_val).assign(**dict(zip(GROUP, group))))
    OUT.mkdir(exist_ok=True)
    significance, intervals = compare(plan, parts)
    scores = pd.concat(scores, ignore_index=True)
    for name, table in dict(metrics=scores, precision_coverage=pd.concat(curves, ignore_index=True), significance=significance, confidence_intervals=intervals).items():
        table[[*[c for c in GROUP if c in table], *[c for c in table if c not in GROUP]]].to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")
    log_opening(scores)
    print(scores[(scores.fold == "all") & scores.metric.isin(["macro_f1", "entry_precision", "entry_base_rate", "false_entry_rate", "auc_ovr", "ic"])].pivot(index=[*GROUP, "rule"], columns="metric", values="ensemble").astype(float).round(4).to_string())
    print(significance.drop(columns=[c for c in significance if "_ci_" in c]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
