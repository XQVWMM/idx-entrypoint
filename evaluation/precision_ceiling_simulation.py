"""Presisi top-10% yang tersirat dari IC tertentu (D42) -> results/precision_ceiling.csv dan results/precision_ceiling.png.

python -m evaluation.precision_ceiling_simulation
Tiap hari pengembangan fold 1 memakai jumlah saham dan jumlah label -1/0/+1 aslinya. Label = urutan variabel laten;
skor = rho * laten + sqrt(1 - rho^2) * noise. IC dan presisi dihitung dengan fungsi evaluasi yang sama. Periode test tidak dimuat.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.draw_figures import BLUE, CONTEXT, GRID, MUTED, NAMES, STYLE
from training.run_experiments import CONFIG, REGISTRY, RESULTS, load_data, model_config
from training.selective_metrics import ENTRY, best_of_day, daily_ic

RHOS = np.round(np.arange(0, 0.951, 0.05), 2)
REPEATS = 20
TARGETS = [0.5, 0.6, 0.7, 0.8]


def simulate(y, day, rho, rng, share=CONFIG["selective"]["daily_share"]):
    """Satu ulangan: label dibagikan ulang menurut urutan laten di dalam tiap hari, komposisi kelas harian tetap."""
    z = rng.standard_normal(len(y))
    label = np.empty_like(y)
    label[np.lexsort((z, day))] = y[np.lexsort((y, day))]
    p = np.zeros((len(y), 3))
    p[:, ENTRY] = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(y))
    chosen = best_of_day(p, day, share) == ENTRY
    return daily_ic(p, label, day).mean(), (label[chosen] == ENTRY).mean()


def validation_points():
    """IC dan presisi top-10% validasi fold 1 (label dan hyperparameter raw), rata-rata 5 seed terakhir per model."""
    runs = pd.read_csv(REGISTRY).query("fold == 'fold1' and train_labels == 'raw' and hyperparameters == 'raw' and model in @NAMES")
    runs = runs.drop_duplicates(["model", "seed"], keep="last")
    assert (runs.groupby("model").size() == 5).all()
    return runs.groupby("model")[["ic", "daily_best_entry_precision"]].mean()


def main():
    data = load_data("lightgbm", model_config("lightgbm", "raw"), "fold1", "raw")
    sets = {"validation": [data.samples("val")], "development": [data.samples("train"), data.samples("val")]}
    rng, rows = np.random.default_rng(0), []
    for days, parts in sets.items():
        day, _, y = (np.concatenate(a) for a in zip(*parts))
        for rho in RHOS:
            ic, precision = np.array([simulate(y, day, rho, rng) for _ in range(REPEATS)]).T
            rows.append(dict(days=days, rho=rho, ic=ic.mean(), precision=precision.mean(), precision_sd=precision.std(ddof=1), base_rate=(y == ENTRY).mean()))
    curve = pd.DataFrame(rows)
    assert curve.groupby("days").ic.apply(lambda s: s.is_monotonic_increasing).all()
    points = validation_points()
    val = curve[curve.days == "validation"]
    points["simulated_precision"] = np.interp(points.ic, val.ic, val.precision)
    needed = [dict(days=d, rho=np.nan, target_precision=t, ic=np.interp(t, c.precision, c.ic) if c.precision.max() >= t else np.nan) for d, c in curve.groupby("days") for t in TARGETS]
    out = pd.concat([curve, pd.DataFrame(needed), points.reset_index().assign(days="validation_models")], ignore_index=True)
    out.to_csv(RESULTS / "precision_ceiling.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(out.round(4).to_string())

    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.plot(val.ic, 100 * val.precision, color=BLUE, lw=2)
    ax.fill_between(val.ic, 100 * (val.precision - val.precision_sd), 100 * (val.precision + val.precision_sd), color=BLUE, alpha=0.12, lw=0)
    ax.scatter(points.ic, 100 * points.daily_best_entry_precision, s=36, color=CONTEXT, edgecolor="white", linewidth=1.2, zorder=3)
    base = 100 * val.base_rate.iloc[0]
    ax.axhline(base, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.axhline(80, color=MUTED, lw=1.2, ls=(0, (1, 2)))
    ax.annotate(f"Base rate {base:.1f}%", (val.ic.max(), base), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED)
    ax.annotate("80% target", (0, 80), xytext=(4, 4), textcoords="offset points", color=MUTED)
    ax.annotate(f"Trained models\n(IC {points.ic.min():.2f}–{points.ic.max():.2f})", (points.ic.max(), 100 * points.daily_best_entry_precision.max()),
                xytext=(14, 14), textcoords="offset points", color=MUTED, fontsize=9, arrowprops=dict(arrowstyle="-", color=CONTEXT, lw=1))
    ax.grid(color=GRID, lw=0.8)
    ax.set(title="Top-10% entry precision implied by IC (simulation)", xlabel="Mean daily IC", ylabel="Entry precision (%)", xlim=(0, None))
    ax.legend([ax.lines[0]], ["Simulation on validation days (±1 sd)"], frameon=False, loc="upper left")
    fig.savefig(RESULTS / "precision_ceiling.png", dpi=200)


if __name__ == "__main__":
    main()
