"""Gambar hasil test untuk Bab 4: python -m evaluation.draw_figures -> results/test/figures/*.png.

Semua angka berasal dari tabel di results/test/ untuk label lag_corrected. Teks di gambar berbahasa Inggris mengikuti naskah.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.evaluate_test import MAIN_RULE, OUT as TABLES

MAIN = dict(train_labels="lag_corrected", hyperparameters="lag_corrected")
NAMES = dict(stgat="ST-GAT", master="MASTER", gat_lstm="GAT-LSTM", tft="TFT", transformer="Transformer", lstm="LSTM", lightgbm="LightGBM")
BLUE, ORANGE, AQUA, CONTEXT, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#191919", "#666666", "#e6e6e6"
STYLE = {"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
         "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round"}


def load(name, **want):
    table = pd.read_csv(TABLES / f"{name}.csv")
    return table[(table[list(want)] == pd.Series(want)).all(axis=1)]


def precision_by_coverage():
    table = load("precision_coverage", rule="daily_best", fold="all", **MAIN)
    curves = 100 * table.pivot(index="target_coverage", columns="model", values="entry_precision")[[m for m in NAMES if m in set(table.model)]]
    curves.index = 100 * curves.index
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.plot(curves.drop(columns="stgat"), color=CONTEXT, lw=1.5)
    ax.plot(curves.stgat, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    base = 100 * table.entry_base_rate.iloc[0]
    ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.annotate(f"Base rate {base:.1f}%", (1, base), xytext=(0, -5), textcoords="offset points", va="top", color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set(title="Entry precision by daily selection size", xlabel="Stocks selected each day (% of eligible stocks, log scale)", ylabel="Entry precision (%)")
    ax.legend([ax.lines[-2], ax.lines[0]], ["ST-GAT", "Other models"], frameon=False, loc="upper right")
    return fig


def success_rate():
    """Dua panel berskala sendiri: bagian sinyal yang mencapai target, dan hasil bersih per transaksi."""
    table = load("signal_success", rule=MAIN_RULE, **MAIN)
    order = [m for m in reversed(NAMES) if m in set(table.model)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(order) + 1.7), sharey=True, layout="constrained")
    for ax, measure, scale, title, label in ((axes[0], "target", 100, "Profit target reached first", "% of signals"), (axes[1], "net", 1, "Net return per trade", "% after costs")):
        part = table[table.measure == measure].set_index("model").loc[order]
        ax.hlines(range(len(order)), scale * part.ci_low, scale * part.ci_high, color=BLUE, lw=2)
        own = ax.scatter(scale * part.value, range(len(order)), s=56, color=BLUE, ec="white", lw=1.2, zorder=3)
        random = ax.scatter(scale * part.random, range(len(order)), s=56, color=ORANGE, marker="D", ec="white", lw=1.2, zorder=3)
        mark = 80 if measure == "target" else 0
        ax.axvline(mark, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.annotate("80% goal" if measure == "target" else "Break-even", (mark, 1), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points", va="top", color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set(title=title, xlabel=label, ylim=(-0.6, len(order) - 0.1))
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order], color=INK)
    fig.legend([own, random], ["Model signals (95% CI)", "Buying at random"], frameon=False, loc="outside lower center", ncols=2)
    return fig


def equity_curves():
    table = pd.read_csv(TABLES / "equity_curves.csv", index_col="date", parse_dates=True)
    key = "/".join(["stgat", *MAIN.values(), MAIN_RULE])
    curves = {"ST-GAT, thesis exit rule": (f"{key}/label", BLUE), "ST-GAT, near-target exit rule": (f"{key}/success", ORANGE), "Buy and hold": ("buy_and_hold", AQUA)}
    fig, ax = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
    for name, (column, color) in curves.items():
        ax.plot(100 * table[column], color=color, lw=2, label=name)
    ax.axhline(100, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.set(title="Portfolio value after costs", ylabel="Start = 100")
    ax.legend(frameon=False, loc="best")
    return fig


def main():
    folder = TABLES / "figures"
    folder.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for draw in (precision_by_coverage, success_rate, equity_curves):
            fig = draw()
            fig.savefig(folder / f"{draw.__name__}.png", dpi=220, facecolor="white", metadata={"Software": None})
            plt.close(fig)


if __name__ == "__main__":
    main()
