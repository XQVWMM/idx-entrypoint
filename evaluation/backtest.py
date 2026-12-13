"""Backtest sinyal entry di periode test: python -m evaluation.backtest -> results/test/backtest.csv dan equity_curves.csv.

- Sinyal dihitung setelah penutupan hari t; beli di pembukaan t+1. Saham yang hari itu tidak diperdagangkan dilewati.
- Jual di pembukaan setelah penutupan pertama yang menyentuh barrier hari t, paling lambat setelah penutupan t+H.
- Modal dibagi ke H rekening bergiliran: satu rekening untuk sinyal satu hari, dibagi rata antarsinyal, bebas lagi H hari kemudian.
- Hanya posisi beli, tanpa utang, tanpa bunga kas (Sharpe dengan suku bunga nol). Harga disesuaikan untuk split dan dividen.
- Pembanding: sinyal acak dengan jumlah sama tiap hari, dan beli-tahan rata semua saham yang memenuhi syarat di awal tiap fold.
- exit: "label" = barrier label tesis; "success" = target dekat dan batas rugi jauh (configs/evaluation.yaml), hanya untuk sinyal utama.
"""
import numpy as np
import pandas as pd
import yaml

from evaluation.evaluate_test import COVERAGE, MAIN_RULE, OUT as TABLES, load_group, signals as decisions, thresholds
from evaluation.train_final_models import GROUP, RUNS, frozen_plan, groups
from preprocess.config import OUT, PANEL, ROOT, SPEC
from preprocess.triple_barrier_label import wide
from training.selective_metrics import ENTRY

LABEL = SPEC["label"]
RULES = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf8"))


def market():
    """Harga disesuaikan, mask, dan sigma sebagai array [hari x saham]. open NaN = tidak diperdagangkan."""
    panel, f = pd.read_parquet(PANEL), np.load(OUT / "features.npz")
    opening = wide(panel.assign(open=panel.open.fillna(panel.close) * panel.adj), "open").loc[f["dates"], f["tickers"]].to_numpy()
    return dict(dates=pd.DatetimeIndex(f["dates"]), tickers=f["tickers"], eligible=f["eligible"], sigma=f["sigma"],
                open=np.where(f["valid"], opening, np.nan), close=np.where(f["valid"], f["price"], np.nan))


def trades(m, buy_cost=0.0, sell_cost=0.0, horizon=LABEL["horizon"], k_up=LABEL["k_up"], k_dn=LABEL["k_dn"]):
    """Nilai 1 rupiah yang dipasang pada sinyal (t, saham); NaN = tidak terbeli.

    value[s-1]: di penutupan t+s; final: setelah dijual; held: jumlah penutupan selama dipegang; barrier_return: penutupan t ke penutupan pemicu jual.
    """
    (T, N), close = m["close"].shape, m["close"]
    last = pd.DataFrame(close).ffill().to_numpy()
    # shortcut: uang dari saham yang tersuspensi dianggap kembali sesuai jadwal (34 dari 114.008 saham-hari); simulasikan per posisi bila suspensi sering terjadi
    sale = pd.DataFrame(np.vstack([m["open"], last[-1:]])).bfill().to_numpy()
    up, down = close * (1 + k_up * m["sigma"]), close * (1 - k_dn * m["sigma"])
    row, column = np.arange(T)[:, None], np.arange(N)
    later = lambda a, s: a[np.minimum(row + s, len(a) - 1), column]
    held = np.full((T, N), horizon)
    for s in range(horizon - 1, 0, -1):
        ahead = np.where(row + s < T, later(close, s), np.nan)
        held[(ahead >= up) | (ahead <= down)] = s
    entry = np.where(row + 1 < T, later(m["open"], 1), np.nan)
    units = 1 / (entry * (1 + buy_cost))
    final = later(sale, held + 1) * (1 - sell_cost) * units
    value = np.stack([np.where(s <= held, later(last, s) * units, final) for s in range(1, horizon + 1)])
    return dict(value=value, final=final, held=held, barrier_return=later(last, held) / close - 1)


def rotate(value, final):
    """Nilai gabungan H rekening bergiliran di penutupan tiap hari, modal awal 1 di hari pertama.

    value [..., hari sinyal, H] dan final [..., hari sinyal]: rata-rata antarsinyal hari itu; 1 bila tidak ada sinyal.
    """
    T, H = value.shape[-2:]
    curve = np.ones((*value.shape[:-2], H, T))
    for j in range(H):
        capital = np.ones(value.shape[:-2])
        for t in range(j, T - 1, H):
            width = min(H, T - 1 - t)
            curve[..., j, t + 1:t + 1 + width] = capital[..., None] * value[..., t, :width]
            capital = capital * final[..., t]
    return curve.mean(-2)


def performance(curve, years):
    daily = curve[..., 1:] / curve[..., :-1] - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpe = daily.mean(-1) / daily.std(-1, ddof=1) * np.sqrt(daily.shape[-1] / years)
    return dict(total_return=curve[..., -1] - 1, annual_return=curve[..., -1] ** (1 / years) - 1, sharpe=sharpe,
                max_drawdown=(curve / np.maximum.accumulate(curve, -1) - 1).min(-1))


def signal_average(signal, values):
    """Rata-rata `values` antarsinyal tiap hari; sinyal yang tidak terbeli dan hari tanpa sinyal tetap kas (1)."""
    n = signal.sum(1)
    return np.where(n > 0, np.where(signal, np.nan_to_num(values, nan=1.0), 0).sum(-1) / np.maximum(n, 1), 1.0)


def random_signals(per_day, eligible, trade, years, draws, rng):
    """Hasil per sinyal dan Sharpe untuk sinyal acak; per_day [strategi, hari]. Keluaran [undian, strategi]."""
    day, index = np.arange(per_day.shape[1]), np.maximum(per_day, 1) - 1
    values = np.nan_to_num(np.concatenate([trade["value"], trade["final"][None]]), nan=1.0)
    result, sharpe = [], []
    for _ in range(draws):
        order = np.where(eligible, rng.random(eligible.shape), 2).argsort(1)
        total = np.take_along_axis(values, order[None], 2).cumsum(2)
        average = np.where(per_day > 0, total[:, day, index] / (index + 1), 1.0)
        result.append((per_day * (average[-1] - 1)).sum(1) / np.maximum(per_day.sum(1), 1))
        sharpe.append(performance(rotate(np.moveaxis(average[:-1], 0, -1), average[-1]), years)["sharpe"])
    return np.stack(result), np.stack(sharpe)


def buy_and_hold(m, starts, buy_cost, sell_cost):
    """Saham yang memenuhi syarat di awal fold dibeli rata di pembukaan berikutnya; biaya hanya untuk bagian yang berubah."""
    last, T = pd.DataFrame(m["close"]).ffill().to_numpy(), len(m["dates"])
    units, curve = np.zeros(last.shape[1]), np.ones(T)
    for start, stop in zip(starts, [*starts[1:], T - 1]):
        price = np.where(np.isfinite(m["open"][start + 1]), m["open"][start + 1], last[start])
        held = units * np.nan_to_num(price)
        total = held.sum() or 1.0
        chosen = m["eligible"][start] & np.isfinite(m["open"][start + 1])
        want = total * chosen / chosen.sum()
        cost = buy_cost * np.maximum(want - held, 0).sum() + sell_cost * np.maximum(held - want, 0).sum()
        units = np.where(chosen, want * (1 - cost / total) / price, 0)
        curve[start + 1:stop + 1] = np.nansum(units * last[start + 1:stop + 1], 1)
    return curve


def signal_grid(m, rows, pred):
    """Sinyal entry sebagai array [hari x saham]."""
    grid = np.zeros(m["close"].shape, bool)
    grid[m["dates"].get_indexer(rows.date), pd.Index(m["tickers"]).get_indexer(rows.ticker)] = pred == ENTRY
    return grid


def saved_signals(plan, m):
    """Nama dan sinyal [strategi, hari, saham] dari prediksi test yang tersimpan, serta indeks hari pertama tiap fold dan akhir test."""
    runs, grids, names = pd.read_csv(RUNS), [], []
    for group in groups(plan):
        rows, p_test, p_val = load_group(runs, list(group), plan)
        for rule, pred in decisions(rows, p_test.mean(0), thresholds(rows, {f: v.mean(0) for f, v in p_val.items()}, COVERAGE)).items():
            grids.append(signal_grid(m, rows, pred))
            names.append(dict(zip(GROUP, group)) | dict(rule=rule))
    starts = m["dates"].get_indexer(rows.groupby("fold", sort=False).date.min()).tolist()
    return names, np.stack(grids), starts, int(m["dates"].get_indexer([rows.date.max()])[0]) + 1


def summary(name, signal, trade, years):
    """Baris tabel dan kurva nilai satu strategi."""
    bought, horizon = signal & np.isfinite(trade["final"]), len(trade["value"])
    curve = rotate(np.stack([signal_average(signal, v) for v in trade["value"]], -1), signal_average(signal, trade["final"]))
    net = trade["final"][bought] - 1
    return name | dict(signals=int(signal.sum()), trades=int(bought.sum()), hit_rate=(net > 0).mean() if len(net) else np.nan,
                       barrier_return_per_signal=trade["barrier_return"][bought].mean() if len(net) else np.nan, return_per_signal=net.sum() / signal.sum() if signal.any() else np.nan,
                       invested_share=(np.where(bought, trade["held"], 0).sum(1) / np.maximum(signal.sum(1), 1)).mean() / horizon, **performance(curve, years)), curve


def main():
    plan, m = frozen_plan(), market()
    names, signals, starts, stop = saved_signals(plan, m)
    period = slice(starts[0], stop)
    costs, dates, signals = RULES["backtest"], m["dates"][period], signals[:, period]
    m = {k: v if k == "tickers" else v[:stop] for k, v in m.items()}
    years = (dates[-1] - dates[0]).days / 365.25
    main_signals = [i for i, name in enumerate(names) if name["rule"] == MAIN_RULE]
    exits = {"label": ({}, range(len(names))), "success": (RULES["success_rule"], main_signals)}
    table, curves = [], {}
    for multiplier in costs["multipliers"]:
        buy, sell = costs["buy"] * multiplier, costs["sell"] * multiplier
        for exit_name, (rule, chosen) in exits.items():
            trade = {k: v[..., period, :] for k, v in trades(m, buy, sell, **rule).items()}
            rows = []
            for i in chosen:
                row, curve = summary(names[i] | {"exit": exit_name}, signals[i], trade, years)
                rows.append(row | dict(cost_multiplier=multiplier))
                if multiplier == 1:
                    curves["/".join([*names[i].values(), exit_name])] = curve
            if multiplier == 1:
                drawn = random_signals(signals[list(chosen)].sum(2), m["eligible"][period], trade, years, costs["random_draws"], np.random.default_rng(0))
                for row, result, sharpe in zip(rows, *(d.T for d in drawn)):
                    if row["signals"]:
                        row |= {f"random_{k}": d.mean() for k, d in (("return_per_signal", result), ("sharpe", sharpe))}
                        row |= {f"p_random_{k}": (1 + (d >= row[k]).sum()) / (1 + len(d)) for k, d in (("return_per_signal", result), ("sharpe", sharpe))}
            table += rows
        hold = buy_and_hold(m, starts, buy, sell)[period]
        table.append(dict(model="buy_and_hold", cost_multiplier=multiplier, **performance(hold, years)))
        if multiplier == 1:
            curves["buy_and_hold"] = hold
    table = pd.DataFrame(table)
    TABLES.mkdir(exist_ok=True)
    table.to_csv(TABLES / "backtest.csv", index=False, float_format="%.6f", lineterminator="\n")
    pd.DataFrame(curves, index=dates.rename("date")).to_csv(TABLES / "equity_curves.csv", float_format="%.6f", lineterminator="\n")
    print(table[table.cost_multiplier == 1].drop(columns="cost_multiplier").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
