"""Data mentah -> panel harian bersih (satu baris per saham per hari bursa).

Sumber: s.d. 2025-02-21 data resmi BEI (repo GitHub wildangunawan/Dataset-Saham-IDX), sesudahnya Yahoo Finance.
Hari tanpa perdagangan (volume 0 / suspensi) -> valid=False dan harga NaN; tidak ada forward-fill.
"""
import json

import numpy as np
import pandas as pd

from preprocess.config import PANEL, RAW, ROOT, SPEC
from preprocess.download_raw_data import idx_prices

IDX_END = pd.Timestamp("2025-02-21")

# Right issue setelah IDX_END. Faktor = harga teoretis / harga cum.
# Yahoo hanya menyesuaikan beberapa hari sebelum ex-date (bukan seluruh sejarah), jadi hari itu dikembalikan ke harga asli.
# ENRG: 2:1 @Rp310, jadwal awal cum 13 Agu 2026 (batal), jadwal final cum 2 Okt / ex 5 Okt 2026.
# PANI: 50.831:3.646 @Rp12.975, cum 8 Des / ex 9 Des 2025.
RIGHTS = {"ENRG": ("2026-10-05", (2 * 1440 + 310) / 3 / 1440),
          "PANI": ("2025-12-09", (50831 * 13900 + 3646 * 12975) / 54477 / 13900)}
YAHOO_PARTIAL = [("ENRG", "2026-08-11", "2026-08-13", (2 * 1265 + 310) / 3 / 1265),
                 ("ENRG", "2026-09-28", "2026-10-02", RIGHTS["ENRG"][1]),
                 ("PANI", "2025-12-01", "2025-12-08", RIGHTS["PANI"][1])]

# BBCA dan INTP: 9 Des 2020 libur Pilkada. KSEI memajukan ex-date ke 8 Des 2020 (KSEI-23594 dan KSEI-23595/JKU/1220); Yahoo masih memakai jadwal lama.
EX_DATE_FIX = {pd.Timestamp("2020-12-09"): pd.Timestamp("2020-12-08")}


def tick_size(p):
    p = np.asarray(p, float)
    return np.select([p < 200, p < 500, p < 2000, p < 5000], [1.0, 2.0, 5.0, 10.0], 25.0)


def band_widths(date, ref):
    """Lebar batas auto-rejection (ARA, ARB) untuk papan utama/pengembangan/ekonomi baru, sebagai fraksi harga acuan."""
    date, ref = pd.DatetimeIndex(date), np.asarray(ref, float)
    up = np.where(ref <= 200, 0.35, np.where(ref <= 5000, 0.25, 0.20))
    dn = np.select([date < "2023-06-05", date < "2023-09-04", date < "2025-04-08"], [0.07, 0.15, up], 0.15)
    penny = (date >= "2026-09-28") & (ref <= 10)  # Rp1-10: +/- Rp1
    return np.where(penny, 1 / ref, up), np.where(penny, 1 / ref, dn)


def price_limits(date, ref):
    """Harga ARA dibulatkan ke bawah dan ARB ke atas ke fraksi yang berlaku; lantai Rp50 sampai 25 Sep 2026, lalu Rp1."""
    up, dn = band_widths(date, ref)
    hi, lo = ref * (1 + up), ref * (1 - dn)
    hi = np.floor(hi / tick_size(hi) + 1e-9) * tick_size(hi)
    lo = np.ceil(lo / tick_size(lo) - 1e-9) * tick_size(lo)
    return hi, np.maximum(lo, np.where(pd.DatetimeIndex(date) < "2026-09-28", 50, 1))


def membership(calendar):
    """Keanggotaan IDX80 point-in-time: DataFrame bool [hari x saham]."""
    events = json.loads((RAW / "index/idx80_events.json").read_text(encoding="utf8"))["events"]
    first = set(events[0]["full"].split())
    # komposisi Januari 2021 = daftar Februari 2021 dibalik satu evaluasi
    current = (first - set(events[0]["in"].split())) | set(events[0]["out"].split())
    initial, out, everyone = set(current), {}, set(current)
    for e in events:
        i, o = set(e["in"].split()), set(e["out"].split())
        assert (not i & current or e is events[0]) and o <= current, f"rantai putus {e['eff']}"
        current = (current - o) | i
        assert len(current) == 80 and ("full" not in e or set(e["full"].split()) == current), e["eff"]
        out[pd.Timestamp(e["eff"])] = set(current)
        everyone |= i
    m = pd.DataFrame(False, index=calendar, columns=sorted(everyone))
    m.loc[:, sorted(initial)] = True
    for eff, members in out.items():
        m.loc[m.index >= eff] = [c in members for c in m.columns]
    return m


def _yahoo(path):
    r = json.loads(path.read_text())["chart"]["result"][0]
    to_day = lambda s: (pd.to_datetime(s, unit="s") + pd.Timedelta(hours=7)).normalize()
    y = pd.DataFrame(r["indicators"]["quote"][0], index=to_day(r["timestamp"]))[["open", "high", "low", "close", "volume"]]
    ev = r.get("events", {})
    series = lambda kind, val: pd.Series([val(x) for x in ev.get(kind, {}).values()], dtype=float,
                                         index=pd.DatetimeIndex([to_day(x["date"]) for x in ev.get(kind, {}).values()]))
    split = series("splits", lambda x: x["denominator"] / x["numerator"])
    div = series("dividends", lambda x: x["amount"])
    return y, split, div


def calendar():
    return _yahoo(RAW / "yahoo/JKSE.json")[0].index


def _later(factors, index):
    """Hasil kali semua faktor aksi korporasi yang terjadi SETELAH tiap tanggal."""
    s = pd.Series(1.0, index=index)
    for d, f in factors.items():
        s[index < d] *= f
    return s


def load_ticker(t, cal):
    cols = ["open", "high", "low", "close", "volume", "value"]
    p = pd.DataFrame(np.nan, index=cal, columns=cols)
    f_ca = pd.Series(1.0, index=cal)  # faktor harga pada ex-date (split dan right issue)
    yf = RAW / f"yahoo/{t}.JK.json"
    div = pd.Series(dtype=float)
    if yf.exists():
        y, split, div = _yahoo(yf)
        for tk, a, b, f in YAHOO_PARTIAL:
            if tk == t:
                y.loc[a:b, ["open", "high", "low", "close"]] /= f
        s = _later(split, y.index)
        y[["open", "high", "low", "close"]] = y[["open", "high", "low", "close"]].div(s, axis=0)  # batalkan split -> harga tercatat
        y["volume"] *= s
        div = div / _later(split, div.index)
        y["value"] = y.volume * (y.high + y.low + y.close) / 3  # Yahoo tidak punya nilai transaksi
        late = y.index > IDX_END
        o, g = y.open.copy(), y[cols].reindex(cal)
        snap = tick_size(g.close)
        assert ((g.close / snap - (g.close / snap).round()).abs()[cal > IDX_END].dropna() < 1e-2).all(), f"{t}: harga di luar fraksi"
        for c in ["open", "high", "low", "close"]:
            g[c] = g[c].round()
        p.loc[cal > IDX_END] = g.loc[cal > IDX_END]
        for d, f in split.items():
            if d > IDX_END:
                f_ca[d] *= f
    b = idx_prices(t)
    if b is not None:
        b = b.reindex(cal[cal <= IDX_END])
        op = b.open_price.where(b.open_price > 0)
        if yf.exists():  # openPrice BEI kosong di ~2/3 baris; open Yahoo identik saat keduanya ada
            op = op.fillna((o / y.close).reindex(b.index) * b.close)
            hole = b.close.isna() & y.close.reindex(b.index).notna() & (b.index >= b.close.first_valid_index())
            p.loc[hole.index[hole]] = g.loc[hole.index[hole]]
        got = b.index[b.close.notna()]
        p.loc[got] = b.assign(open=op)[cols].loc[got]
        lag = p.close.reindex(b.index).ffill().shift()
        f = b.previous / lag
        f_ca.loc[b.index] = f.where((f - 1).abs() > 0.002, 1.0).fillna(1.0)
    if t in RIGHTS:
        f_ca[RIGHTS[t][0]] *= RIGHTS[t][1]

    p["valid"] = (p.volume > 0) & (p.close > 0) & (p.low > 0) & (p.high >= p.low)
    p.loc[~p.valid, cols[:4]] = np.nan
    p["open"] = p.open.clip(p.low, p.high)
    back = lambda f: f[::-1].cumprod()[::-1].shift(-1).fillna(1.0)  # faktor kumulatif: harga tercatat -> harga disesuaikan
    a_ca = back(f_ca)
    p["ref"] = (p.close * a_ca).ffill().shift() / a_ca  # harga acuan bursa untuk ARA/ARB; dividen tunai tidak mengubahnya
    f_div = pd.Series(1.0, index=cal)
    for d, amount in div.items():
        d = EX_DATE_FIX.get(d, d)
        if d not in cal:
            raise ValueError(f"{t}: ex-date dividen {d.date()} bukan hari bursa")
        if np.isnan(p.ref[d]):  # belum ada harga sebelum ex-date, jadi tidak ada yang disesuaikan
            continue
        if not 0 < amount < 0.5 * p.ref[d]:
            raise ValueError(f"{t}: dividen {amount} tidak wajar terhadap harga {p.ref[d]}")
        f_div[d] = 1 - amount / p.ref[d]
    p["adj"] = a_ca * back(f_div)
    p["vadj"] = p.volume / a_ca  # volume sebanding antar waktu setelah split
    return p


def build():
    cal = calendar()
    member = membership(cal)
    frames = {t: load_ticker(t, cal) for t in member.columns}
    df = pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()
    df["member"] = member.stack().reindex(df.index).to_numpy()
    return df


def qc_report(df):
    """data/QC_REPORT.md: semua angka dihitung dari panel dan data mentah."""
    d = df.reset_index().sort_values(["ticker", "date"])
    study = d[d.date.between(SPEC["data"]["start"], SPEC["data"]["end"])]
    m = study[study.member]
    v = d[d.valid].copy()
    v["prev"] = v.groupby("ticker").close.shift()
    v["ret_tercatat"], v["ret_acuan"] = v.close / v.prev - 1, v.close / v.ref - 1
    v["faktor_aksi"] = v.ref / v.prev
    jump = v[v.ret_tercatat.abs() > 0.35 + 1e-9]  # toleransi: kenaikan tepat ARA 35% bukan lompatan
    hi, lo = price_limits(v.date, v.ref)
    out = ((v.high > hi + .5) | (v.low < lo - .5)) & (v.ref > 0) & (v.date >= SPEC["data"]["start"]) & v.member
    cal = df.index.get_level_values("date").unique()
    idle = m[~m.valid].groupby("ticker").size().sort_values(ascending=False)
    official = [b for t in df.index.get_level_values("ticker").unique() if (b := idx_prices(t)) is not None]
    stray = sorted({str(x.date()) for b in official for x in b.index[b.index >= cal[0]].difference(cal)})
    table = lambda t: "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * t.shape[1]] + ["| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy()])
    j = jump.assign(tanggal=jump.date.dt.date, status=np.where(jump.faktor_aksi.sub(1).abs() > .002, "disesuaikan (split/right issue)",
                    np.where(jump.ret_acuan.abs() > .35 + 1e-9, "TIDAK TERJELASKAN", "gerak harga wajar")))
    j = j[["tanggal", "ticker", "member", "ret_tercatat", "faktor_aksi", "ret_acuan", "status"]].round(4)
    text = f"""# QC REPORT (dibuat oleh `python -m preprocess.run_preprocessing --stage data`)

- Hari bursa: {len(cal)} ({cal[0].date()} s.d. {cal[-1].date()}); akhir pekan: {int((cal.dayofweek > 4).sum())}; periode studi: {study.date.nunique()}
- Saham: {df.index.get_level_values("ticker").nunique()}; baris duplikat: {int(df.index.duplicated().sum())}
- Saham-hari anggota IDX80: {len(m)}; tanpa perdagangan: {int((~m.valid).sum())}; open kosong: {int((m.valid & m.open.isna()).sum())}
- Harga di luar batas ARA/ARB (anggota, periode studi): {int(out.sum())}
- Tanggal non-bursa pada data BEI yang dibuang: {", ".join(stray) or "tidak ada"}

## Kebijakan hari tanpa transaksi
Harga dikosongkan dan `valid = False`. Tidak ada forward-fill; return hari pertama setelah jeda juga kosong.

## Saham-hari anggota tanpa perdagangan
{table(idle.reset_index(name="hari"))}

## Saham dibuang
Tidak ada saham yang dibuang dari universe. Hari yang tidak memenuhi syarat (`l_min`, likuiditas, tidak diperdagangkan) hanya di-mask.

## Lompatan harga tercatat > 35% dalam satu hari ({len(j)} kasus, semua saham termasuk saat bukan anggota)
{table(j)}
"""
    (ROOT / "data/QC_REPORT.md").write_text(text, encoding="utf8", newline="\n")
    print(text.split("## Keb")[0], j.status.value_counts().to_dict())


def main():
    df = build()
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PANEL)
    qc_report(df)
