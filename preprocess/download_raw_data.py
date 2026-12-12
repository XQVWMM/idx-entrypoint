"""Unduh semua data mentah dan tulis data/DATA_MANIFEST.csv. File yang sudah ada tidak pernah ditimpa."""
import datetime as dt
import hashlib
import json
import time
import zipfile

import pandas as pd
import requests

from preprocess.config import RAW, ROOT

YAHOO = RAW / "yahoo"
START, END = "2020-06-01", "2026-12-12"  # awal lebih dini untuk warm-up fitur 60 hari
IDX_COMMIT = "bc0ac7712ce5e46f1067349e13ab9f338883c6c4"
IDX_URL = f"https://codeload.github.com/wildangunawan/Dataset-Saham-IDX/zip/{IDX_COMMIT}"
IDX_ZIP = RAW / "idx_github/Dataset-Saham-IDX.zip"
IDX_SHA = "bf356dcffc3bcd9aef326029beb7dd8ee240be9577f43c8abdb098ec6a38bf61"


def tickers():
    s = set()
    for e in json.loads((RAW / "index/idx80_events.json").read_text(encoding="utf8"))["events"]:
        for k in ("in", "out", "full"):
            s |= set(e.get(k, "").split())
    return sorted(s)


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def download_idx():
    if not IDX_ZIP.exists():
        IDX_ZIP.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(IDX_URL, timeout=600)
        r.raise_for_status()
        IDX_ZIP.write_bytes(r.content)
    if sha256(IDX_ZIP) != IDX_SHA:
        raise RuntimeError("Arsip BEI berbeda dari yang dipakai di tesis (hash tidak cocok)")


def idx_prices(t):
    """Harga resmi BEI satu saham, dibaca langsung dari arsip yang hash-nya diperiksa. None bila tidak ada."""
    with zipfile.ZipFile(IDX_ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(f"/Saham/Semua/{t}.csv")]
        if not name:
            return None
        b = pd.read_csv(z.open(name[0]))
    b.index = pd.to_datetime(b.date.str[:10])
    return b


def download_yahoo():
    YAHOO.mkdir(parents=True, exist_ok=True)
    ts = [int(dt.datetime.fromisoformat(d + "T00:00:00+00:00").timestamp()) for d in (START, END)]
    missing = []
    for t in ["^JKSE"] + [x + ".JK" for x in tickers()]:
        f = YAHOO / f"{t.replace('^', '')}.json"
        if f.exists():
            continue
        for attempt in range(4):
            r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}", timeout=40, headers={"User-Agent": "Mozilla/5.0"},
                             params=dict(period1=ts[0], period2=ts[1], interval="1d", events="div,splits"))
            if r.status_code != 429:
                break
            time.sleep(20 * (attempt + 1))
        if r.status_code == 200 and r.json()["chart"]["result"]:
            f.write_bytes(r.content)
        elif r.status_code == 404:
            missing.append(t)
        else:
            raise RuntimeError(f"{t}: HTTP {r.status_code}")
        time.sleep(0.4)
    return missing


def manifest():
    """Catat file baru; file yang sudah tercatat harus tetap sama persis dan tanggal unduhnya dipertahankan."""
    path, rows = ROOT / "data/DATA_MANIFEST.csv", []
    old = pd.read_csv(path, index_col="file") if path.exists() else pd.DataFrame(columns=["tanggal_unduh", "sha256"])
    for p in sorted(YAHOO.glob("*.json")):
        res = json.loads(p.read_text())["chart"]["result"][0]
        rows.append((p, "https://query1.finance.yahoo.com/v8/finance/chart/" + res["meta"]["symbol"], len(res["timestamp"]), res["meta"]["symbol"]))
    n = [i for i in zipfile.ZipFile(IDX_ZIP).namelist() if "/Saham/Semua/" in i and i.endswith(".csv")]
    rows.append((IDX_ZIP, IDX_URL, "", f"{len(n)} saham"))
    ev = RAW / "index/idx80_events.json"
    rows.append((ev, "disalin manual dari artikel; URL per peristiwa di dalam file", len(json.loads(ev.read_text(encoding='utf8'))["events"]), "IDX80"))
    new = pd.DataFrame([dict(file=p.relative_to(ROOT).as_posix(), sumber=u, tanggal_unduh=dt.date.today().isoformat(), baris=k, ticker=t, sha256=sha256(p))
                        for p, u, k, t in rows]).set_index("file")
    both = new.index.intersection(old.index)
    changed = [f for f in both if new.sha256[f] != old.sha256[f]]
    if changed:
        raise RuntimeError(f"{len(changed)} file mentah berbeda dari DATA_MANIFEST.csv: {changed[:5]}. Kembalikan file aslinya. "
                           "Bila memang ingin memakai unduhan baru, hapus baris file itu dari manifest; hasilnya bisa berbeda dari tesis.")
    new.loc[both, "tanggal_unduh"] = old.tanggal_unduh[both]
    new.to_csv(path, lineterminator="\n")


def main():
    download_idx()
    missing = download_yahoo()
    manifest()
    print("tidak ada di Yahoo:", missing)
