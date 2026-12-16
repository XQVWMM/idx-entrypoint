"""Ringkasan audit protokol studi BEI (D60) -> results/idx_literature_summary.csv.

python -m analysis.literature_protocol_summary

Masukan: results/idx_literature_audit.csv (pengodean manual dari teks lengkap, satu baris per hasil pencarian).
H60: median akurasi studi dengan split acak/k-fold/tanpa split atau denoising seluruh seri > studi kronologis/walk-forward tanpa keduanya;
Mann-Whitney satu sisi (eksak). Studi dengan split tidak disebutkan dan studi tanpa metrik akurasi tidak ikut uji.
"""
import pandas as pd
from scipy.stats import mannwhitneyu

from training.run_experiments import RESULTS

LEAKY_SPLITS, CLEAN_SPLITS = {"acak", "k_fold", "tanpa_split"}, {"kronologis", "walk_forward"}
REASONS = {"skripsi": "skripsi", "regresi": "regresi", "tidak bisa dibaca": "teks_tidak_terbaca", "bukan BEI": "pasar_lain",
           "keanggotaan": "target_bukan_harga", "hanya bab": "teks_tidak_terbaca", "hanya abstrak": "teks_tidak_terbaca"}


def group(row):
    if row.split_class in LEAKY_SPLITS or row.denoising_class == "seluruh_seri":
        return "bocor"
    return "bersih" if row.split_class in CLEAN_SPLITS else "tidak_jelas"


def reason(text):
    return next((v for k, v in REASONS.items() if k in text), "lainnya")


def summarise(audit):
    out = [dict(measure="hasil_pencarian", group=s, value=n) for s, n in audit.status.value_counts().items()]
    dropped = audit[audit.status == "tidak_lolos"].reason.map(reason)
    out += [dict(measure="alasan_tidak_lolos", group=r, value=n) for r, n in dropped.value_counts().items()]
    kept = audit[audit.status == "lolos"].assign(group=lambda d: d.apply(group, axis=1))
    out += [dict(measure="split", group=s, value=n) for s, n in kept.split_class.value_counts().items()]
    out += [dict(measure="denoising", group=s, value=n) for s, n in kept.denoising_class.value_counts().items()]
    out.append(dict(measure="pembanding_naif", group="ada", value=kept.baseline.str.contains("acak|random|mayoritas|naive").sum()))
    out.append(dict(measure="biaya_transaksi", group="ada", value=kept.costs.str.startswith("ya").sum()))
    acc = kept[kept.metric.isin(["akurasi", "akurasi_arah"])]
    for g, d in acc.groupby("group"):
        out += [dict(measure="akurasi_n", group=g, value=len(d)), dict(measure="akurasi_median", group=g, value=d.value.median()),
                dict(measure="akurasi_min", group=g, value=d.value.min()), dict(measure="akurasi_max", group=g, value=d.value.max())]
    leaky, clean = acc[acc.group == "bocor"].value, acc[acc.group == "bersih"].value
    test = mannwhitneyu(leaky, clean, alternative="greater", method="exact")
    out += [dict(measure="H60_U", group="bocor_vs_bersih", value=test.statistic), dict(measure="H60_p_satu_sisi", group="bocor_vs_bersih", value=test.pvalue),
            dict(measure="H60", group="bocor_vs_bersih", value="supported" if test.pvalue < 0.05 else "not_supported")]
    # Valiant (Q1-5) melaporkan 80,6 di abstrak (dipakai sesuai pra-registrasi) dan rata-rata uji 55,5 di tabel.
    alt = acc.value.mask(acc.id == "Q1-5", 55.5)
    out.append(dict(measure="H60_p_sensitivitas", group="Q1-5=55.5",
                    value=mannwhitneyu(alt[acc.group == "bocor"], alt[acc.group == "bersih"], alternative="greater", method="exact").pvalue))
    return pd.DataFrame(out)


def main():
    audit = pd.read_csv(RESULTS / "idx_literature_audit.csv")
    assert audit.id.is_unique and set(audit.status) <= {"lolos", "tidak_lolos", "duplikat"}
    summary = summarise(audit)
    summary.to_csv(RESULTS / "idx_literature_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
