#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Praktikum 8: Cleaning -> K-Means -> Apriori & FP-Growth -> Prediksi.

Jalankan: python3 praktikum_komprehensif_NAMA.py
(perilaku_mahasiswa.csv berada di folder yang sama)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

SEED = 42
HASIL = "hasil"
os.makedirs(HASIL, exist_ok=True)

# Fitur perilaku (dipakai untuk klaster dan prediksi)
PERILAKU = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
            "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
            "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
            "stress_level"]
TARGET = ["ipk", "lama_studi_tahun"]

# Rentang nilai yang masuk akal. Di luar rentang ini dianggap mustahil.
RENTANG = {
    "semester": (1, 14), "umur": (16, 60),
    "jam_belajar_per_hari": (0, 18), "jam_sosmed_per_hari": (0, 18),
    "jam_tidur_mlm": (0, 16), "jam_olahraga_minggu": (0, 60),
    "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 100),
    "jml_praktikum_smt": (0, 40), "kegiatan_organisasi": (0, 30),
    "akses_lms_minggu": (0, 200), "stress_level": (1, 10),
    "ipk_smt_lalu": (0, 4), "ipk": (0, 4), "lama_studi_tahun": (2, 14),
}

# Menandai target yang benar-benar terisi (bukan hasil imputasi)
TARGET_ASLI = {}
# Ringkasan hasil untuk laporan
INFO = {}


def simpan(fig, nama):
    """Simpan gambar ke folder hasil lalu tutup."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=130, bbox_inches="tight")
    plt.close(fig)


def samakan_nama_kolom(df):
    """Cocokkan nama kolom walau berbeda huruf besar/garis bawah."""
    kunci = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
    baku = ["id_mahasiswa", "gender", "prodi", "status", *RENTANG]
    peta = {kunci(n): n for n in baku}
    df = df.rename(columns={c: peta.get(kunci(c), c) for c in df.columns})
    kurang = [n for n in baku if n not in df.columns]
    if kurang:
        raise SystemExit(f"Kolom tidak ditemukan: {kurang}\n"
                         f"Kolom di CSV: {list(df.columns)}")
    return df


# ============= TAHAP 1: ADVANCED DATA CLEANING =============
def cleaning(df):
    print("\n=== TAHAP 1: CLEANING ===")
    df = samakan_nama_kolom(df)

    # 4.1 Eksplorasi: mengenali kondisi data sebelum diubah
    print("Shape:", df.shape)
    print("Kolom:", list(df.columns))
    print(df.dtypes)
    print(df.head(10).to_string())
    kolom = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
             "pct_kehadiran", "umur", "ipk"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, k in zip(axes.flat, kolom):
        ax.hist(pd.to_numeric(df[k], errors="coerce").dropna(), bins=40)
        ax.set_title(f"{k} (data kotor)")
    simpan(fig, "T01_eksplorasi.png")

    # 4.2 Missing: teks kosong juga dihitung sebagai NaN
    df = df.replace(r"^\s*$", np.nan, regex=True)
    jumlah = df.isna().sum()
    persen = df.isna().mean() * 100
    print(pd.DataFrame({"jumlah": jumlah, "persen": persen.round(2)}))
    fig, ax = plt.subplots(figsize=(12, 5))
    persen.sort_values(ascending=False).plot.bar(ax=ax)
    ax.set_ylabel("% missing")
    ax.set_title("Persentase missing per kolom")
    simpan(fig, "T02_missing.png")
    buang = persen[persen > 90].index.tolist()
    print("Kolom >90% kosong, dibuang:", buang)
    df = df.drop(columns=buang)

    # 4.3 Duplikat: baris kembar membuat pola tertentu terhitung dua kali
    sebelum = len(df)
    df = df.drop_duplicates()
    print(f"Duplikat: {sebelum - len(df)} | baris {sebelum} -> {len(df)}")
    identik = sebelum - len(df)
    # ID yang sama = mahasiswa yang sama, walau ada sel yang kosong/berbeda.
    # Baris digabung: tiap kolom diambil nilai terisi yang pertama.
    n = len(df)
    df = (df.replace("?", np.nan)
          .groupby("id_mahasiswa", sort=False, as_index=False, dropna=False)
          .first()[list(df.columns)])
    print(f"ID ganda digabung: {n - len(df)} | baris akhir {len(df)}")
    pd.DataFrame({"sebelum": [sebelum], "identik": [identik],
                  "id_ganda": [n - len(df)], "sesudah": [len(df)]}).to_csv(
        f"{HASIL}/T02b_duplikat.csv", index=False)

    # 4.4 Label kategorikal: satu makna harus satu penulisan
    def rapikan(seri, peta):
        kunci = (seri.astype("string").str.lower()
                 .str.replace(r"[._\-]+", " ", regex=True)
                 .str.replace(r"\s+", " ", regex=True).str.strip())
        hasil = kunci.map(peta).fillna(kunci.str.title())
        hasil = hasil.mask(kunci.isin(["", "?", "nan", "none", "n/a"]))
        return hasil.astype(object).where(hasil.notna(), np.nan)

    df["gender"] = rapikan(df["gender"], {
        **dict.fromkeys(["l", "lk", "laki", "laki laki", "pria", "male", "m",
                         "lakilaki", "cowok"], "Laki-laki"),
        **dict.fromkeys(["p", "pr", "perempuan", "wanita", "female", "f",
                         "cewek"], "Perempuan")})
    df["prodi"] = rapikan(df["prodi"], {
        **dict.fromkeys(["teknik informatika", "teknik info", "informatika",
                         "ti", "t informatika"], "Teknik Informatika"),
        **dict.fromkeys(["sistem informasi", "sistem info", "si"],
                        "Sistem Informasi"),
        **dict.fromkeys(["manajemen", "management", "mnj"], "Manajemen"),
        **dict.fromkeys(["akuntansi", "akt"], "Akuntansi")})
    df["status"] = rapikan(df["status"], {
        "tepat waktu": "Tepat Waktu", "terlambat": "Terlambat"})
    for k in ["gender", "prodi", "status"]:
        print(f"Nilai unik {k}:", sorted(df[k].dropna().unique()))
    fig, ax = plt.subplots(figsize=(10, 5))
    df["prodi"].value_counts().plot.bar(ax=ax)
    ax.set_title("Distribusi prodi")
    simpan(fig, "T03_prodi.png")

    # 4.5 Tipe data: placeholder seperti "?" diubah menjadi NaN
    catatan = []
    for k in RENTANG:
        awal = str(df[k].dtype)
        if not pd.api.types.is_numeric_dtype(df[k]):
            teks = (df[k].astype("string").str.strip()
                    .str.replace(",", ".", regex=False))
            df[k] = pd.to_numeric(teks, errors="coerce")
        df[k] = df[k].astype(float).replace([np.inf, -np.inf], np.nan)
        catatan.append((k, awal, str(df[k].dtype), int(df[k].isna().sum())))
    pd.DataFrame(catatan, columns=["kolom", "tipe_awal", "tipe_akhir", "nan"]
                 ).to_csv(f"{HASIL}/T03b_tipe.csv", index=False)

    # 4.6 Outlier: IQR untuk identifikasi, rentang logis untuk koreksi.
    # Nilai ekstrem yang masih mungkin terjadi sengaja dipertahankan.
    ringkas = []
    for k, (bawah, atas) in RENTANG.items():
        q1, q3 = df[k].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n_iqr = int(((df[k] < lo) | (df[k] > hi)).sum())
        absurd = (df[k] < bawah) | (df[k] > atas)
        ringkas.append((k, lo, hi, n_iqr, int(absurd.sum())))
    ringkas = pd.DataFrame(ringkas, columns=["kolom", "batas_bawah",
                           "batas_atas", "outlier_iqr", "nilai_absurd"])
    print(ringkas.to_string(index=False))
    ringkas.to_csv(f"{HASIL}/T04_batas_iqr.csv", index=False)
    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    for ax, k in zip(axes.flat, RENTANG):
        ax.boxplot(df[k].dropna())
        ax.set_title(k, fontsize=9)
    simpan(fig, "T04_boxplot.png")
    for k, (bawah, atas) in RENTANG.items():
        df.loc[(df[k] < bawah) | (df[k] > atas), k] = np.nan

    # 4.7 Imputasi: median tahan outlier, modus untuk kategori
    for k in TARGET:
        TARGET_ASLI[k] = df[k].notna().copy()
    imputasi = df.isna().sum()
    for k in df.columns:
        if k == "id_mahasiswa" or not df[k].isna().any():
            continue
        isi = (df[k].median() if pd.api.types.is_numeric_dtype(df[k])
               else df[k].mode()[0])
        df[k] = df[k].fillna(isi)
    if df["id_mahasiswa"].isna().any():
        kosong = df["id_mahasiswa"].isna()
        df.loc[kosong, "id_mahasiswa"] = [f"TANPA_ID_{i}"
                                          for i in df.index[kosong]]
    imputasi.rename("jumlah_diimputasi").to_csv(f"{HASIL}/T04b_imputasi.csv")

    # 4.8 Validasi: perapian label/tipe bisa memunculkan duplikat baru
    n = len(df)
    df = df.drop_duplicates()
    print("Duplikat tambahan setelah dirapikan:", n - len(df))
    for k in TARGET:
        TARGET_ASLI[k] = TARGET_ASLI[k].loc[df.index]
    print("Shape bersih:", df.shape)
    print("Missing tersisa:", int(df.isna().sum().sum()))
    print("Duplikat tersisa:", int(df.duplicated().sum()))
    print("ID berulang (isi baris berbeda):",
          int(df["id_mahasiswa"].duplicated().sum()))
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Korelasi variabel numerik")
    simpan(fig, "T05_korelasi.png")
    df.to_csv(f"{HASIL}/T06_data_bersih.csv", index=False)
    INFO["shape"] = df.shape
    return df


# ============= TAHAP 2: K-MEANS + ELBOW =============
def clustering(df):
    print("\n=== TAHAP 2: K-MEANS ===")
    # Standardisasi agar kolom berskala besar tidak mendominasi jarak
    X = StandardScaler().fit_transform(df[PERILAKU])
    ks = list(range(2, 11))
    wcss, sil = [], []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        wcss.append(model.inertia_)
        # Silhouette memakai sampel karena sangat berat untuk 50.000 baris
        sil.append(silhouette_score(X, model.labels_, random_state=SEED,
                                    sample_size=min(5000, len(X))))
        print(f"k={k}  WCSS={wcss[-1]:.0f}  silhouette={sil[-1]:.4f}")

    # Siku = titik terjauh di bawah garis lurus ujung ke ujung kurva
    x = np.linspace(0, 1, len(ks))
    y = (np.array(wcss) - min(wcss)) / (max(wcss) - min(wcss))
    siku = ks[int(np.argmax((1 - x) - y))]
    # Pilih silhouette terbaik di sekitar siku
    kandidat = [k for k in (siku - 1, siku, siku + 1) if k in ks]
    k_opt = max(kandidat, key=lambda k: sil[ks.index(k)])
    print(f"Siku: k={siku} | k terpilih: {k_opt}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.plot(ks, wcss, marker="o")
    a.set(title="Metode Elbow", xlabel="k", ylabel="WCSS")
    b.plot(ks, sil, marker="o", color="darkorange")
    b.set(title="Silhouette", xlabel="k", ylabel="skor")
    for ax in (a, b):
        ax.axvline(k_opt, ls="--", color="gray")
    simpan(fig, "T07_elbow.png")

    df = df.copy()
    df["klaster"] = KMeans(n_clusters=k_opt, n_init=10,
                           random_state=SEED).fit_predict(X)

    # PCA hanya untuk menggambar sebaran dalam 2 dimensi
    pca = PCA(n_components=2, random_state=SEED)
    titik = pca.fit_transform(X)
    idx = np.random.default_rng(SEED).choice(
        len(X), min(8000, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(titik[idx, 0], titik[idx, 1], s=6,
                    c=df["klaster"].to_numpy()[idx], cmap="tab10",
                    vmin=0, vmax=9)
    ax.legend(*sc.legend_elements(), title="klaster")
    ax.set_title("Klaster (PCA 2D, variansi "
                 f"{pca.explained_variance_ratio_.sum():.1%})")
    simpan(fig, "T08_klaster.png")

    profil = df.groupby("klaster")[PERILAKU + TARGET].mean()
    profil["jumlah"] = df["klaster"].value_counts()
    print(profil.round(2).T)
    profil.to_csv(f"{HASIL}/T09_profil_klaster.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, t in zip(axes, TARGET):
        sns.boxplot(data=df, x="klaster", y=t, ax=ax)
    simpan(fig, "T10_klaster_ipk.png")
    INFO.update(k=k_opt, siku=siku, sil=sil[ks.index(k_opt)])
    return df


# ============= TAHAP 3: APRIORI & FP-GROWTH =============
def buat_transaksi(df):
    """Ubah angka menjadi Rendah/Sedang/Tinggi lalu one-hot Boolean."""
    nama = {"jam_belajar_per_hari": "belajar", "jam_sosmed_per_hari": "sosmed",
            "jam_tidur_mlm": "tidur", "jam_olahraga_minggu": "olahraga",
            "pct_kehadiran": "hadir", "jml_tugas_smt": "tugas",
            "jml_praktikum_smt": "praktikum",
            "kegiatan_organisasi": "organisasi", "akses_lms_minggu": "lms",
            "stress_level": "stres", "ipk": "ipk",
            "lama_studi_tahun": "lama_studi"}
    kat = pd.DataFrame(index=df.index)
    for k, awalan in nama.items():
        q1, q2 = df[k].quantile([1 / 3, 2 / 3])
        label = np.select([df[k] <= q1, df[k] <= q2], ["Rendah", "Sedang"],
                          "Tinggi")
        kat[awalan] = awalan + "=" + pd.Series(label, index=df.index)
        print(f"{awalan}: Rendah <= {q1:.2f} < Sedang <= {q2:.2f} < Tinggi")
    return pd.get_dummies(kat, prefix="", prefix_sep="").astype(bool)


def buat_aturan(itemset, n_baris):
    try:
        r = association_rules(itemset, metric="lift", min_threshold=1.0)
    except TypeError:  # sebagian versi mlxtend meminta num_itemsets
        r = association_rules(itemset, num_itemsets=n_baris, metric="lift",
                              min_threshold=1.0)
    r = r[r["confidence"] >= 0.55]
    return r.sort_values(["lift", "confidence"], ascending=False)


def teks(himpunan):
    return ", ".join(sorted(himpunan))


def asosiasi(df):
    print("\n=== TAHAP 3: ASOSIASI ===")
    trx = buat_transaksi(df)
    hasil = {}
    for nama, fungsi in [("apriori", apriori), ("fpgrowth", fpgrowth)]:
        itemset = fungsi(trx, min_support=0.10, use_colnames=True)
        aturan = buat_aturan(itemset, len(trx))
        hasil[nama] = (itemset, aturan)
        print(f"{nama}: {len(itemset)} itemset, {len(aturan)} aturan")
        keluar = aturan.head(30).copy()
        for k in ["antecedents", "consequents"]:
            keluar[k] = keluar[k].apply(teks)
        keluar.to_csv(f"{HASIL}/T11_rules_{nama}.csv", index=False)

    (ia, ra), (if_, rf) = hasil["apriori"], hasil["fpgrowth"]
    kunci = lambda r: set(zip(r["antecedents"], r["consequents"]))
    sama = set(ia["itemsets"]) == set(if_["itemsets"]) and kunci(ra) == kunci(rf)
    print("Hasil Apriori dan FP-Growth sama:", sama)

    top = ra.head(15)
    if len(top):
        label = [f"{teks(a)} → {teks(c)}" for a, c in
                 zip(top["antecedents"], top["consequents"])]
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(range(len(top)), top["lift"])
        ax.set_yticks(range(len(top)), label, fontsize=8)
        ax.invert_yaxis()
        ax.set(title="Top 15 aturan (lift)", xlabel="lift")
        simpan(fig, "T12_top_rules.png")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, (nama, (_, r)) in zip(axes, hasil.items()):
            sc = ax.scatter(r["support"], r["confidence"], c=r["lift"], s=14)
            ax.set(title=nama, xlabel="support", ylabel="confidence")
            fig.colorbar(sc, ax=ax, label="lift")
        simpan(fig, "T13_support_conf.png")
    else:
        print("Tidak ada aturan yang lolos ambang; grafik dilewati.")

    INFO.update(itemset=(len(ia), len(if_)), rule=(len(ra), len(rf)),
                sama=sama, top3=[
                    f"{teks(r.antecedents)} → {teks(r.consequents)} "
                    f"(lift {r.lift:.3f}, confidence {r.confidence:.2f})"
                    for r in ra.head(3).itertuples()])


# ============= TAHAP 4: PREDIKSI =============
def prediksi(df):
    print("\n=== TAHAP 4: PREDIKSI ===")
    # ipk_smt_lalu tidak dipakai: ini nilai akademik, bukan perilaku
    X = df[PERILAKU]
    model, metrik, penting = {}, {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, t in zip(axes, TARGET):
        # Target hasil imputasi tidak dipakai agar evaluasi jujur
        ada = TARGET_ASLI[t].loc[df.index]
        Xa, Xu, ya, yu = train_test_split(
            X[ada], df.loc[ada, t], test_size=0.30, random_state=SEED)
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                   random_state=SEED, n_jobs=-1).fit(Xa, ya)
        p = rf.predict(Xu)
        metrik[t] = (mean_absolute_error(yu, p),
                     np.sqrt(mean_squared_error(yu, p)), r2_score(yu, p))
        print(f"{t}: MAE={metrik[t][0]:.3f} RMSE={metrik[t][1]:.3f} "
              f"R2={metrik[t][2]:.3f}")
        model[t] = rf
        penting[t] = pd.Series(rf.feature_importances_, index=PERILAKU)
        ax.scatter(yu, p, s=5, alpha=0.2)
        batas = [yu.min(), yu.max()]
        ax.plot(batas, batas, "r--")
        ax.set(title=t, xlabel="aktual", ylabel="prediksi")
    simpan(fig, "T14_prediksi.png")

    imp = pd.DataFrame(penting)
    imp.to_csv(f"{HASIL}/T16_importance.csv", index_label="fitur")
    fig, ax = plt.subplots(figsize=(10, 6))
    imp.sort_values("ipk").plot.barh(ax=ax)
    ax.set_title("Feature importance")
    simpan(fig, "T15_feature_importance.png")
    INFO.update(metrik=metrik, imp=imp)
    return model


# ============= BONUS: SKENARIO =============
def skenario(df, model):
    print("\n=== BONUS: SKENARIO ===")
    # Fitur yang tidak disebut di soal diisi median data
    umum = df[PERILAKU].median().to_dict()
    kolom = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
             "pct_kehadiran", "stress_level"]
    profil = {
        "Disiplin": {**umum, **dict(zip(kolom, [8, 1, 7, 98, 4]))},
        "Candu sosmed": {**umum, **dict(zip(kolom, [2, 9, 5, 62, 8]))},
        "Umum": umum,
    }
    X = pd.DataFrame(profil).T[PERILAKU]
    out = pd.DataFrame({t: model[t].predict(X) for t in TARGET}, index=X.index)
    print(out.round(2))
    out.to_csv(f"{HASIL}/T17_skenario.csv", index_label="profil")
    INFO["skenario"] = out


# ============= TAHAP 5: LAPORAN =============
def laporan(df):
    m, imp = INFO["metrik"], INFO["imp"]
    b = ["LAPORAN KESIMPULAN PRAKTIKUM 8", "",
         f"1. Data bersih: {INFO['shape'][0]} baris, {INFO['shape'][1]} kolom.",
         f"2. Klaster terpilih: k={INFO['k']} (siku di k={INFO['siku']}, "
         f"silhouette {INFO['sil']:.3f})."]
    if INFO["sil"] < 0.25:
        b.append("   Silhouette rendah: batas antar klaster lemah/tumpang "
                 "tindih, profil klaster perlu dibaca hati-hati.")
    b += [f"3. Apriori: {INFO['itemset'][0]} itemset, {INFO['rule'][0]} aturan.",
          f"   FP-Growth: {INFO['itemset'][1]} itemset, {INFO['rule'][1]} "
          f"aturan. Hasil {'sama' if INFO['sama'] else 'berbeda'}.",
          "   (min_support 0.10, confidence >= 0.55, lift >= 1)",
          "4. Aturan terkuat:"]
    b += [f"   - {r}" for r in INFO["top3"]] or ["   - tidak ada"]
    b.append("5. Kinerja model pada data uji:")
    for t in TARGET:
        b.append(f"   - {t}: MAE {m[t][0]:.3f}, RMSE {m[t][1]:.3f}, "
                 f"R2 {m[t][2]:.3f}")
    b.append("6. Fitur paling berpengaruh:")
    for t in TARGET:
        f = imp[t].idxmax()
        r = df[f].corr(df[t])
        arah = "naik" if r > 0 else "turun"
        b.append(f"   - {t}: {f} (importance {imp[t].max():.2f}). Saat {f} "
                 f"naik, {t} cenderung {arah} (korelasi {r:.2f}).")
    # Bandingkan kelompok hasil baik dengan seluruh mahasiswa
    b.append("7. Rata-rata perilaku (kelompok vs semua mahasiswa):")
    kelompok = {
        "IPK 25% teratas": df["ipk"] >= df["ipk"].quantile(0.75),
        "Lulus 25% tercepat":
            df["lama_studi_tahun"] <= df["lama_studi_tahun"].quantile(0.25)}
    std = df[PERILAKU].std().replace(0, 1)
    for nama, pilih in kelompok.items():
        beda = (df.loc[pilih, PERILAKU].mean() - df[PERILAKU].mean()) / std
        b.append(f"   {nama}:")
        for f in beda.abs().nlargest(4).index:
            b.append(f"   - {f}: {df.loc[pilih, f].mean():.2f} "
                     f"vs {df[f].mean():.2f}")
    b += ["", "Rekomendasi: prioritaskan pendampingan pada perilaku yang "
          "paling berbeda di poin 7.",
          "Catatan: hasil ini menunjukkan hubungan, bukan sebab-akibat, dan "
          "data merupakan simulasi.", "", "Prediksi skenario:",
          INFO["skenario"].round(2).to_string()]
    with open("laporan_kesimpulan.txt", "w", encoding="utf-8") as berkas:
        berkas.write("\n".join(b) + "\n")
    print("\nSelesai. Lihat folder hasil/ dan laporan_kesimpulan.txt")


# ============= MAIN =============
if __name__ == "__main__":
    df = pd.read_csv("perilaku_mahasiswa.csv")
    df = cleaning(df)
    df = clustering(df)
    asosiasi(df)
    model = prediksi(df)
    skenario(df, model)
    laporan(df)
