"""
PRAKTIK SEDERHANA
MENGENALI ANGKA TULISAN TANGAN DENGAN ANN
(gambar diperbesar dari 8 x 8 menjadi 16 x 16 piksel)

Instalasi:
pip install scikit-learn matplotlib numpy

Jalankan:
python praktik_sederhana_16x16.py
"""

# ==================================================
# IMPORT LIBRARY
# ==================================================

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt
import numpy as np


# ==================================================
# 1. MEMUAT DATASET
# ==================================================

digits = load_digits()

# Data gambar asli (8 x 8 = 64 piksel), nilai 0 - 1
X_asli = digits.data / 16.0
y = digits.target


# ==================================================
# 1B. MEMPERBESAR GAMBAR MENJADI 16 x 16
# ==================================================

# Setiap piksel digandakan menjadi blok 2 x 2 piksel
# (n, 8, 8) -> (n, 16, 16)
X_16x16 = (
    X_asli
    .reshape(-1, 8, 8)
    .repeat(2, axis=1)
    .repeat(2, axis=2)
)

# Ratakan kembali menjadi 256 piksel per gambar untuk input ANN
X = X_16x16.reshape(-1, 256)

print("=" * 45)
print("PENGENALAN ANGKA TULISAN TANGAN DENGAN ANN")
print("=" * 45)

print("Jumlah gambar:", len(X))
print("Piksel per gambar (asli) :", X_asli.shape[1])
print("Piksel per gambar (16x16):", X.shape[1])


# ==================================================
# 2. MEMBAGI DATA LATIH DAN DATA UJI
# ==================================================

X_latih, X_uji, y_latih, y_uji = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nPEMBAGIAN DATA")
print("-" * 45)

print("Data X_latih:", X_latih.shape)
print("Data X_uji  :", X_uji.shape)
print("Data y_latih:", y_latih.shape)
print("Data y_uji  :", y_uji.shape)


# ==================================================
# 3. MEMBUAT MODEL ANN
# ==================================================

# Arsitektur ANN:
# Input  : 256 neuron
# Hidden : 32 neuron
# Output : 10 neuron

model = MLPClassifier(
    hidden_layer_sizes=(32,),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)


# ==================================================
# 4. MELATIH MODEL ANN
# ==================================================

print("\nPROSES PELATIHAN ANN")
print("-" * 45)

model.fit(X_latih, y_latih)

print("Pelatihan selesai!")


# ==================================================
# 5. MENGHITUNG AKURASI
# ==================================================

prediksi_latih = model.predict(X_latih)
prediksi_uji = model.predict(X_uji)

akurasi_latih = accuracy_score(
    y_latih,
    prediksi_latih
)

akurasi_uji = accuracy_score(
    y_uji,
    prediksi_uji
)

print("\nHASIL AKURASI")
print("-" * 45)

print(
    "Akurasi data latih:",
    round(akurasi_latih * 100, 2), "%"
)

print(
    "Akurasi data uji  :",
    round(akurasi_uji * 100, 2), "%"
)


# ==================================================
# 6. PREDIKSI 20 GAMBAR
# ==================================================

jumlah_gambar = 20

# Mengambil 20 gambar pertama dari data uji
gambar_uji = X_uji[:jumlah_gambar]

# Jawaban sebenarnya
jawaban_asli = y_uji[:jumlah_gambar]

# Hasil prediksi ANN
tebakan = model.predict(gambar_uji)

print("\nHASIL PREDIKSI ANN")
print("-" * 45)

for i in range(jumlah_gambar):

    if tebakan[i] == jawaban_asli[i]:
        status = "BENAR"
    else:
        status = "SALAH"

    print(
        f"Gambar {i + 1:02d} | "
        f"Asli: {jawaban_asli[i]} | "
        f"Tebakan: {tebakan[i]} | "
        f"{status}"
    )


# ==================================================
# 7. VISUALISASI 20 GAMBAR
#    4 BARIS X 5 KOLOM
# ==================================================

fig, axes = plt.subplots(
    nrows=4,
    ncols=5,
    figsize=(12, 10)
)

for ax, gambar, asli, tebak in zip(
    axes.ravel(),
    gambar_uji,
    jawaban_asli,
    tebakan
):

    # Mengubah 256 piksel menjadi 16 x 16
    gambar_16x16 = gambar.reshape(16, 16)

    # Menampilkan piksel tanpa efek blur
    ax.imshow(
        gambar_16x16,
        cmap="gray_r",
        interpolation="nearest",
        vmin=0,
        vmax=1
    )

    # Warna hijau jika benar, merah jika salah
    warna = "green" if asli == tebak else "red"

    ax.set_title(
        f"Asli: {asli} | Tebak: {tebak}",
        fontsize=11,
        fontweight="bold",
        color=warna
    )

    # Menghilangkan sumbu
    ax.axis("off")


# ==================================================
# 8. JUDUL DAN PENYIMPANAN GAMBAR
# ==================================================

plt.suptitle(
    "PENGENALAN ANGKA TULISAN TANGAN DENGAN ANN\n"
    "(gambar 16 x 16 piksel)",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

# Simpan gambar resolusi tinggi
plt.savefig(
    "hasil_tebakan.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

print("\n" + "=" * 45)
print("PROGRAM BERHASIL DIJALANKAN")
print("File gambar: hasil_tebakan.png")
print("=" * 45)


# ==================================================
# 9. MENAMPILKAN HASIL
# ==================================================

plt.show()