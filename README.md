# PjBL Machine Learning - Klasifikasi Kinerja Akademik Mahasiswa dengan MLP

Dataset: Predict Students' Dropout and Academic Success (UCI ML Repository, id 697, CC BY 4.0).
Metode utama: Multilayer Perceptron. Baseline: Logistic Regression.

## Cara menjalankan
1. `pip install -r requirements.txt`  (butuh scikit-learn >= 1.7)
2. Taruh `data.csv` (pemisah `;`) di folder `data/`, atau biarkan kosong agar diunduh via `ucimlrepo`.
3. Jalankan berurutan: `PjBL_ML_Tahap2_EDA_Preprocessing.ipynb`, lalu `PjBL_ML_Tahap3_Modeling_Evaluasi.ipynb` (Run All).

Semua proses memakai `random_state=42`. Hasil tersimpan di `artifacts/` dan `figures/`.
Tahap 3 membutuhkan waktu lebih lama karena random search (30 kombinasi x 5 lipatan).

## Anggota dan pembagian tugas
PROPOSAL - DEVINA RINDU MASHA 2401020143
STUDI PUSTAKA,EXSPLORASI AWAL,EDA,PRA-PEMROSESAN - SANDY YAHYA 2401020139
PEMODELAN,TUNING,EVALUASI - M.ISHRA DWI FIRMANSYAH 2401020153
ANALISIS DAN DRAF LAPORAN - TEGUH HIDAYAT 2401020168
