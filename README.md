# Ames Housing – Prediksi Harga Rumah Berbasis Web Streamlit

Aplikasi ini memperkirakan harga jual rumah di Ames, Iowa, dalam dolar Amerika Serikat (USD). Pengguna dapat memasukkan enam karakteristik rumah, membandingkan estimasi tiga model regresi, dan melihat bagaimana kinerja setiap model diuji pada data historis.

## Identitas proyek

| Keterangan | Identitas |
|---|---|
| Universitas | Universitas Pamulang |
| Program Studi | Teknik Informatika |
| Mata Kuliah | Machine Learning |
| Dosen Pengampu | FARIZI ILHAM S. Kom., M. Kom. |
| Kelompok | 3 |
| Kelas | 05TPLE009 |

### Anggota kelompok

| Nama | NIM |
|---|---|
| Juan Fauzi | 241011400694 |
| Neneng Daniyati | 241011400695 |
| Aris Faizal | 241011401957 |

## Fitur aplikasi

Gunakan menu di sidebar untuk berpindah halaman.

| Halaman | Fitur |
|---|---|
| Beranda | Ringkasan jumlah rumah, kolom, fitur, rata-rata harga, alur pengerjaan, dan tim pengembang. |
| Dataset | Sumber dan dimensi data, pratinjau, definisi fitur dan target, tipe data, statistik numerik dan kategorikal, nilai kosong, serta duplikat. |
| EDA & Preprocessing | Tab eksplorasi menampilkan distribusi dan pencilan harga, hubungan harga dengan luas hunian serta kualitas, korelasi, dan sepuluh kolom dengan nilai kosong terbanyak. Tab preprocessing menampilkan pemilihan fitur, pembagian data, imputasi, statistik sebelum dan sesudah standardisasi, serta pratinjau hasil. |
| Reduksi PCA | Reduksi dimensi, tabel dan grafik varians per komponen serta kumulatif, peta panas koefisien, dan pratinjau skor PC1–PC5. |
| Modelling | Alur, konfigurasi dan status pelatihan, intercept, tabel dan grafik koefisien, serta lima contoh harga aktual dan prediksi. |
| Evaluasi Model | Rumus dan interpretasi metrik, perbandingan performa, grafik aktual terhadap prediksi, pola dan distribusi residual, sepuluh kesalahan absolut terbesar per model, serta kesimpulan. |
| Prediksi Harga | Formulir interaktif, estimasi ketiga model dalam USD, grafik perbandingan, rekomendasi berdasarkan RMSE, dan tombol Reset. |

## Cara menggunakan Prediksi Harga

Buka **Prediksi Harga**. Formulir menggunakan median setiap fitur yang dibulatkan sebagai nilai awal. Sesuaikan keenam nilai dengan karakteristik rumah.

| Fitur | Arti dan satuan |
|---|---|
| `GrLivArea` | Luas hunian di atas permukaan tanah dalam kaki persegi (sq ft), tanpa basement. |
| `LotArea` | Luas seluruh bidang tanah dalam kaki persegi (sq ft). |
| `OverallQual` | Skor kualitas bahan dan pengerjaan rumah dari 1 (terendah) hingga 10 (tertinggi). |
| `YearBuilt` | Tahun rumah pertama kali dibangun. |
| `GarageCars` | Jumlah mobil yang dapat ditampung garasi. Isi 0 jika tidak ada garasi. |
| `TotalBsmtSF` | Luas total basement dalam kaki persegi (sq ft). Isi 0 jika tidak ada basement. |

Tekan **Prediksi Harga** untuk melihat hasil. Batang hijau pada grafik menandai model rekomendasi. Jika input berada di luar rentang dataset, aplikasi menampilkan peringatan. Setelah mengubah nilai, tekan kembali **Prediksi Harga** untuk memperbarui hasil. Tombol **Reset** mengembalikan nilai awal dan menghapus hasil sebelumnya.

## Dataset dan metode

Aplikasi membaca `data/ames_housing.csv`, salinan dataset `house_prices` versi 1 dari OpenML dengan **1.460 baris dan 81 kolom**. Target `SalePrice` menyatakan harga jual dalam USD. Eksplorasi mempertahankan pencilan dan nilai kosong pada data asli.

1. `preprocess_data(df)` membagi data dengan `test_size=0.2` dan `random_state=42` menjadi 1.168 rumah untuk pelatihan dan 292 rumah untuk pengujian.
2. `SimpleImputer` menghitung median fitur dari data latih. `StandardScaler` menghitung rata-rata dan simpangan baku dari fitur latih setelah imputasi.
3. `apply_pca()` membentuk lima komponen utama dari enam fitur latih terstandardisasi. Kelima komponen mempertahankan **95,57% varians fitur latih**. Target tidak masuk PCA.
4. `train_models()` melatih ketiga model pada rumah yang sama. `predict_prices()` menggunakan parameter transformasi yang sudah dipelajari untuk data uji maupun input pengguna. Harga tetap dalam USD.

Streamlit menyimpan hasil pembacaan CSV dan pelatihan dalam cache. Aplikasi melatih model saat hasilnya pertama kali dibutuhkan dan tidak memerlukan berkas model terpisah.

### Perbandingan model

| Model | Input | Cara kerja |
|---|---|---|
| Linear Regression | 6 fitur setelah imputasi, dalam satuan asli | Meminimalkan jumlah kuadrat kesalahan. Koefisien dapat ditafsirkan per satuan fitur. |
| Ridge Regression | 6 fitur setelah imputasi dan standardisasi | Menambahkan penalti terhadap besarnya koefisien dengan `alpha=100`. |
| Ridge Regression + PCA | 5 komponen utama setelah standardisasi | Menerapkan Ridge dengan `alpha=100` pada skor komponen. Dimensi berkurang 16,67%, tetapi pengaruh masing-masing fitur lebih sulit ditafsirkan. |

Besaran koefisien ketiga model tidak dapat dibandingkan langsung karena satuan inputnya berbeda.

## Hasil evaluasi

Fungsi `evaluate_models()` menghitung metrik dengan scikit-learn pada **292 rumah uji yang sama**. Angka tebal menandai hasil terbaik untuk setiap metrik.

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Linear Regression | 24.816,45 | **39.646,30** | **0,795077** |
| Ridge Regression | **24.591,05** | 40.131,97 | 0,790025 |
| Ridge Regression + PCA | 24.672,13 | 40.115,33 | 0,790199 |

- **MAE** mengukur rata-rata selisih absolut harga aktual dan prediksi. Ridge Regression menghasilkan MAE terendah.
- **RMSE** memberi bobot lebih besar pada kesalahan besar. Proyek ini mengutamakan RMSE terendah dalam pemilihan model.
- **R²** mengukur seberapa baik model menjelaskan variasi harga dibandingkan dengan prediksi konstan sebesar rata-rata harga uji. Nilai ini tidak menyatakan persentase akurasi.

**Linear Regression direkomendasikan** karena menghasilkan RMSE terendah dan R² tertinggi. Dibandingkan Linear Regression, Ridge menurunkan MAE sebesar USD 225,40 tetapi menaikkan RMSE sebesar USD 485,67. Penambahan PCA pada Ridge menurunkan RMSE sebesar USD 16,65 dan menaikkan MAE sebesar USD 81,08.

## Keterbatasan

Residual dihitung sebagai **harga aktual dikurangi harga prediksi**. Residual positif menunjukkan prediksi terlalu rendah, sedangkan residual negatif menunjukkan prediksi terlalu tinggi.

**Kesalahan meningkat pada rumah berharga tinggi.** Dari 30 rumah dengan harga aktual tertinggi pada data uji, Linear Regression memprediksi 27 rumah terlalu rendah. MAE kelompok ini mencapai USD 69.371,23, dibandingkan dengan USD 24.816,45 untuk seluruh data uji. Sebagai contoh, rumah dengan harga aktual USD 755.000 diprediksi sekitar USD 453.392.

Model hanya menggunakan enam karakteristik dan tidak memperhitungkan lokasi spesifik maupun perubahan pasar secara langsung. Hasil pengujian berlaku untuk sampel tersebut dan tidak menjamin kinerja yang sama pada rumah baru. Gunakan estimasi sebagai gambaran awal, bukan sebagai harga jual pasti.

## Struktur proyek

```text
ames-housing-streamlit/
├── .streamlit/
│   └── config.toml
├── data/
│   └── ames_housing.csv
├── models/
│   └── .gitkeep
├── .gitignore
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

`app.py` mengatur antarmuka dan navigasi. `train_model.py` memuat fungsi pengambilan dataset, preprocessing, PCA, pelatihan, prediksi, dan evaluasi. `models/.gitkeep` mempertahankan folder kosong di Git. Folder lokal `.venv/` dan `__pycache__/` dikecualikan melalui `.gitignore`.

## Instalasi dan penggunaan di Windows

Buka PowerShell di direktori proyek. Untuk instalasi baru dengan Python 3.13, buat lingkungan virtual dan pasang dependensi sesuai versi dalam `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika CSV sudah tersedia, langsung jalankan aplikasi.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan terminal, biasanya [http://localhost:8501](http://localhost:8501). Tekan **Ctrl+C** untuk menghentikan aplikasi.

### Pengambilan ulang dataset (opsional)

Jalankan perintah berikut hanya jika CSV belum tersedia atau perlu diperbarui. Perintah ini memerlukan internet dan akan menimpa CSV setelah memeriksa dimensi serta kolom dataset.

```powershell
.\.venv\Scripts\python.exe train_model.py
```

## Deployment ke Streamlit Community Cloud

1. Siapkan repositori GitHub yang memuat kode, `requirements.txt`, `.streamlit/config.toml`, dan `data/ames_housing.csv` dengan struktur di atas. Jangan sertakan `.venv/` atau `__pycache__/`.
2. Di Streamlit Community Cloud, buat aplikasi dari repositori tersebut dan pilih branch yang memuat proyek.
3. Tetapkan `app.py` sebagai berkas utama dan pilih Python 3.13 pada pengaturan lanjutan.
4. Jalankan deployment. Setelah aplikasi terbuka, periksa halaman Dataset dan coba formulir Prediksi Harga.

Aplikasi membaca CSV dari repositori sehingga tidak perlu menghubungi OpenML saat dijalankan.