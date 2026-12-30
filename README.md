# 🍃 Fruit & Vegetable Freshness Classification

### Membandingkan Custom CNN dan MobileNetV2 untuk Klasifikasi Kesegaran Buah dan Sayuran

Proyek akhir deep learning ini membahas klasifikasi citra buah dan sayuran ke dalam kategori segar dan tidak segar menggunakan dua arsitektur, yaitu **Custom Convolutional Neural Network (CNN)** dan **MobileNetV2**.

Proyek mencakup eksplorasi dataset, preprocessing, pelatihan model, evaluasi, serta pengembangan aplikasi web menggunakan Streamlit.

---

## 📌 Gambaran Umum Proyek

Klasifikasi kesegaran melalui citra merupakan tugas pengenalan gambar. Model mempelajari pola visual dari gambar buah dan sayuran yang telah diberi label. Pada proyek ini, performa CNN yang dibangun untuk tugas klasifikasi dibandingkan dengan MobileNetV2 yang menggunakan pendekatan transfer learning.

Tujuan perbandingan ini adalah mengevaluasi kedua pendekatan menggunakan pembagian dataset yang sama dan menampilkan hasil prediksi serta evaluasi melalui aplikasi web.

## 🎯 Tujuan

- Mengeksplorasi dan menyiapkan dataset citra buah dan sayuran.
- Membangun serta melatih model klasifikasi menggunakan CNN.
- Menerapkan transfer learning menggunakan MobileNetV2.
- Mengevaluasi dan membandingkan kedua model dengan metrik klasifikasi.
- Mengembangkan aplikasi interaktif untuk prediksi gambar dan perbandingan model.

## 🗂️ Dataset

**Nama Dataset:** Fresh and Stale Images of Fruits and Vegetables  
**Sumber:** Kaggle  
**Tautan:** [Buka dataset di Kaggle](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)

Dataset berisi gambar yang digunakan untuk klasifikasi kategori segar dan tidak segar. Jumlah akhir gambar, distribusi kelas, dan label yang digunakan dalam eksperimen akan mengacu pada hasil preprocessing.

> Dataset tidak disertakan langsung dalam repository karena ukuran filenya cukup besar. Dataset dapat diunduh melalui tautan sumber Kaggle di atas.

## 🔬 Alur Pengerjaan

1. **Exploratory Data Analysis (EDA):** memeriksa struktur dataset, jumlah gambar, distribusi kelas, dan contoh gambar.
2. **Preprocessing:** memvalidasi file gambar, menyiapkan label, membagi dataset, dan mengatur pipeline input gambar.
3. **Pelatihan CNN:** melatih model Convolutional Neural Network yang dibangun untuk proyek ini.
4. **Pelatihan MobileNetV2:** menggunakan MobileNetV2 pretrained dan melakukan fine-tuning untuk tugas klasifikasi.
5. **Evaluasi:** menguji kedua model pada data uji yang sama dan membandingkan hasilnya.
6. **Deployment:** menyediakan aplikasi Streamlit interaktif untuk klasifikasi gambar dan perbandingan model.

## 🧠 Arsitektur Model

### Custom CNN

Convolutional Neural Network yang dilatih untuk tugas klasifikasi kesegaran buah dan sayuran. Lapisan konvolusi dan pooling digunakan untuk mempelajari fitur visual dari data pelatihan.

### MobileNetV2

Arsitektur convolutional neural network ringan yang menggunakan bobot pretrained ImageNet. Transfer learning diterapkan untuk menyesuaikan ekstraksi fitur dengan kelas pada proyek ini.

## 📊 Evaluasi Model

Kedua model dibandingkan menggunakan metrik yang dihitung pada data uji:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix
- Classification Report

**Nilai akhir metrik akan diisi berdasarkan hasil evaluasi eksperimen yang sebenarnya.** Angka performa tidak dicantumkan sebelum file hasil evaluasi tersedia.

## 🖥️ Aplikasi Web

Antarmuka Streamlit dirancang memiliki fitur berikut:

- **Dashboard Beranda:** ringkasan proyek dan informasi ketersediaan model.
- **Klasifikasi Gambar:** mengunggah gambar dan melihat hasil prediksi.
- **Perbandingan Model:** melihat metrik evaluasi dan grafik perbandingan.
- **Dataset Explorer:** melihat distribusi kelas berdasarkan hasil preprocessing.
- **Tentang Proyek:** informasi tujuan dan teknologi yang digunakan.

Screenshot aplikasi dan tautan demo publik akan ditambahkan setelah aplikasi selesai diuji dan di-deploy.

## 🛠️ Teknologi yang Digunakan

- Python
- TensorFlow / Keras
- Custom CNN
- MobileNetV2
- NumPy dan Pandas
- Matplotlib
- Streamlit
- Plotly
- Google Colab
- Visual Studio Code

## 🚀 Instalasi dan Menjalankan Aplikasi

### 1. Clone repository

```bash
git clone https://github.com/NuurSyifa/fruit-vegetable-image-classification.git
cd fruit-vegetable-image-classification
```

### 2. Buat dan aktifkan virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Instal library yang dibutuhkan

```bash
pip install -r requirements.txt
```

### 4. Siapkan file model dan artefak

Letakkan file model hasil pelatihan dan metadata pada lokasi yang dibaca aplikasi:

- `models/cnn_model.keras`
- `models/mobilenetv2_model.keras`
- `artifacts/class_names.json`
- `artifacts/model_comparison.csv`

Dataset dan file model hasil pelatihan tidak disertakan dalam pembaruan README ini. Jika ukuran model terlalu besar, gunakan Git LFS atau penyimpanan eksternal.

### 5. Jalankan aplikasi Streamlit

```bash
streamlit run app.py
```

## 📁 Struktur Repository

```text
fruit-vegetable-image-classification/
├── artifacts/       # Label kelas dan hasil evaluasi
├── assets/          # Screenshot aplikasi dan aset visual
├── models/          # File model hasil pelatihan
├── notebooks/       # Notebook EDA, preprocessing, training, evaluasi
├── app.py           # Aplikasi Streamlit
├── requirements.txt # Daftar dependensi Python
└── README.md
```

## ⚠️ Catatan Penggunaan

Proyek ini dikembangkan untuk keperluan akademik dan edukasi. Prediksi model didasarkan pada pola visual yang dipelajari dari dataset dan bukan jaminan keamanan pangan atau kualitas produk yang sebenarnya. Hasil prediksi dapat dipengaruhi oleh pencahayaan, kualitas gambar, latar belakang, serta perbedaan gambar yang diunggah dengan data pelatihan.

## 👩‍💻 Informasi Proyek

- **Proyek:** Fruit & Vegetable Freshness Classification
- **Mata Kuliah:** Deep Learning
- **Institusi:** Universitas Muhammadiyah Malang
- **Metode:** Klasifikasi citra menggunakan CNN dan MobileNetV2

---

*Dikembangkan untuk pembelajaran dan eksperimen deep learning.*
