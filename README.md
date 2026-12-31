# 🍃 FreshCheck
### Fruit & Vegetable Freshness Classification

Aplikasi klasifikasi kesegaran buah dan sayuran berbasis **Deep Learning** menggunakan Custom Convolutional Neural Network (CNN) dan MobileNetV2. FreshCheck membantu pengguna mencoba prediksi kategori gambar melalui aplikasi web interaktif.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Project](https://img.shields.io/badge/Project-Academic-green)](#informasi-proyek)

<p align="center">
  <a href="https://fruit-vegetable-image-classification-fipnqbhjqpgk7yazymylad.streamlit.app/"><strong>🚀 Buka Live Demo FreshCheck</strong></a>
</p>

---

## 📑 Daftar Isi

- [Tentang Proyek](#-tentang-proyek)
- [Tujuan](#-tujuan)
- [Dataset](#-dataset)
- [Alur Metodologi](#-alur-metodologi)
- [Model Deep Learning](#-model-deep-learning)
- [Evaluasi Model](#-evaluasi-model)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Teknologi](#-teknologi)
- [Struktur Repository](#-struktur-repository)
- [Instalasi dan Menjalankan Aplikasi](#-instalasi-dan-menjalankan-aplikasi)
- [Informasi Proyek](#-informasi-proyek)
- [Referensi](#-referensi)

## 🍏 Tentang Proyek

**Fruit & Vegetable Freshness Classification** merupakan proyek akhir mata kuliah Deep Learning yang berfokus pada klasifikasi kesegaran buah dan sayuran berdasarkan citra digital. Proyek ini mengimplementasikan dan membandingkan dua pendekatan, yaitu Custom CNN dan transfer learning menggunakan MobileNetV2.

Seluruh proses eksperimen mencakup eksplorasi dataset, preprocessing, pelatihan model, evaluasi, hingga integrasi model ke aplikasi web bernama **FreshCheck**.

## 🎯 Tujuan

- Mengeksplorasi karakteristik dataset citra buah dan sayuran.
- Menyiapkan data untuk proses pelatihan dan evaluasi.
- Membangun model klasifikasi menggunakan Custom CNN.
- Menerapkan transfer learning dengan MobileNetV2.
- Membandingkan hasil kedua model menggunakan metrik evaluasi klasifikasi.
- Mengembangkan aplikasi web interaktif untuk mencoba model.

## 🗂️ Dataset

Dataset yang digunakan adalah **Fresh and Stale Images of Fruits and Vegetables** dari Kaggle.

| Informasi | Keterangan |
|---|---|
| Nama dataset | Fresh and Stale Images of Fruits and Vegetables |
| Sumber | Kaggle |
| Tipe data | Citra buah dan sayuran |
| Target klasifikasi | Fresh dan Stale |

**Sumber dataset:** [Fresh and Stale Images of Fruits and Vegetables – Kaggle](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)

Dataset tidak disertakan dalam repository karena ukuran file. Unduh dataset dari sumber aslinya untuk menjalankan ulang eksperimen notebook.

### Contoh Citra Dataset

Berikut beberapa contoh citra dari kelas fresh dan stale yang digunakan dalam eksperimen.

<p align="center">
  <img src="assets/screenshots/dataset_samples.webp" alt="Contoh citra dataset buah dan sayuran fresh dan stale" width="900">
</p>

### Distribusi Dataset

Visualisasi berikut menunjukkan distribusi jumlah data pada setiap kelas dan pembagian subset setelah preprocessing.

<p align="center">
  <img src="assets/screenshots/data_split.webp" alt="Jumlah data pada training, validation, dan testing" width="700">
</p>

<p align="center">
  <img src="assets/screenshots/class_distribution.webp" alt="Distribusi citra pada setiap kelas" width="900">
</p>

## 🔄 Alur Metodologi

1. **Exploratory Data Analysis (EDA)** — memeriksa struktur dataset, distribusi kelas, dan contoh gambar.
2. **Preprocessing** — menyiapkan label, mengatur ukuran gambar menjadi 128 × 128 piksel, dan membagi data secara stratified.
3. **Training Custom CNN** — melatih model CNN yang dirancang untuk dataset.
4. **Training MobileNetV2** — menerapkan transfer learning menggunakan arsitektur MobileNetV2.
5. **Evaluation** — mengevaluasi model pada data uji dan membandingkan metrik performanya.
6. **Deployment** — mengintegrasikan model ke aplikasi FreshCheck berbasis Streamlit.

Pembagian dataset yang digunakan pada tahap preprocessing adalah:

| Subset | Proporsi |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

## 🧠 Model Deep Learning

### 1. Custom CNN

Model Convolutional Neural Network yang dibangun dan dilatih dari awal untuk mempelajari pola visual pada citra buah dan sayuran.

### 2. MobileNetV2

Arsitektur CNN ringan yang digunakan dengan pendekatan transfer learning. Model pretrained dimanfaatkan sebagai dasar ekstraksi fitur dan disesuaikan untuk tugas klasifikasi proyek.

Kedua model disimpan dalam format Keras `.keras` untuk digunakan pada tahap evaluasi dan aplikasi.

### Kurva Training CNN

<p align="center">
  <img src="assets/screenshots/cnn_training.webp" alt="Kurva accuracy dan loss training CNN" width="900">
</p>

### Kurva Training MobileNetV2

<p align="center">
  <img src="assets/screenshots/mobilenetv2_training.webp" alt="Kurva accuracy dan loss training MobileNetV2" width="900">
</p>

## 📊 Evaluasi Model

Evaluasi dilakukan pada data uji menggunakan metrik berikut:

- **Accuracy** — proporsi prediksi yang benar.
- **Precision** — ketepatan prediksi pada setiap kelas.
- **Recall** — kemampuan model menemukan data yang termasuk dalam kelas tertentu.
- **F1-Score** — keseimbangan antara precision dan recall.
- **Confusion Matrix** — ringkasan prediksi benar dan salah untuk setiap kelas.
- **Classification Report** — laporan metrik klasifikasi per kelas.

Hasil perbandingan eksperimen disimpan pada `artifacts/model_comparison.csv`. Visualisasi berikut memperlihatkan perbandingan metrik kedua model berdasarkan hasil eksperimen.

<p align="center">
  <img src="assets/screenshots/model_comparison.webp" alt="Perbandingan performa CNN dan MobileNetV2" width="900">
</p>

Confusion matrix digunakan untuk melihat prediksi benar dan kesalahan klasifikasi pada masing-masing kelas.

<p align="center">
  <img src="assets/screenshots/confusion_matrix.webp" alt="Confusion matrix CNN dan MobileNetV2" width="1000">
</p>

## ✨ Fitur Aplikasi

FreshCheck menyediakan beberapa halaman utama:

- **Beranda** — pengantar dan ringkasan aplikasi.
- **Klasifikasi Gambar** — mengunggah gambar untuk memperoleh hasil prediksi.
- **Perbandingan Model** — melihat perbandingan hasil evaluasi CNN dan MobileNetV2.
- **Dataset Explorer** — mengeksplorasi ringkasan dataset.
- **Tentang Proyek** — informasi mengenai proyek dan metode yang digunakan.

### 🚀 Live Demo

Aplikasi dapat dicoba secara langsung melalui Streamlit:

**[Launch FreshCheck App](https://fruit-vegetable-image-classification-fipnqbhjqpgk7yazymylad.streamlit.app/)**

### Preview Aplikasi

**Klasifikasi gambar** — pengguna dapat mengunggah citra dan memilih model untuk memperoleh prediksi.

<p align="center">
  <img src="assets/screenshots/classification.webp" alt="Halaman klasifikasi gambar FreshCheck" width="900">
</p>

**Hasil prediksi** — tampilan hasil prediksi dari CNN dan MobileNetV2.

<p align="center">
  <img src="assets/screenshots/prediction_result.webp" alt="Hasil prediksi FreshCheck dari kedua model" width="900">
</p>

**Dataset Explorer** — ringkasan distribusi kelas pada dataset.

<p align="center">
  <img src="assets/screenshots/dataset_explorer.webp" alt="Halaman Dataset Explorer FreshCheck" width="900">
</p>

## 🛠️ Teknologi

| Teknologi | Penggunaan |
|---|---|
| Python | Bahasa pemrograman |
| TensorFlow / Keras | Pengembangan dan pemuatan model |
| Custom CNN | Model klasifikasi |
| MobileNetV2 | Transfer learning |
| NumPy dan Pandas | Pengolahan data |
| Matplotlib dan Plotly | Visualisasi |
| Scikit-learn | Metrik dan evaluasi |
| Streamlit | Aplikasi web |
| Google Colab | Eksperimen dan pelatihan model |
| Visual Studio Code | Pengembangan aplikasi |

## 📁 Struktur Repository

```text
fruit-vegetable-image-classification/
├── .streamlit/             # Konfigurasi tampilan Streamlit
├── artifacts/              # Metadata kelas dan hasil evaluasi
│   ├── class_names.json
│   └── model_comparison.csv
├── assets/
│   └── screenshots/        # Screenshot dataset, training, evaluasi, dan aplikasi
├── models/                 # Model hasil pelatihan
│   ├── cnn_model.keras
│   └── mobilenetv2_model.keras
├── notebooks/              # Notebook eksperimen
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_cnn.ipynb
│   ├── 04_mobilenetv2.ipynb
│   └── 05_evaluation.ipynb
├── app.py                  # Aplikasi FreshCheck
├── README.md
├── requirements.txt
└── .gitignore
```

## 💻 Instalasi dan Menjalankan Aplikasi

### Prasyarat

- Python sesuai versi yang didukung oleh dependensi proyek.
- Git.
- File model dan artefak yang diperlukan aplikasi.

### 1. Clone repository

```bash
git clone https://github.com/NuurSyifa/fruit-vegetable-image-classification.git
cd fruit-vegetable-image-classification
```

### 2. Buat virtual environment

```bash
python -m venv .venv
```

Aktifkan environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Instal dependensi

```bash
pip install -r requirements.txt
```

### 4. Pastikan file model dan artefak tersedia

Aplikasi menggunakan file berikut:

- `models/cnn_model.keras`
- `models/mobilenetv2_model.keras`
- `artifacts/class_names.json`
- `artifacts/model_comparison.csv`

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

## 🎓 Informasi Proyek

| Detail | Keterangan |
|---|---|
| Nama proyek | Fruit & Vegetable Freshness Classification |
| Nama aplikasi | FreshCheck |
| Mata kuliah | Deep Learning |
| Institusi | Universitas Muhammadiyah Malang |
| Pengembang | Nuur Syifa |
| Metode | Custom CNN dan MobileNetV2 |

## 📚 Referensi

1. [Fresh and Stale Images of Fruits and Vegetables – Kaggle Dataset](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)
2. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
3. [TensorFlow Documentation](https://www.tensorflow.org/)
4. [Streamlit Documentation](https://docs.streamlit.io/)
5. [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

> **Catatan:** FreshCheck merupakan proyek akademik untuk demonstrasi klasifikasi citra. Hasil prediksi model bukan jaminan keamanan, kelayakan konsumsi, atau kualitas pangan.

<p align="center">
  <strong>FreshCheck — Making freshness classification easier with Deep Learning 🍃</strong>
</p>
