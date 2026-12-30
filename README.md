# 🍃 Fruit & Vegetable Freshness Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/Project-Academic-green)](#informasi-proyek)

Proyek akhir mata kuliah Deep Learning untuk mengklasifikasikan kesegaran buah dan sayuran berdasarkan citra menggunakan **Custom Convolutional Neural Network (CNN)** dan **MobileNetV2**.

## Deskripsi

Proyek ini membandingkan dua pendekatan deep learning dalam mengidentifikasi gambar buah dan sayuran ke dalam kategori **segar** dan **tidak segar**. Tahapan pengerjaan meliputi eksplorasi data, preprocessing, pelatihan model, evaluasi, dan pengembangan aplikasi web menggunakan Streamlit.

## Tujuan

- Menyiapkan dan mengeksplorasi dataset citra buah dan sayuran.
- Membangun model klasifikasi menggunakan Custom CNN.
- Menerapkan transfer learning menggunakan MobileNetV2.
- Membandingkan performa kedua model berdasarkan metrik evaluasi.
- Mengembangkan aplikasi web untuk mencoba prediksi model.

## Dataset

Dataset yang digunakan adalah **Fresh and Stale Images of Fruits and Vegetables** dari Kaggle.

- Sumber: [Kaggle – Fresh and Stale Images of Fruits and Vegetables](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)
- Kategori: segar dan tidak segar.
- Dataset tidak disimpan di repository karena ukuran file yang besar. Silakan unduh dari sumber aslinya.

## Metodologi

| Tahap | Keterangan |
|---|---|
| EDA | Memeriksa struktur dataset, distribusi kelas, dan contoh citra. |
| Preprocessing | Menyiapkan label, ukuran citra, serta pembagian data train, validation, dan test. |
| Custom CNN | Melatih CNN yang dirancang untuk klasifikasi pada dataset. |
| MobileNetV2 | Menggunakan transfer learning dan fine-tuning. |
| Evaluasi | Membandingkan performa kedua model pada data uji. |
| Aplikasi | Mengintegrasikan model ke aplikasi berbasis Streamlit. |

## Model

**Custom CNN**  
Model CNN yang dilatih untuk mempelajari fitur visual dari gambar buah dan sayuran.

**MobileNetV2**  
Model CNN ringan dengan bobot pretrained yang digunakan melalui pendekatan transfer learning.

## Evaluasi

Performa model dievaluasi menggunakan:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

Hasil perbandingan akan ditampilkan berdasarkan keluaran eksperimen pada notebook evaluasi. Nilai metrik tidak dicantumkan sebelum hasil aktual tersedia.

## Aplikasi Web

Aplikasi **FreshCheck** dikembangkan menggunakan Streamlit dengan fitur:

- Prediksi kesegaran gambar menggunakan model yang tersedia.
- Tampilan skor keyakinan prediksi.
- Perbandingan metrik CNN dan MobileNetV2.
- Eksplorasi ringkasan dataset.

Screenshot aplikasi dan tautan demo akan ditambahkan setelah aplikasi selesai diuji dan dipublikasikan.

## Teknologi

- Python
- TensorFlow / Keras
- Custom CNN
- MobileNetV2
- NumPy dan Pandas
- Matplotlib dan Plotly
- Streamlit
- Google Colab
- Visual Studio Code

## Struktur Repository

```text
fruit-vegetable-image-classification/
├── artifacts/        # Metadata kelas dan hasil evaluasi
├── assets/           # Aset dan screenshot aplikasi
├── models/           # Model hasil pelatihan
├── notebooks/        # Notebook eksperimen
├── app.py            # Aplikasi Streamlit
├── requirements.txt  # Dependensi proyek
└── README.md
```

## Instalasi dan Menjalankan Aplikasi

1. Clone repository:

```bash
git clone https://github.com/NuurSyifa/fruit-vegetable-image-classification.git
cd fruit-vegetable-image-classification
```

2. Buat virtual environment dan aktifkan:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\\Scripts\\activate
```

macOS / Linux:
```bash
source .venv/bin/activate
```

3. Instal dependensi:

```bash
pip install -r requirements.txt
```

4. Siapkan file model dan artefak pada folder yang sesuai:

- `models/cnn_model.keras`
- `models/mobilenetv2_model.keras`
- `artifacts/class_names.json`
- `artifacts/model_comparison.csv`

5. Jalankan aplikasi:

```bash
streamlit run app.py
```

## Informasi Proyek

- **Mata Kuliah:** Deep Learning
- **Institusi:** Universitas Muhammadiyah Malang
- **Topik:** Klasifikasi kesegaran buah dan sayuran
- **Metode:** Custom CNN dan MobileNetV2

> Proyek ini dibuat untuk keperluan akademik dan edukasi. Hasil klasifikasi merupakan prediksi berdasarkan citra, bukan jaminan keamanan atau kualitas pangan.
