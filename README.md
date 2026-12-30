# 🍃 Fruit & Vegetable Freshness Classification

### Comparing Custom CNN and MobileNetV2 for Image-Based Freshness Classification

A deep learning final project that explores image classification of fresh and stale fruits and vegetables using two model architectures: a **Custom Convolutional Neural Network (CNN)** and **MobileNetV2**.

The project includes dataset exploration, preprocessing, model training, evaluation, and a Streamlit-based web application.

---

## 📌 Project Overview

Freshness classification from images is an image-recognition task in which a model learns visual patterns from labeled fruit and vegetable images. This project compares a CNN built for the task with MobileNetV2 using transfer learning.

The goal is to evaluate both approaches under the same dataset split and present their predictions and evaluation results through a simple web interface.

## 🎯 Objectives

- Explore and prepare a fruit and vegetable image dataset.
- Build and train a custom CNN image-classification model.
- Apply transfer learning with MobileNetV2.
- Evaluate and compare both models using classification metrics.
- Develop an interactive application for image prediction and model comparison.

## 🗂️ Dataset

**Dataset:** Fresh and Stale Images of Fruits and Vegetables  
**Source:** Kaggle  
**Link:** [Open dataset on Kaggle](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)

The dataset contains images intended for fresh-versus-stale classification. The final image count, class distribution, and exact class labels used by the experiments should be taken from the preprocessing outputs in this repository.

> The dataset itself is not included in this repository because of its size. Please download it from the original Kaggle source.

## 🔬 Workflow

1. **Exploratory Data Analysis (EDA):** inspect the dataset structure, image counts, class distribution, and sample images.
2. **Preprocessing:** validate image files, prepare labels, split the data, and configure the image input pipeline.
3. **CNN training:** train a custom convolutional neural network.
4. **MobileNetV2 training:** use a pretrained MobileNetV2 backbone and fine-tune it for the classification task.
5. **Evaluation:** evaluate both models on the same test split and compare their results.
6. **Deployment:** provide an interactive Streamlit application for image classification and model comparison.

## 🧠 Models

### Custom CNN
A convolutional neural network trained for the fruit and vegetable freshness classification task. Its convolution and pooling layers learn image features from the training data.

### MobileNetV2
A lightweight convolutional architecture initialized with pretrained ImageNet weights. Transfer learning is used to adapt the feature extractor to this project's classes.

## 📊 Evaluation

The models are compared using metrics calculated on the held-out test set:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix
- Classification report

**Final metric values will be documented from the actual evaluation output.** No benchmark values are stated here until the exported evaluation file is added.

## 🖥️ Web Application

The planned Streamlit interface includes:

- **Home dashboard:** project overview and available model information.
- **Image classification:** upload an image and view predictions.
- **Model comparison:** inspect evaluation metrics and charts.
- **Dataset explorer:** view class distribution from preprocessing artifacts.
- **About:** project objectives and technologies.

Screenshots and the public demo URL will be added after the application has been tested and deployed.

## 🛠️ Technology Stack

- Python
- TensorFlow / Keras
- Custom CNN
- MobileNetV2
- NumPy and Pandas
- Matplotlib
- Streamlit
- Plotly
- Google Colab
- Visual Studio Code

## 🚀 Run Locally

### 1. Clone this repository

```bash
git clone https://github.com/NuurSyifa/fruit-vegetable-image-classification.git
cd fruit-vegetable-image-classification
```

### 2. Create and activate a virtual environment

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

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the required model and artifact files

Place the trained model files and metadata in the paths expected by the application:

- `models/cnn_model.keras`
- `models/mobilenetv2_model.keras`
- `artifacts/class_names.json`
- `artifacts/model_comparison.csv`

The dataset and trained model files are not bundled in this README update. Large model files may need Git LFS or external storage.

### 5. Start the Streamlit application

```bash
streamlit run app.py
```

## 📁 Repository Structure

```text
fruit-vegetable-image-classification/
├── artifacts/       # Class labels and evaluation outputs
├── assets/          # Application screenshots and visuals
├── models/          # Trained model files (not committed by default)
├── notebooks/       # EDA, preprocessing, training, and evaluation
├── app.py           # Streamlit application
├── requirements.txt # Python dependencies
└── README.md
```

## ⚠️ Disclaimer

This project is developed for academic and educational purposes. Model predictions are based on visual patterns learned from the dataset and are not a guarantee of food safety or actual product quality. Prediction results may be affected by lighting, image quality, background, and differences between uploaded images and the training data.

## 👩‍💻 Project Information

- **Project:** Fruit & Vegetable Freshness Classification
- **Course:** Deep Learning
- **Institution:** Universitas Muhammadiyah Malang
- **Approach:** Image classification with CNN and MobileNetV2

---

*Made for learning and experimentation with deep learning.*
