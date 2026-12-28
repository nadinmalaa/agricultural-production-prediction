# 🌾 AgriVision AI
### Deep Learning-Based Agricultural Production Prediction & Comparative Analytics Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agrivision-ai-nadin.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TabNet](https://img.shields.io/badge/TabNet-Tabular%20DL-success)](https://github.com/dreamquark-ai/tabnet)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Smart%20Agriculture-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20R%C2%B2%20Score-0.9771-brightgreen" alt="Best R2 Score">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Two models">
  <img src="https://img.shields.io/badge/Features-28-purple" alt="28 input features">
  <img src="https://img.shields.io/badge/Dataset-75%2C000%20Rows-8B5CF6" alt="75,000 rows">
</div>

<div align="center">
  <h3>Data-driven agriculture for smarter, sustainable yields.</h3>
  <p>Analyze · Predict · Optimize</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Results & Performance Comparison](#-results--performance-comparison)
- [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Contributors](#-contributors)
- [Acknowledgments](#-acknowledgments)
- [License](#-license)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**AgriVision AI** adalah aplikasi web *deep learning* interaktif berbasis **Streamlit** untuk memprediksi volume produksi pertanian (`production_tons`) berdasarkan karakteristik lahan, teknologi pertanian cerdas (*smart farming*), kondisi cuaca, serta faktor lingkungan. Proyek ini membandingkan kinerja dua arsitektur *deep learning* untuk regresi data tabular: **TabNet Regressor** dan **Feedforward Neural Network (FNN)**.

### 🎓 Academic Context

- **Developer:** Nadin Mala Aprilia
- **Student ID (NIM):** 202510370110134
- **Course:** Machine Learning
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)

### Latar Belakang & Tujuan Pengembangan
Pertanian modern semakin bergantung pada pengambilan keputusan berbasis data untuk mengoptimalkan hasil panen, efisiensi sumber daya, dan keberlanjutan. Estimasi produksi pertanian melibatkan banyak variabel yang saling berinteraksi secara kompleks—mulai dari luas lahan, jenis tanaman, cuaca, hingga tingkat adopsi teknologi AI dan IoT.

**Tujuan utama proyek ini adalah:**
- Membangun sistem prediksi produksi pertanian berbasis *deep learning* yang mudah diakses melalui antarmuka web.
- Membandingkan performa **TabNet Regressor** dan **Feedforward Neural Network (FNN)** dalam memodelkan data tabular pertanian berskala besar.
- Menyediakan fitur prediksi tunggal (*single prediction*) maupun massal (*batch prediction CSV*) yang siap digunakan.

---

## 📊 Dataset

| Attribute | Description |
| :--- | :--- |
| **Dataset** | AI-Powered Agriculture: The Future of Crop Production |
| **Source** | [Kaggle — AI-Powered Agriculture](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production) |
| **Total Records** | 75,000 baris data pertanian |
| **Input Features** | 28 fitur asli (numerik & kategorikal) |
| **Target Variable** | `production_tons` (numerik kontinu, dalam satuan ton) |
| **Task Type** | Tabular Regression |

### Deskripsi Fitur Input (28 Fitur)
- **Informasi Lahan (8 fitur):** `year`, `region`, `country`, `crop`, `farm_size_hectares`, `farm_type`, `soil_type`, `irrigation_type`
- **Teknologi & Cuaca (10 fitur):** `ai_system_used`, `technology_stack`, `ai_adoption_score`, `mechanization_index`, `iot_sensor_density_per_ha`, `drone_usage_hours_per_month`, `satellite_monitoring_score`, `avg_temperature_c`, `annual_rainfall_mm`, `soil_moisture_percent`
- **Sumber Daya & Lingkungan (10 fitur):** `fertilizer_kg_per_ha`, `pesticide_litre_per_ha`, `water_use_m3_per_ha`, `climate_stress_index`, `disease_risk_score`, `pest_risk_score`, `operational_cost_usd_per_ha`, `market_price_usd_per_ton`, `carbon_emission_kgco2e_per_ha`, `sustainability_score`

---

## ⚙️ Data Preprocessing

```text
Kaggle Agricultural Dataset (75,000 rows, 28 features)
    ↓
Exploratory Data Analysis (EDA)
    ↓
Feature Preprocessing Pipeline (models/preprocessor.pkl)
    ↓
Target Scaling (models/target_scaler.pkl)
    ↓
Model Training & Evaluation (TabNet vs FNN)
    ↓
Inverse Transform Predictions → Production (Tons)

```

Seluruh transformasi fitur dan penskalaan target disimpan dalam `models/preprocessor.pkl` dan `models/target_scaler.pkl` agar proses inferensi di aplikasi web tetap konsisten dengan tahap pelatihan.

---

## 🏗️ Models Architecture

### 1️⃣ TabNet Regressor (`pytorch-tabnet`)

* Arsitektur *deep learning* berbasis *attention* yang dirancang khusus untuk data tabular.
* Menggunakan mekanisme *sequential attention* untuk memilih fitur paling relevan pada setiap tahap keputusan sehingga menghasilkan akurasi tinggi dan interpretabilitas yang baik.
* **Kinerja:** Menghasilkan tingkat kesalahan terendah (MAE **54.2764** ton; RMSE **115.9154** ton) dan kemampuan penjelasan variansi tertinggi (R² **0.9771**).

### 2️⃣ Feedforward Neural Network (PyTorch)

Model *multi-layer perceptron* (MLP) berbasis PyTorch dengan arsitektur *fully connected layers*:

```text
Input (preprocessed features)
    ↓
Linear(input_size → 128) → ReLU → Dropout(0.2)
    ↓
Linear(128 → 64) → ReLU → Dropout(0.2)
    ↓
Linear(64 → 32) → ReLU
    ↓
Linear(32 → 1)  → Predicted Production (scaled)

```

* **Kinerja:** Memberikan performa yang sangat kompetitif dan stabil (R² **0.9735**), namun memiliki tingkat kesalahan sedikit lebih tinggi dibandingkan TabNet (MAE **60.9777** ton; RMSE **124.5463** ton).

---

## 📈 Results & Performance Comparison

### 🏆 Tabel Perbandingan Metrik Evaluasi

| Metric | TabNet Regressor | FNN (PyTorch) | Best Model |
| --- | --- | --- | --- |
| **MAE** (tons) | **54.2764** | 60.9777 | TabNet |
| **MSE** | **13,436.3789** | 15,511.7686 | TabNet |
| **RMSE** (tons) | **115.9154** | 124.5463 | TabNet |
| **R² Score** | **0.9771** | 0.9735 | TabNet |

```text
R² Score Comparison:
TabNet Regressor  ████████████████████████████████████████  0.9771
FNN (PyTorch)     ███████████████████████████████████████   0.9735

```

### 📊 Visualisasi Evaluasi Model

#### Actual vs Predicted
![Actual vs Predicted](./results/actual_vs_predicted.png)

#### MAE & RMSE Comparison
![MAE & RMSE Comparison](./results/mae_rmse_comparison.png)

#### R² Score Comparison
![R2 Score Comparison](./results/r2_score_comparison.png)

### 💡 Analisis & Kesimpulan

Berdasarkan hasil pengujian, **TabNet Regressor** mengungguli **Feedforward Neural Network (FNN)** pada seluruh metrik evaluasi—dengan nilai **MAE (54,28 vs 60,98)** yang lebih rendah, **RMSE (115,92 vs 124,55)** yang lebih rendah, serta **R² Score (0,9771 vs 0,9735)** yang lebih tinggi. Oleh karena itu, **TabNet Regressor** dipilih sebagai model terbaik untuk memprediksi volume produksi pertanian pada proyek ini.

---

## 🔍 Exploratory Data Analysis (EDA)

#### Production Distribution
![Production Distribution](./results/agricultural_production_distribution.png)

#### Crop Distribution
![Crop Distribution](./results/crop_distribution.png)

#### Average Production by Crop
![Average Production by Crop](./results/avg_production_by_crop.png)

#### Farm Size vs Production
![Farm Size vs Production](./results/farm_size_vs_production.png)

#### Correlation Heatmap
![Correlation Heatmap](./results/correlation_heatmap.png)

---

## 🎨 Key Features

* **📊 Dashboard Interaktif:** Ringkasan proyek, tabel metrik evaluasi model, grafik perbandingan Plotly interaktif (MAE, RMSE, dan R² Score), serta sorotan model terbaik.
* **🔮 Prediksi Tunggal (*Single Prediction*):** Formulir input manual untuk 28 fitur pertanian dengan hasil prediksi instan dari kedua model, rata-rata prediksi, selisih antarmodel, dan tombol unduh CSV.
* **📁 Prediksi Massal (*Batch Prediction CSV*):** Unggah file CSV berisi 28 fitur yang diperlukan untuk menjalankan prediksi sekaligus dengan TabNet dan FNN, pratinjau hasil, dan unduh output CSV.
* **ℹ️ Dokumentasi Proyek (*About Project*):** Penjelasan lengkap tujuan penelitian, informasi dataset, arsitektur model, hasil evaluasi, dan kesimpulan.

---

## 🚀 Installation

### Prerequisites

* Python 3.10+
* Git & pip

### Step-by-Step Setup

1. **Clone repositori ini**
```bash
git clone https://github.com/nadinmalaa/agricultural-production-prediction.git
cd agricultural-production-prediction

```


2. **Buat dan aktifkan *virtual environment* (disarankan)**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

```


3. **Instal seluruh dependensi**
```bash
pip install -r requirements.txt

```


4. **Jalankan aplikasi Streamlit**
```bash
streamlit run app.py

```


5. Aplikasi akan terbuka secara otomatis di browser pada alamat `http://localhost:8501`.

---

## 💻 Usage

1. Buka aplikasi web **AgriVision AI** secara lokal atau melalui tautan live demo.
2. Pilih menu **Dashboard** untuk meninjau metrik dan perbandingan model secara interaktif.
3. Pilih **Single Prediction** untuk memasukkan 28 parameter lahan secara manual dan mendapatkan estimasi produksi dalam satuan ton.
4. Pilih **Batch Prediction** untuk mengunggah file CSV berisi banyak data pertanian sekaligus dan mengunduh hasil prediksinya.

---

## 🌐 Live Demo

**Public Demo:** [AgriVision AI — Streamlit App](https://agrivision-ai-nadin.streamlit.app/)

---

## 📁 Project Structure

```text
agricultural-production-prediction/
├── models/
│   ├── fnn_model.pth               # Trained PyTorch FNN model
│   ├── preprocessor.pkl            # Saved feature preprocessing pipeline
│   ├── tabnet_model.zip            # Trained TabNet Regressor model
│   └── target_scaler.pkl           # Saved target scaler
├── notebooks/
│   └── agrivision_training.ipynb   # Data exploration, training & evaluation notebook
├── results/
│   ├── actual_vs_predicted.png
│   ├── agricultural_production_distribution.png
│   ├── avg_production_by_crop.png
│   ├── correlation_heatmap.png
│   ├── crop_distribution.png
│   ├── farm_size_vs_production.png
│   ├── mae_rmse_comparison.png
│   └── r2_score_comparison.png
├── .gitignore
├── app.py                          # Main Streamlit web application
├── LICENSE                         # MIT License
├── README.md                       # Project documentation
└── requirements.txt                # Python dependencies

```

---

## 🛠️ Technologies Used

**Programming & Data Processing**  
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

**Machine Learning & Deep Learning**  
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TabNet](https://img.shields.io/badge/PyTorch--TabNet-1B4332?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

**Visualization & Web Deployment**  
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

**Tools & Version Control**  
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![VS Code](https://img.shields.io/badge/VS%20Code-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

---

## 📈 Future Improvements

1. **Integrasi Data Real-Time:** Menghubungkan model dengan sensor IoT atau API cuaca untuk prediksi produksi yang lebih dinamis.
2. **Hyperparameter Tuning Lanjutan:** Eksplorasi optimasi lebih lanjut (seperti Optuna) pada TabNet dan FNN untuk menekan nilai error lebih rendah lagi.
3. **Interpretabilitas Model:** Menambahkan visualisasi *feature importance* lokal dari *attention mask* TabNet agar pengguna tahu faktor lahan mana yang paling memengaruhi prediksi.
4. **Perluasan Model:** Menambahkan pembanding model berbasis *gradient boosting* (seperti XGBoost atau LightGBM) sebagai *baseline* tambahan.

---

## 📚 References

- **Dataset:** Abdul Malik Lodhra. *AI-Powered Agriculture: The Future of Crop Production*. Kaggle. [Dataset Page](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production)
- **Model Architecture:** Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence. [Paper](https://arxiv.org/abs/1908.07442)
- **Dokumentasi Tools:** [PyTorch](https://pytorch.org/docs/stable/index.html) · [PyTorch-TabNet](https://github.com/dreamquark-ai/tabnet) · [Scikit-learn](https://scikit-learn.org/stable/) · [Streamlit](https://docs.streamlit.io/)

---

## 👩‍💻 Contributors

**Nadin Mala Aprilia** — Machine Learning & Web Application Developer

* **NIM:** 202510370110134
* **Institution:** Universitas Muhammadiyah Malang
* **Course:** Machine Learning (UAP)
* **GitHub:** [@nadinmalaa](https://github.com/nadinmalaa)

---

## 🙏 Acknowledgments

* Penyedia dataset *AI-Powered Agriculture: The Future of Crop Production* di Kaggle.
* PyTorch, `pytorch-tabnet`, Scikit-learn, dan Streamlit atas *framework* *open-source* yang digunakan.
* Mata kuliah Machine Learning serta Laboratorium Informatika, **Universitas Muhammadiyah Malang**.

---

## 📝 License

Proyek ini dilisensikan di bawah **MIT License**. Lihat berkas [LICENSE](https://github.com/nadinmalaa/agricultural-production-prediction/blob/main/LICENSE) untuk detail selengkapnya.

---

## 📞 Contact

### Project Links

- **Repository:** [AgriVision AI on GitHub](https://github.com/nadinmalaa/agricultural-production-prediction)
- **Dataset:** [AI-Powered Agriculture on Kaggle](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production)
- **Live Demo:** [AgriVision AI on Streamlit Cloud](https://agrivision-ai-nadin.streamlit.app/)
- **Developer:** Nadin Mala Aprilia — [GitHub](https://github.com/nadinmalaa)

<div align="center">
  <p>⭐ <strong>Star this repository if you found it helpful!</strong></p>
  <p>Made for the Machine Learning Final Project (UAP) — Universitas Muhammadiyah Malang.</p>
</div>

---

## 📊 Quick Stats

| Metric | Value |
| :--- | :--- |
| **Best R² Score** | `0.9771` (TabNet Regressor) |
| **Lowest MAE** | `54.2764` tons (TabNet Regressor) |
| **Lowest MSE** | `13,436.3789` (TabNet Regressor) |
| **Lowest RMSE** | `115.9154` tons (TabNet Regressor) |
| **Models Trained** | 2 (TabNet & FNN) |
| **Input Features** | 28 features |
| **Total Dataset Records** | 75,000 rows |
| **Target Variable** | `production_tons` |

---

<div align="center">
  <sub>Last Updated: December 2026</sub>
</div>