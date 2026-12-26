# 🌾 AgriVision AI — Prediksi Produksi Pertanian

**AgriVision AI** adalah aplikasi web *deep learning* interaktif berbasis **Streamlit** untuk memprediksi hasil produksi pertanian (`production_tons`) berdasarkan karakteristik lahan, teknologi pertanian cerdas (*smart farming*), cuaca, dan kondisi lingkungan. Proyek ini membandingkan dua arsitektur *deep learning* untuk regresi data tabular: **TabNet Regressor** dan **Feedforward Neural Network (FNN)**.

---

## 1. Gambaran Umum & Tujuan Penelitian

Pertanian modern semakin bergantung pada pengambilan keputusan berbasis data untuk mengoptimalkan hasil panen, efisiensi sumber daya, dan keberlanjutan. Tujuan utama penelitian ini adalah **membandingkan performa prediksi antara model TabNet dan Feedforward Neural Network (FNN)** dalam mengestimasi volume produksi pertanian di berbagai wilayah, jenis tanaman, dan praktik pertanian.

### Fitur Utama Aplikasi
- **Dashboard Interaktif:** Ringkasan proyek, tabel metrik evaluasi model, grafik perbandingan Plotly interaktif (MAE, RMSE, dan R² Score), serta sorotan model terbaik.
- **Prediksi Tunggal (*Single Prediction*):** Formulir input manual untuk 28 fitur pertanian dengan hasil prediksi instan dari kedua model, nilai rata-rata, selisih antarmodel, serta tombol unduh hasil ke CSV.
- **Prediksi Massal (*Batch Prediction CSV*):** Unggah file CSV berisi 28 fitur yang diperlukan untuk menjalankan prediksi sekaligus dengan TabNet dan FNN, pratinjau hasil, dan unduh output CSV.
- **Dokumentasi Proyek (*About Project*):** Penjelasan lengkap tujuan penelitian, informasi dataset, arsitektur model, hasil evaluasi, dan kesimpulan.

---

## 2. Deskripsi Dataset

- **Sumber Dataset:** [AI-Powered Agriculture: The Future of Crop Production](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production) (Kaggle)
- **Jumlah Data:** 75.000 baris data pertanian
- **Fitur Input:** 28 fitur asli
  - **Informasi Lahan:** `year`, `region`, `country`, `crop`, `farm_size_hectares`, `farm_type`, `soil_type`, `irrigation_type`
  - **Teknologi & Cuaca:** `ai_system_used`, `technology_stack`, `ai_adoption_score`, `mechanization_index`, `iot_sensor_density_per_ha`, `drone_usage_hours_per_month`, `satellite_monitoring_score`, `avg_temperature_c`, `annual_rainfall_mm`, `soil_moisture_percent`
  - **Sumber Daya & Lingkungan:** `fertilizer_kg_per_ha`, `pesticide_litre_per_ha`, `water_use_m3_per_ha`, `climate_stress_index`, `disease_risk_score`, `pest_risk_score`, `operational_cost_usd_per_ha`, `market_price_usd_per_ton`, `carbon_emission_kgco2e_per_ha`, `sustainability_score`
- **Target Prediksi:** `production_tons` (numerik kontinu, dalam satuan ton)

---

## 3. Metodologi & Model Deep Learning

Sebelum proses pelatihan, fitur input diproses menggunakan *pipeline* `scikit-learn` yang telah disimpan (`models/preprocessor.pkl`), dan variabel target diskalakan dengan `models/target_scaler.pkl`. Saat inferensi, hasil prediksi dikembalikan ke skala aslinya (ton).

### Model 1: TabNet Regressor (`pytorch-tabnet`)
- Arsitektur *deep learning* berbasis *attention* yang dirancang khusus untuk data tabular.
- Menggunakan mekanisme *sequential attention* untuk memilih fitur paling relevan pada setiap tahap keputusan, sehingga memberikan akurasi tinggi dan interpretabilitas yang baik.

### Model 2: Feedforward Neural Network (PyTorch)
- Model *multi-layer perceptron* (MLP) berbasis PyTorch dengan susunan *fully connected layers*:
  - `Linear(input_size → 128)` → `ReLU` → `Dropout(0.2)`
  - `Linear(128 → 64)` → `ReLU` → `Dropout(0.2)`
  - `Linear(64 → 32)` → `ReLU`
  - `Linear(32 → 1)`

---

## 4. Hasil Evaluasi & Kesimpulan

Perbandingan performa kedua model pada data *testing*:

| Metrik | TabNet Regressor | FNN (PyTorch) | Model Terbaik |
| :--- | :---: | :---: | :---: |
| **MAE** | **54.2764** | 60.9777 | TabNet |
| **MSE** | **13,436.3789** | 15,511.7686 | TabNet |
| **RMSE** | **115.9154** | 124.5463 | TabNet |
| **R² Score** | **0.9771** | 0.9735 | TabNet |

### Kesimpulan
Berdasarkan hasil evaluasi, **TabNet Regressor** mengungguli **Feedforward Neural Network (FNN)** pada seluruh metrik pengujian—dengan nilai **MAE (54,28 vs 60,98)** yang lebih rendah, **RMSE (115,92 vs 124,55)** yang lebih rendah, serta **R² Score (0,9771 vs 0,9735)** yang lebih tinggi. Oleh karena itu, TabNet dipilih sebagai model dengan performa terbaik untuk memprediksi produksi pertanian pada proyek ini.

---

## 5. Struktur Proyek, Instalasi & Deployment

### Struktur Proyek
```text
agricultural-production-prediction/
├── .streamlit/
├── models/
│   ├── preprocessor.pkl
│   ├── target_scaler.pkl
│   ├── tabnet_model.zip
│   └── fnn_model.pth
├── notebooks/
├── results/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md