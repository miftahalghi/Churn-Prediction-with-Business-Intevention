# Churn Analytics Dashboard

Dashboard analitik end-to-end untuk prediksi dan retensi pelanggan Telco.
Dibangun di atas Logistic Regression dengan SHAP explainability dan cost-benefit analysis.

## Demo

[Live demo](#) ← isi setelah deploy ke streamlit.app

## Fitur

| Section | Deskripsi |
|---|---|
| 1 · Overview Data | Ringkasan dataset, churn rate per segmen, distribusi numerik |
| 2 · Prediksi Pelanggan Baru | Form input + prediksi + positioning di data existing |
| 3 · Reasoning & Explainability | SHAP waterfall — alur reasoning per pelanggan |
| 4 · Rekomendasi Bisnis | Estimasi nilai bisnis + rekomendasi tindakan konkret |

## Cara Menjalankan Lokal

```bash
git clone <repo-url>
cd churn-dashboard
pip install -r requirements.txt
streamlit run app.py
```

## Generate `pipeline.pkl`

Jalankan notebook `Classification_Churn_Predictor_CLEAN.ipynb`
sampai selesai, lalu jalankan cell berikut:

```python
import joblib, os
os.makedirs('model', exist_ok=True)
joblib.dump({
    'pipeline'      : best_model,
    'threshold'     : 0.22,
    'feature_names' : all_feature_names,
    'clv_estimasi'  : clv_estimasi,
    'df_existing'   : df        # ← dataframe post-cleaning
}, 'model/pipeline.pkl')
```

Salin `model/pipeline.pkl` ke folder `churn-dashboard/model/`.

## Deploy ke Streamlit Community Cloud

1. Push repo ke GitHub (pastikan `model/pipeline.pkl` ikut di-push)
2. Buka [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → Main file: `app.py`
4. Deploy

## Stack

- **Model**: Logistic Regression (scikit-learn)
- **Explainability**: SHAP LinearExplainer
- **UI**: Streamlit
- **Visualisasi**: Matplotlib

## Dataset

[Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
