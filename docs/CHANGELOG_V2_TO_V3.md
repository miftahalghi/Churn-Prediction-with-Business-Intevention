# Changelog Metodologi: V2 → V3 (`Classification_Churn_Predictor`)

Dokumen ini mencatat secara historis seluruh perbedaan, temuan audit, dan alasan perubahan metodologis antara:
- **Baseline Historis (V2):** [Classification_Churn_Predictor_UPD_V2.ipynb](file:///c:/Users/Lenovo/Projects/Classification-Churn-Predictor/notebook/Classification_Churn_Predictor_UPD_V2.ipynb)
- **Versi Refaktor (V3):** [Classification_Churn_Predictor_V3.ipynb](file:///c:/Users/Lenovo/Projects/Classification-Churn-Predictor/notebook/Classification_Churn_Predictor_V3.ipynb)

Pemisahan dokumen ini bertujuan agar [Classification_Churn_Predictor_V3.ipynb](file:///c:/Users/Lenovo/Projects/Classification-Churn-Predictor/notebook/Classification_Churn_Predictor_V3.ipynb) tetap **berdiri sendiri (*self-contained*)** dan berfokus penuh pada alur logis *eksplorasi → eksperimen → pengambilan keputusan*, sementara rekam jejak perbandingan antarversi tersimpan rapi di sini.

---

## Ringkasan Perbandingan Kuantitatif (V2 vs V3)

| Dimensi | V2 (Baseline Lama) | V3 (Refaktor Terverifikasi) | Status |
|---|---|---|---|
| **Jumlah Observasi Pasca-Cleaning** | 7.021 baris (-22 baris via `drop_duplicates()`) | **7.043 baris** (seluruh `customerID` unik dipertahankan) | Diperbaiki (`P1.4`) |
| **Cakupan Uji Bi-Global Numerik × Kategorik** | 27/45 pasangan (6 kolom internet diam-diam terlewat; `SeniorCitizen` tidak masuk) | **48/48 pasangan** (auto-klasifikasi + `assert` + FDR + *effect size*) | Diperbaiki (`P1.2`) |
| **Bi-Target Numerik vs Churn** | Kode pembuktian hilang (hanya narasi) | Lengkap: KDE + Boxplot + Mann-Whitney U + Rank-Biserial $r$ | Dilengkapi (`P2.1`) |
| **Multivariat Eksploratif (EDA)** | Belum ada | Ditambahkan Section 1.5: 3 heatmap interaksi (`Contract × InternetService`, `Tenure Cohort × Contract`, `InternetService × Paket Proteksi`) + irisan 3-variabel (49.5% churn di 1 segmen) | Ditambahkan |
| **Jumlah Fitur & Multikolinearitas (VIF)** | 30 fitur (`9 fitur VIF = ∞`, `MonthlyCharges VIF = 861.9`, *sign-flip* `-0.47`) | **21 fitur** murni `scikit-learn` (`0 VIF = ∞`, `Max VIF = 10.97`) | Diperbaiki (`P1.1`) |
| **Perlakuan `SeniorCitizen`** | Di-scaling dengan `StandardScaler` | Konsisten sebagai biner `0/1` (`passthrough`) | Diselaraskan (`P1.1`) |
| **Strategi Imbalance & Kalibrasi** | `class_weight='balanced'` → Brier `0.1652`, Mean P = `0.4140` (bias `+14.9%`) | `class_weight=None` → Brier **`0.1350`**, Mean P = **`0.2656`** (vs aktual `0.2654`) | Diperbaiki (`P0.2`) |
| **Komparasi Model** | 1 split `X_test`; RF/XGB default (*overfit*); hanya LR di-tuning | **5-Fold Stratified CV** (ROC-AUC, PR-AUC, Brier) + tuning LR & *challenger* XGBoost | Diperbaiki (`P2.2`) |
| **Formula Cost-Benefit** | `TP·CLV·p_ret - (TP+FP)·C - FN·CLV` (asimetris; threshold tidak sensitif terhadap `p_ret`) | **Incremental Net Value**: `TP·CLV·p_ret - (TP+FP)·C` | Diperbaiki (`P0.1`) |
| **Definisi CLV** | Historis (`mean(MC) × mean(tenure) = $2,105.71`, *sunk revenue*) | ***Forward-looking* per pelanggan** (`MonthlyCharges × 12 bln`, rata-rata `$779.16`) + sensitivitas $H \in \{6, 12, 24\}$ bln | Diperbaiki (`P2.4`) |
| **Optimasi Threshold** | Langsung di `X_test` (*data leakage*) → `t* = 0.22` | Murni di **OOF `X_train`** → **`t* = 0.33`** (cocok dengan teori $c/p_{\text{ret}} = 0.333$) | Diperbaiki (`P0.3`) |
| **Hold-Out Test Final (`X_test`)** | Tercampur dengan pemilihan model & threshold | Dibuka **satu kali** (`N = 1.409`): ROC-AUC `0.8427`, PR-AUC `0.6361`, Brier `0.1378`, Incremental Net Value `+$28,282` (`ROI +60.8%`) | Diperbaiki (`P0.3`) |
| **Explainability (SHAP)** | Model baseline, background `X_test`, API deprecated, kesimpulan Cell 135 kosong | **Model final**, background `X_train` via `shap.maskers.Independent`, waterfall TP/TN/Borderline, + audit konsistensi EDA ↔ SHAP | Diperbaiki (`P0.4`, `P1.3`) |
| **Portabilitas Loader & Ekspor** | Hardcoded Google Colab Drive; cell heatmap & ekspor ter-comment | Auto-deteksi Colab Drive / lokal `data/`; heatmap aktif; ekspor terjaga (`EXPORT_ARTIFACT = False`) | Diperbaiki (`P2.5`) |

---

## Rincian Perubahan Berdasarkan Tingkat Criticality

### 🔴 P0 — Critical (Validitas Metodologis & Kebenaran Keputusan)

1. **P0.1 — Koreksi Formula Cost-Benefit (`V2 Cell 112, 116, 118, 121, 142`)**
   - *Masalah di V2:* Formula `(TP × CLV × p_ret) - ((TP + FP) × C_int) - (FN × CLV)` tidak mengurangi kerugian TP yang gagal dipertahankan (`-TP × CLV × (1 - p_ret)`), namun menghukum penuh `-FN × CLV`. Akibatnya, memindahkan 1 kasus dari FN → TP memberi keuntungan semu `1.3 × CLV` (bukan `0.3 × CLV`), menarik threshold terlalu rendah (`0.22`) dan menimbulkan anomali di Cell 121–123 bahwa threshold tampak tidak dipengaruhi `P(retensi)`.
   - *Solusi di V3:* Menggunakan **Incremental Net Value** dibanding skenario *do-nothing*:
     $$\text{Incremental Net Value} = \sum_{i \in \text{TP}} (\text{CLV}_i \cdot p_{\text{ret}}) - \sum_{i \in \text{TP} \cup \text{FP}} C_{\text{int}, i}$$
     Hasil empiris OOF (`t* = 0.33`) kini selaras dengan syarat impas ekonomi teoritis ($c / p_{\text{ret}} = 0.10 / 0.30 = 0.333$) dan sensitif secara konsisten terhadap `P(retensi)` maupun `Biaya`.

2. **P0.2 — Kalibrasi Probabilitas (`V2 Cell 99, 138`)**
   - *Masalah di V2:* `class_weight='balanced'` menggeser log-odds ke atas sebesar $\ln(2.77) \approx +1.02$, membuat rata-rata probabilitas prediksi melambung ke `41.4%` (padahal tingkat churn aktual `26.5%`) dan memperburuk Brier Score (`0.1350 → 0.1652`) tanpa peningkatan ROC-AUC/PR-AUC.
   - *Solusi di V3:* Membuktikan lewat *Reliability Diagram* & *Brier Score* bahwa `class_weight=None` menghasilkan kalibrasi alami (`Mean P = 0.2656` vs aktual `0.2654`), sementara asimetri biaya ditangani murni melalui optimasi *decision threshold*.

3. **P0.3 — Eliminasi Data Leakage pada Evaluasi & Threshold Tuning (`V2 Cell 100–109, 118, 142`)**
   - *Masalah di V2:* `X_test` dipakai berulang untuk memilih model, menyetel threshold PR-curve, mengoptimasi threshold Cost-Benefit, dan memilih model tuned (`t = 0.22` dipilih hanya karena unggul 1 TP di `X_test` meski ROC-AUC turun `0.8398 → 0.8397`).
   - *Solusi di V3:* Seluruh seleksi fitur, komparasi model, tuning, dan optimasi threshold dilakukan pada **5-Fold Stratified CV / OOF `X_train`**. `X_test` dikunci dan dibuka satu kali di akhir (Section 5).

4. **P0.4 — Perbaikan SHAP pada Model Final (`V2 Cell 125–126`)**
   - *Masalah di V2:* SHAP dihitung pada model *baseline* dengan *background* `X_test_transformed` dan argumen `feature_perturbation='interventional'` (*deprecated*), lalu tidak pernah diperbarui pasca-tuning (saat `C` berubah dari `1.0` ke `63.95`).
   - *Solusi di V3:* SHAP dipindahkan setelah pemilihan model final, memakai `shap.maskers.Independent(X_train_transformed)` tanpa *warning*, dan menyertakan `X_background` pada struktur artefak ekspor untuk memperbaiki bug SHAP di dashboard nanti.

---

### 🟠 P1 — High (Integritas Statistik & Alur Insight → Keputusan)

5. **P1.1 — Diagnostik VIF & Studi Ablasi Fitur (`V2 Cell 76, 83–94`)**
   - *Masalah di V2:* Multikolinearitas ekstrem (`9 fitur VIF = ∞` dan `MonthlyCharges VIF = 861.9`) tidak ditindaklanjuti; koefisien `MonthlyCharges` berbalik tanda negatif (`-0.47`); `SeniorCitizen` di-scaling meski disebut kategorik.
   - *Solusi di V3:* Konsolidasi 7 kolom layanan bersyarat via `OneHotEncoder(categories=[['Yes']]*7, handle_unknown='ignore')` (100% murni `scikit-learn`, portabel tanpa *custom class*), `SeniorCitizen` sebagai `passthrough`, serta studi ablasi 6 konfigurasi di 5-Fold CV. Studi ini mengungkap bahwa membuang `MonthlyCharges` + `gender` menghilangkan *sign-flip* dan menaikkan PR-AUC (`0.6617`), sedangkan `PhoneService` **wajib dipertahankan** karena *multivariate suppression effect* meski $p$ univariat = `0.34`.

6. **P1.2 — Perbaikan *Silent Bug* Uji Numerik × Kategorik (`V2 Cell 65, 68`)**
   - *Masalah di V2:* 6 kolom layanan internet (3 kategori) dimasukkan ke `cat_binary` sehingga terlewat diam-diam oleh kondisi `if len(groups) == 2`.
   - *Solusi di V3:* Klasifikasi otomatis berdasar `nunique()`, dilindungi `assert` (`3 × 16 = 48` pasangan), ditambah koreksi *Benjamini-Hochberg FDR* dan *effect size* (Rank-Biserial $r$ & $\varepsilon^2$).

7. **P1.3 — Koreksi Narasi & Lengkapi Kesimpulan Kosong (`V2 Cell 37, 73, 78, 123, 135`)**
   - Memperbaiki definisi *Platykurtic* vs *Leptokurtic* yang tertukar (V2 Cell 37).
   - Memperbaiki komentar falsifikasi $p$-value yang kontradiktif (V2 Cell 73).
   - Menyelaraskan interpretasi Cramér's V antar-fitur vs Bi-Target (V2 Cell 78).
   - Memperbaiki syarat kelayakan deployment dari logika "ATAU" menjadi syarat rasio $p_{\text{churn}} > c / p_{\text{ret}}$ (V2 Cell 123).
   - Mengisi analisis konsistensi EDA ↔ SHAP yang sebelumnya masih berupa template kosong (V2 Cell 135).

8. **P1.4 — Audit Keputusan `drop_duplicates()` (`V2 Cell 11, 18, 24–29`)**
   - *Masalah di V2:* Menghapus 22 baris pasca-drop `customerID` meski 100% `customerID` unik.
   - *Solusi di V3:* Audit membuktikan 42 baris terkait seluruhnya pelanggan baru (`tenure = 1`) dengan churn rate `57.1%` (>2× rata-rata), sehingga seluruh 7.043 observasi sah dipertahankan.

---

### 🟡 P2 — Medium (Kekuatan Bukti & Reproducibility)

9. **P2.1 — Melengkapi Bi-Target Numerik vs Churn (`V2 Cell 81–84`):** Menambahkan kembali KDE overlay, boxplot, dan tabel Mann-Whitney U + Rank-Biserial $r$ yang sebelumnya hilang di V2.
10. **P2.2 — Komparasi Adil dengan CV & Tuning Challenger (`V2 Cell 97–104, 137–141`):** Menguji versi ter-regularisasi RF & XGBoost di 5-Fold CV dan melakukan tuning pada XGBoost sebagai *challenger* (`0.8499` vs LR `0.8463`), lalu mendokumentasikan pilihan LR secara eksplisit atas dasar *parsimony*, kalibrasi, dan *exact linear SHAP*.
11. **P2.3 — Sinkronisasi Threshold Terprogram (`V2 Cell 108–110`):** Menghapus *hardcoded* `best_threshold = 0.5`; semua threshold mengalir dari variabel hasil komputasi.
12. **P2.4 — CLV *Forward-Looking* (`V2 Cell 114`):** Mengganti CLV historis (*sunk revenue*) ke $\text{CLV}_i = \text{MonthlyCharges}_i \times H$ ($H = 12$ bln, sensitivitas $H \in \{6, 12, 24\}$ bln + skenario biaya tetap).
13. **P2.5 — Reproducibility & Portabilitas (`V2 Cell 1–2, 122, 147`):** *Data loader* adaptif Colab/lokal, mengaktifkan heatmap sensitivitas, memperbaiki *nested threading* XGBoost (`n_jobs=1` pada estimator di dalam `RandomizedSearchCV(n_jobs=-1)`), dan memastikan seluruh notebook lulus *Run All*.

---

### 🟢 P3 — Low & Tindak Lanjut Berikutnya

- **Sudah diterapkan di V3 (`P3.1`):** Menghapus plot redundan (pie chart & scatterplot berganda), menghapus fungsi tertimpa `get_numeric_col`, memperbaiki label kelas pada proporsi target, membersihkan sel kosong & kode mati, serta merangkum keputusan akhir secara *self-contained*.
- **Belum dieksekusi (menunggu persetujuan Fase 4):**
  - Ekspor artefak produksi baru dari V3 (`EXPORT_ARTIFACT = True`).
  - Perbaikan bug SHAP (`X_new` → `X_background`), bug `if/elif` narasi bisnis, `applymap → map`, dan pembersihan kode ter-comment di [app.py](file:///c:/Users/Lenovo/Projects/Classification-Churn-Predictor/app.py).
  - Sinkronisasi dokumentasi di [README.md](file:///c:/Users/Lenovo/Projects/Classification-Churn-Predictor/README.md).
