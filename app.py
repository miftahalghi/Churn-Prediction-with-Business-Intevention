import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Analytics Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# LOAD ARTIFACT
# ──────────────────────────────────────────────
@st.cache_resource
def load_artifact():
    path = os.path.join(os.path.dirname(__file__), "model", "pipeline.pkl")
    return joblib.load(path)

artifact  = load_artifact()
pipeline  = artifact["pipeline"]
threshold = artifact["threshold"]
clv       = artifact["clv_estimasi"]
df_raw    = artifact["df_existing"].copy()

# Pastikan Churn sudah numerik untuk keperluan visualisasi
if df_raw["Churn"].dtype == object:
    df_raw["Churn"] = df_raw["Churn"].map({"Yes": 1, "No": 0})

preprocessor = pipeline.named_steps["preprocessor"]

# ──────────────────────────────────────────────
# SIDEBAR — NAVIGASI
# ──────────────────────────────────────────────
with st.sidebar:
    st.title("📡 Churn Dashboard")
    st.caption("Telco Customer Churn Predictor")
    st.divider()

    section = st.radio(
        "Navigasi",
        options=[
            "1 · Overview Data",
            "2 · Prediksi Pelanggan Baru",
            "3 · Reasoning & Explainability",
            "4 · Rekomendasi Bisnis",
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption(
        f"Model: Logistic Regression\n\n"
        f"ROC-AUC: 0.8397\n\n"
        f"Threshold: {threshold:.2f}\n\n"
        f"Est. CLV: ${clv:,.0f}"
    )

# ──────────────────────────────────────────────
# HELPER — INPUT FORM (dipakai di section 2, 3, 4)
# ──────────────────────────────────────────────
def render_input_form():
    """Render form input pelanggan, return DataFrame 1 baris."""
    with st.expander("📋 Input Profil Pelanggan", expanded=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demografi**")
            gender         = st.selectbox("Gender", ["Male", "Female"], key="gender")
            senior         = st.selectbox("Senior Citizen", [0, 1],
                                          format_func=lambda x: "Ya" if x else "Tidak",
                                          key="senior")
            partner        = st.selectbox("Partner", ["Yes", "No"], key="partner")
            dependents     = st.selectbox("Dependents", ["Yes", "No"], key="dep")
            tenure         = st.slider("Tenure (bulan)", 0, 72, 12, key="tenure")
            monthly        = st.number_input("Monthly Charges ($)",
                                              0.0, 200.0, 65.0, 0.5, key="monthly")
            total          = st.number_input("Total Charges ($)",
                                              0.0, 10000.0,
                                              float(monthly * tenure),
                                              1.0, key="total")

        with c2:
            st.markdown("**Layanan Telepon & Internet**")
            phone          = st.selectbox("Phone Service", ["Yes", "No"], key="phone")
            multi          = st.selectbox("Multiple Lines",
                                          ["No", "Yes", "No phone service"], key="multi")
            internet       = st.selectbox("Internet Service",
                                          ["DSL", "Fiber optic", "No"], key="internet")
            security       = st.selectbox("Online Security",
                                          ["No", "Yes", "No internet service"], key="sec")
            backup         = st.selectbox("Online Backup",
                                          ["No", "Yes", "No internet service"], key="bak")
            device         = st.selectbox("Device Protection",
                                          ["No", "Yes", "No internet service"], key="dev")
            tech           = st.selectbox("Tech Support",
                                          ["No", "Yes", "No internet service"], key="tech")

        with c3:
            st.markdown("**Streaming & Kontrak**")
            tv             = st.selectbox("Streaming TV",
                                          ["No", "Yes", "No internet service"], key="tv")
            movies         = st.selectbox("Streaming Movies",
                                          ["No", "Yes", "No internet service"], key="mov")
            contract       = st.selectbox("Contract",
                                          ["Month-to-month", "One year", "Two year"],
                                          key="contract")
            paperless      = st.selectbox("Paperless Billing", ["Yes", "No"], key="paper")
            payment        = st.selectbox("Payment Method", [
                                "Electronic check", "Mailed check",
                                "Bank transfer (automatic)",
                                "Credit card (automatic)"], key="pay")

    return pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior,
        "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": device, "TechSupport": tech,
        "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])


# ══════════════════════════════════════════════
# SECTION 1 — OVERVIEW DATA
# ══════════════════════════════════════════════
if section == "1 · Overview Data":
    st.title("Overview Data")
    st.caption("Gambaran umum dataset existing dan distribusi churn.")
    st.divider()

    total_cust  = len(df_raw)
    churn_count = df_raw["Churn"].sum()
    churn_rate  = churn_count / total_cust
    revenue_risk = df_raw[df_raw["Churn"] == 1]["MonthlyCharges"].sum()
    avg_tenure  = df_raw["tenure"].mean()

    # ── Metric cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Pelanggan",  f"{total_cust:,}")
    c2.metric("Pelanggan Churn",  f"{churn_count:,}", f"{churn_rate:.1%}")
    c3.metric("Monthly Revenue at Risk", f"${revenue_risk:,.0f}")
    c4.metric("Avg Tenure",       f"{avg_tenure:.1f} bln")

    st.divider()

    # ── Churn rate per segmen
    st.subheader("Churn Rate per Segmen Utama")

    col_l, col_r = st.columns(2)

    with col_l:
        # Contract
        contract_churn = (df_raw.groupby("Contract")["Churn"]
                          .agg(["sum", "count"])
                          .rename(columns={"sum": "Churn", "count": "Total"}))
        contract_churn["Rate"] = contract_churn["Churn"] / contract_churn["Total"]

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.barh(contract_churn.index,
                       contract_churn["Rate"] * 100,
                       color=["#E24B4A" if r > 0.3 else "#1D9E75"
                              for r in contract_churn["Rate"]])
        for bar, val in zip(bars, contract_churn["Rate"]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", fontsize=9)
        ax.set_xlabel("Churn Rate (%)")
        ax.set_title("Churn Rate per Contract Type", fontweight="bold")
        ax.set_xlim(0, 75)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_r:
        # Internet Service
        inet_churn = (df_raw.groupby("InternetService")["Churn"]
                      .agg(["sum", "count"])
                      .rename(columns={"sum": "Churn", "count": "Total"}))
        inet_churn["Rate"] = inet_churn["Churn"] / inet_churn["Total"]

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.barh(inet_churn.index,
                       inet_churn["Rate"] * 100,
                       color=["#E24B4A" if r > 0.3 else "#1D9E75"
                              for r in inet_churn["Rate"]])
        for bar, val in zip(bars, inet_churn["Rate"]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", fontsize=9)
        ax.set_xlabel("Churn Rate (%)")
        ax.set_title("Churn Rate per Internet Service", fontweight="bold")
        ax.set_xlim(0, 75)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # ── Distribusi numerik
    st.subheader("Distribusi Fitur Numerik per Kelas Churn")

    num_feats = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    colors = {0: "#1D9E75", 1: "#E24B4A"}
    labels = {0: "No Churn", 1: "Churn"}

    for ax, col in zip(axes, num_feats):
        for churn_val in [0, 1]:
            subset = df_raw[df_raw["Churn"] == churn_val][col]
            ax.hist(subset, bins=30, alpha=0.5,
                    color=colors[churn_val], label=labels[churn_val],
                    density=True)
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle("Distribusi Numerik — Churn vs No Churn", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════
# SECTION 2 — PREDIKSI + POSITIONING
# ══════════════════════════════════════════════
elif section == "2 · Prediksi Pelanggan Baru":
    st.title("Prediksi Pelanggan Baru")
    st.caption(
        "Masukkan profil pelanggan baru. Setelah prediksi, "
        "posisi pelanggan akan ditampilkan di atas data existing."
    )
    st.divider()

    input_df = render_input_form()

    if st.button("🔍 Prediksi", type="primary", use_container_width=True):
        prob     = pipeline.predict_proba(input_df)[0][1]
        is_churn = prob >= threshold
        risk     = "Tinggi" if prob >= 0.6 else ("Sedang" if prob >= 0.3 else "Rendah")
        risk_color = {"Tinggi": "🔴", "Sedang": "🟡", "Rendah": "🟢"}

        # ── Hasil prediksi
        st.divider()
        st.subheader("Hasil Prediksi")

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas Churn", f"{prob:.1%}")
        m2.metric("Keputusan", "⚠️ Churn" if is_churn else "✅ Aman")
        m3.metric("Risk Level", f"{risk_color[risk]} {risk}")

        st.progress(float(prob),
                    text=f"Threshold deployment: {threshold:.2f}")

        st.divider()

        # ── Positioning scatter
        st.subheader("Posisi Pelanggan Baru di Data Existing")
        st.caption(
            "Scatter: tenure vs MonthlyCharges. "
            "Merah = Churn, Hijau = No Churn. "
            "Bintang = pelanggan baru."
        )

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        scatter_pairs = [
            ("tenure", "MonthlyCharges"),
            ("tenure", "TotalCharges"),
        ]

        churn_colors = {0: "#1D9E75", 1: "#E24B4A"}

        for ax, (x_col, y_col) in zip(axes, scatter_pairs):
            for churn_val in [0, 1]:
                subset = df_raw[df_raw["Churn"] == churn_val]
                ax.scatter(subset[x_col], subset[y_col],
                           c=churn_colors[churn_val],
                           alpha=0.15, s=8,
                           label=f"{'Churn' if churn_val else 'No Churn'}")

            # Plot pelanggan baru
            new_x = input_df[x_col].values[0]
            new_y = input_df[y_col].values[0]
            new_color = "#E24B4A" if is_churn else "#1D9E75"

            ax.scatter(new_x, new_y,
                       c=new_color, s=250,
                       marker="*", zorder=5,
                       edgecolors="black", linewidths=0.8,
                       label=f"Pelanggan Baru (P={prob:.2f})")

            # Annotation
            ax.annotate(
                f"  P={prob:.2f}",
                (new_x, new_y),
                fontsize=9, fontweight="bold",
                color=new_color
            )

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f"{y_col} vs {x_col}", fontweight="bold")
            ax.legend(fontsize=8, markerscale=1.5)

        fig.suptitle("Posisi Pelanggan Baru di Data Existing",
                     fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Simpan state untuk section lain
        st.session_state["input_df"]  = input_df
        st.session_state["prob"]      = prob
        st.session_state["is_churn"]  = is_churn
        st.session_state["risk"]      = risk

        st.info(
            "💡 Lanjutkan ke **3 · Reasoning & Explainability** "
            "untuk melihat mengapa model memutuskan ini."
        )


# ══════════════════════════════════════════════
# SECTION 3 — REASONING & SHAP
# ══════════════════════════════════════════════

elif section == "3 · Reasoning & Explainability":
    st.title("Reasoning & Penjelasan Prediksi")
    st.divider()

    if "input_df" not in st.session_state:
        st.warning(
            "Peringatan: Belum ada prediksi. "
            "Silahkan isi form di **2 · Prediksi Pelanggan Baru** terlebih dahulu untuk melihat penjelasan prediksi."
        )
        st.stop()

    input_df = st.session_state["input_df"]
    prob     = st.session_state["prob"]
    is_churn = st.session_state["is_churn"]

    # Feature Mapping
    FEATURE_MAP = {
        "num__tenure"                           : "Lama berlangganan (bulan)",
        "num__MonthlyCharges"                   : "Tagihan bulanan",
        "num__TotalCharges"                     : "Total tagihan",
        "num__SeniorCitizen"                    : "Senior citizen",
        "binary_yesno__Partner"                 : "Memiliki partner",
        "binary_yesno__Dependents"              : "Memiliki tanggungan",
        "binary_yesno__PhoneService"            : "Layanan telepon",
        "binary_yesno__PaperlessBilling"        : "Paperless billing",
        "binary_gender__gender"                 : "Gender",
        "multi__MultipleLines_No phone service" : "Tidak ada layanan telepon",
        "multi__MultipleLines_Yes"              : "Multiple lines",
        "multi__OnlineBackup_No internet service": "Tidak ada internet (backup)",
        "multi__OnlineBackup_Yes"               : "Online backup aktif",
        "multi__InternetService_Fiber optic"    : "Internet Fiber optic",
        "multi__InternetService_No"             : "Tidak ada internet",
        "multi__Contract_One year"              : "Kontrak 1 tahun",
        "multi__Contract_Two year"              : "Kontrak 2 tahun",
        "multi__PaymentMethod_Credit card (automatic)": "Bayar via kartu kredit",
        "multi__PaymentMethod_Electronic check" : "Bayar via electronic check",
        "multi__PaymentMethod_Mailed check"     : "Bayar via mailed check",
        "multi__StreamingMovies_No internet service": "Tidak ada internet (movies)",
        "multi__StreamingMovies_Yes"            : "Streaming movies aktif",
        "multi__TechSupport_No internet service": "Tidak ada internet (tech)",
        "multi__TechSupport_Yes"                : "Tech support aktif",
        "multi__OnlineSecurity_No internet service": "Tidak ada internet (security)",
        "multi__OnlineSecurity_Yes"             : "Online security aktif",
        "multi__DeviceProtection_No internet service": "Tidak ada internet (device)",
        "multi__DeviceProtection_Yes"           : "Device protection aktif",
        "multi__StreamingTV_No internet service": "Tidak ada internet (TV)",
        "multi__StreamingTV_Yes"                : "Streaming TV aktif",
    }

    def human_name(feature):
        return FEATURE_MAP.get(feature, feature)

    # Menghitung SHAP values
    with st.spinner("Menghitung SHAP values..."):
        lr_model   = pipeline.named_steps["model"]
        X_new      = preprocessor.transform(input_df)
        feat_names = preprocessor.get_feature_names_out().tolist()

        explainer  = shap.LinearExplainer(
            lr_model, X_new,
            feature_perturbation="interventional"
        )
        shap_vals  = explainer.shap_values(X_new)

        explanation = shap.Explanation(
            values        = shap_vals[0],
            base_values   = explainer.expected_value,
            data          = X_new[0],
            feature_names = [human_name(f) for f in feat_names]
        )

     # ── Status prediksi
    st.subheader(
        f"Pelanggan ini diprediksi: "
        f"{'⚠️ Churn' if is_churn else '✅ Tidak Churn'} "
        f"(P={prob:.1%})"
    )

    st.divider()

    # ── Panduan membaca (Lapis 1)
    st.subheader("Cara Membaca Visualisasi Ini")

    with st.expander("📖 Panduan membaca SHAP Waterfall", expanded=True):
        st.markdown(f"""
SHAP Waterfall menjelaskan **mengapa** model menghasilkan probabilitas churn
sebesar **{prob:.1%}** untuk pelanggan ini — bukan sekadar angka akhir,
tapi kontribusi tiap fitur terhadap keputusan model.

**Cara membaca dari bawah ke atas:**
- **E[f(x)] = {explainer.expected_value:.3f}** — ini adalah titik awal (baseline).
  Artinya: rata-rata prediksi model di seluruh data training, tanpa melihat
  profil pelanggan spesifik manapun.
- Setiap **bar merah** = fitur yang **mendorong prediksi ke arah Churn** (nilai naik)
- Setiap **bar biru** = fitur yang **menahan prediksi dari Churn** (nilai turun)
- Panjang bar = seberapa besar pengaruh fitur tersebut
- **f(x) = {explainer.expected_value + shap_vals[0].sum():.3f}** — hasil akhir setelah
  semua kontribusi dijumlahkan. Nilai di atas 0 cenderung diprediksi Churn.
""")

    # ── Waterfall plot (Lapis 2)
    st.subheader("Kontribusi Tiap Fitur")

    fig, ax = plt.subplots(figsize=(10, 7))
    plt.sca(ax)
    shap.plots.waterfall(explanation, show=False, max_display=12)
    ax.set_title(
        f"SHAP Waterfall — P(Churn) = {prob:.1%}",
        fontweight="bold", pad=15
    )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Narasi otomatis (Lapis 2 lanjutan)
    st.subheader("Ringkasan dalam Bahasa Bisnis")

    shap_series = pd.Series(shap_vals[0], index=feat_names)
    top_push    = shap_series[shap_series > 0].sort_values(ascending=False).head(3)
    top_pull    = shap_series[shap_series < 0].sort_values().head(3)

    if len(top_push) > 0:
        push_names = ", ".join([f"**{human_name(f)}**" for f in top_push.index])
        st.error(
            f"🔴 **Faktor utama yang mendorong churn:** {push_names}. "
            f"Fitur-fitur ini secara signifikan meningkatkan probabilitas "
            f"pelanggan ini untuk berhenti berlangganan."
        )

    elif len(top_pull) > 0:
        pull_names = ", ".join([f"**{human_name(f)}**" for f in top_pull.index])
        st.success(
            f"🔵 **Faktor utama yang menahan churn:** {pull_names}. "
            f"Fitur-fitur ini mengurangi risiko churn pelanggan ini."
        )

    elif len(top_push) == 0 and len(top_pull) > 0:
        st.info(
            "Model tidak menemukan faktor pendorong churn yang signifikan "
            "untuk pelanggan ini."
        )

    else:
        st.info(
            "Model tidak menemukan faktor pendorong atau penahan churn yang signifikan "
            "untuk pelanggan ini."
        )
    st.divider()

    # ── Tabel dengan interpretasi (Lapis 3)
    st.subheader("Detail Kontribusi per Fitur")
    st.caption(
        "Hanya menampilkan 10 fitur dengan kontribusi terbesar (absolut). "
        "Kontribusi diukur dalam satuan log-odds — "
        "semakin besar nilai absolut, semakin besar pengaruh fitur tersebut."
    )

    shap_df = pd.DataFrame({
        "feat_raw"   : feat_names,
        "Fitur"      : [human_name(f) for f in feat_names],
        "Kontribusi" : shap_vals[0],
    }).sort_values("Kontribusi", key=abs, ascending=False).head(10)

    def interpret_row(row):
        val   = row["Kontribusi"]
        arah  = "mendorong churn" if val > 0 else "menahan churn"
        mag   = abs(val)
        if mag >= 0.5:
            kuat = "sangat kuat"
        elif mag >= 0.2:
            kuat = "cukup kuat"
        else:
            kuat = "lemah"
        return f"{kuat.capitalize()} {arah} (kontribusi {val:+.3f})"

    shap_df["Arah"]         = shap_df["Kontribusi"].apply(
        lambda x: "🔴 Mendorong Churn" if x > 0 else "🔵 Menahan Churn"
    )
    shap_df["Interpretasi"] = shap_df.apply(interpret_row, axis=1)
    shap_df["Kontribusi"]   = shap_df["Kontribusi"].round(4)

    st.dataframe(
        shap_df[["Fitur", "Arah", "Kontribusi", "Interpretasi"]],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "💡 Kontribusi positif = mendorong ke arah Churn. "
        "Kontribusi negatif = menahan dari Churn. "
        "Baseline model (rata-rata semua pelanggan) = "
        f"{explainer.expected_value:.3f}."
    )

# elif section == "3 · Reasoning & Explainability":
#     st.title("Reasoning & Explainability")
#     st.caption(
#         "Penjelasan mengapa model memprediksi churn atau tidak "
#         "untuk pelanggan spesifik — berbasis SHAP."
#     )
#     st.divider()

#     # Cek apakah prediksi sudah dilakukan
#     if "input_df" not in st.session_state:
#         st.warning(
#             "⚠️ Belum ada prediksi. "
#             "Silakan isi form di **2 · Prediksi Pelanggan Baru** terlebih dahulu."
#         )
#         st.stop()

#     input_df  = st.session_state["input_df"]
#     prob      = st.session_state["prob"]
#     is_churn  = st.session_state["is_churn"]

#     st.subheader(
#         f"Pelanggan ini diprediksi: "
#         f"{'⚠️ Churn' if is_churn else '✅ Tidak Churn'} "
#         f"(P={prob:.1%})"
#     )

#     st.divider()

#     # ── SHAP
#     with st.spinner("Menghitung SHAP values..."):
#         lr_model   = pipeline.named_steps["model"]
#         X_new      = preprocessor.transform(input_df)
#         feat_names = preprocessor.get_feature_names_out().tolist()

#         explainer   = shap.LinearExplainer(
#             lr_model, X_new,
#             feature_perturbation="interventional"
#         )
#         shap_vals   = explainer.shap_values(X_new)

#         explanation = shap.Explanation(
#             values        = shap_vals[0],
#             base_values   = explainer.expected_value,
#             data          = X_new[0],
#             feature_names = feat_names
#         )

#     # ── Waterfall
#     st.subheader("SHAP Waterfall — Kontribusi Tiap Fitur")
#     st.caption(
#         "Merah = mendorong prediksi ke arah Churn. "
#         "Biru = menahan prediksi dari Churn. "
#         "E[f(x)] = baseline rata-rata model."
#     )

#     fig, ax = plt.subplots(figsize=(10, 7))
#     plt.sca(ax)
#     shap.plots.waterfall(explanation, show=False, max_display=12)
#     ax.set_title(
#         f"SHAP Waterfall — P(Churn) = {prob:.1%}",
#         fontweight="bold", pad=15
#     )
#     fig.tight_layout()
#     st.pyplot(fig)
#     plt.close()

#     st.divider()

#     # ── Tabel kontribusi top fitur
#     st.subheader("Top Fitur Pendorong & Penahan Churn")

#     shap_df = pd.DataFrame({
#         "Fitur"      : feat_names,
#         "Nilai"      : X_new[0],
#         "Kontribusi" : shap_vals[0]
#     }).sort_values("Kontribusi", key=abs, ascending=False).head(10)

#     shap_df["Arah"] = shap_df["Kontribusi"].apply(
#         lambda x: "🔴 Mendorong Churn" if x > 0 else "🔵 Menahan Churn"
#     )
#     shap_df["Kontribusi"] = shap_df["Kontribusi"].round(4)
#     shap_df["Nilai"]      = shap_df["Nilai"].round(3)

#     st.dataframe(
#         shap_df[["Fitur", "Nilai", "Kontribusi", "Arah"]],
#         use_container_width=True,
#         hide_index=True
#     )


# ══════════════════════════════════════════════
# SECTION 4 — REKOMENDASI BISNIS
# ══════════════════════════════════════════════
elif section == "4 · Rekomendasi Bisnis":
    st.title("Rekomendasi Bisnis")
    st.caption(
        "Estimasi nilai bisnis intervensi dan rekomendasi "
        "tindakan konkret berdasarkan profil pelanggan."
    )
    st.divider()

    if "input_df" not in st.session_state:
        st.warning(
            "⚠️ Belum ada prediksi. "
            "Silakan isi form di **2 · Prediksi Pelanggan Baru** terlebih dahulu."
        )
        st.stop()

    input_df  = st.session_state["input_df"]
    prob      = st.session_state["prob"]
    is_churn  = st.session_state["is_churn"]
    row       = input_df.iloc[0]

    # ── Cost-benefit
    st.subheader("Estimasi Nilai Bisnis")

    p_ret    = 0.30
    c_int    = clv * 0.10
    rev_risk = clv
    exp_save = clv * p_ret
    net_val  = exp_save - c_int if is_churn else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Revenue at Risk",   f"${rev_risk:,.0f}")
    m2.metric("Biaya Intervensi",  f"${c_int:,.0f}", "10% CLV")
    m3.metric("Expected Saved",    f"${exp_save:,.0f}", f"P(ret)={p_ret:.0%}")
    m4.metric("Est. Net Value",
              f"${net_val:,.0f}",
              "Intervensi direkomendasikan" if net_val > 0 else "Tinjau ulang",
              delta_color="normal" if net_val > 0 else "inverse")

    st.divider()

    # ── Rekomendasi tindakan
    st.subheader("Rekomendasi Tindakan")

    if not is_churn:
        st.success(
            "✅ Pelanggan ini tidak berisiko churn saat ini. "
            "Tidak diperlukan intervensi aktif — cukup pertahankan kualitas layanan."
        )
    else:
        actions = []

        if row["Contract"] == "Month-to-month":
            actions.append({
                "prioritas": "🔴 Tinggi",
                "aksi": "Tawarkan upgrade ke kontrak One Year atau Two Year",
                "alasan": "Contract month-to-month adalah prediktor churn terkuat. "
                          "Insentif diskon 10–15% untuk upgrade kontrak.",
            })

        if row["InternetService"] == "Fiber optic" and row["OnlineSecurity"] == "No":
            actions.append({
                "prioritas": "🔴 Tinggi",
                "aksi": "Bundling OnlineSecurity + TechSupport gratis 3 bulan",
                "alasan": "Pengguna Fiber optic tanpa layanan proteksi memiliki "
                          "churn rate tertinggi. Bundling meningkatkan perceived value.",
            })

        if row["TechSupport"] == "No":
            actions.append({
                "prioritas": "🟡 Sedang",
                "aksi": "Tawarkan trial TechSupport 1 bulan gratis",
                "alasan": "TechSupport adalah faktor penahan churn yang signifikan "
                          "berdasarkan SHAP analysis.",
            })

        if row["tenure"] < 12:
            actions.append({
                "prioritas": "🟡 Sedang",
                "aksi": "Program loyalty untuk pelanggan baru (< 12 bulan)",
                "alasan": "Tenure pendek menunjukkan pelanggan belum terbentuk "
                          "loyalitasnya. Early engagement program menurunkan risiko.",
            })

        if row["PaperlessBilling"] == "Yes" and row["PaymentMethod"] == "Electronic check":
            actions.append({
                "prioritas": "🟢 Rendah",
                "aksi": "Dorong migrasi ke auto-payment (Bank transfer/Credit card)",
                "alasan": "Electronic check + paperless billing berkorelasi dengan "
                          "churn. Auto-payment meningkatkan stickiness.",
            })

        if not actions:
            actions.append({
                "prioritas": "🟡 Sedang",
                "aksi": "Lakukan retention call untuk memahami kebutuhan pelanggan",
                "alasan": "Profil pelanggan menunjukkan risiko churn "
                          "tanpa trigger spesifik yang teridentifikasi.",
            })

        for a in actions:
            with st.container(border=True):
                col_p, col_a = st.columns([1, 5])
                col_p.markdown(f"**{a['prioritas']}**")
                col_a.markdown(f"**{a['aksi']}**")
                col_a.caption(a["alasan"])

    st.divider()

    # ── Sensitivity: kapan intervensi worth it?
    st.subheader("Sensitivity: Kapan Intervensi Worth It?")
    st.caption(
        "Net value intervensi di berbagai asumsi "
        "P(retensi) dan biaya intervensi."
    )

    p_rets  = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    c_fracs = [0.05, 0.10, 0.15, 0.20]

    rows = []
    for p in p_rets:
        row_data = {"P(retensi)": f"{p:.0%}"}
        for c in c_fracs:
            nv = (clv * p) - (clv * c)
            row_data[f"Biaya {int(c*100)}%"] = f"${nv:,.0f}" if nv > 0 else f"-${abs(nv):,.0f}"
        rows.append(row_data)

    sens_df = pd.DataFrame(rows).set_index("P(retensi)")

    def color_cell(val):
        if val.startswith("-"):
            return "color: #E24B4A"
        return "color: #1D9E75"

    st.dataframe(
        sens_df.style.applymap(color_cell),
        use_container_width=True
    )

    st.divider()
    st.caption(
        f"Asumsi base case: CLV=${clv:,.0f} · "
        f"P(retensi)=30% · Biaya intervensi=10% CLV · "
        f"Threshold={threshold:.2f}"
    )
