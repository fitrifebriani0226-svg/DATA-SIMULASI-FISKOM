import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Evaluasi Ujian", layout="wide")
st.title("🎓 Dashboard Evaluasi Hasil Ujian Siswa")
st.markdown("Analisis Data 50 Siswa × 20 Soal Secara Interaktif")

# ==========================================================
# UPLOAD FILE
# ==========================================================
uploaded_file = st.file_uploader("Upload File Excel Nilai Siswa", type=["xlsx"])

if uploaded_file:

    df = pd.read_excel(uploaded_file)

    # Ambil kolom numerik saja
    data_nilai = df.select_dtypes(include=np.number)

    if data_nilai.shape[1] < 20:
        st.error("Data harus memiliki minimal 20 kolom numerik (20 soal).")
        st.stop()

    data = data_nilai.iloc[:, :20].copy()

    # ==========================================================
    # HITUNG TOTAL & RATA-RATA
    # ==========================================================
    data["Total_Nilai"] = data.sum(axis=1)
    data["Rata_Rata"] = data.iloc[:, :20].mean(axis=1)

    # ==========================================================
    # 1️⃣ STATISTIK UMUM
    # ==========================================================
    st.header("📌 Statistik Umum")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Siswa", len(data))
    col2.metric("Rata-rata Total", round(data["Total_Nilai"].mean(),2))
    col3.metric("Nilai Maksimum", data["Total_Nilai"].max())
    col4.metric("Nilai Minimum", data["Total_Nilai"].min())

    st.divider()

    # ==========================================================
    # 2️⃣ DISTRIBUSI NILAI
    # ==========================================================
    st.header("📊 Distribusi Nilai Total")

    fig1, ax1 = plt.subplots()
    ax1.hist(data["Total_Nilai"], bins=10)
    ax1.set_title("Histogram Nilai Total")
    ax1.set_xlabel("Total Nilai")
    ax1.set_ylabel("Frekuensi")
    st.pyplot(fig1)

    # Boxplot
    fig2, ax2 = plt.subplots()
    ax2.boxplot(data["Total_Nilai"], vert=False)
    ax2.set_title("Boxplot Nilai Total")
    st.pyplot(fig2)

    st.divider()

    # ==========================================================
    # 3️⃣ ANALISIS PER SOAL
    # ==========================================================
    st.header("📈 Analisis Per Soal")

    rata_soal = data.iloc[:, :20].mean()

    fig3, ax3 = plt.subplots(figsize=(10,4))
    rata_soal.sort_values().plot(kind="barh", ax=ax3)
    ax3.set_title("Rata-rata Skor per Soal")
    st.pyplot(fig3)

    st.success(f"Soal Termudah: {rata_soal.idxmax()}")
    st.warning(f"Soal Tersulit: {rata_soal.idxmin()}")

    st.divider()

    # ==========================================================
    # 4️⃣ RANKING SISWA
    # ==========================================================
    st.header("🏆 Ranking 10 Besar Siswa")

    ranking = data.sort_values("Total_Nilai", ascending=False)
    st.dataframe(ranking[["Total_Nilai"]].head(10))

    st.divider()

    # ==========================================================
    # 5️⃣ SEGMENTASI SISWA
    # ==========================================================
    st.header("🧠 Segmentasi Kemampuan Siswa")

    jumlah_cluster = st.slider("Jumlah Cluster", 2, 5, 3)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data.iloc[:, :20])

    kmeans = KMeans(n_clusters=jumlah_cluster, random_state=42, n_init=10)
    data["Cluster"] = kmeans.fit_predict(scaled)

    cluster_mean = data.groupby("Cluster")["Total_Nilai"].mean()

    fig4, ax4 = plt.subplots()
    cluster_mean.plot(kind="bar", ax=ax4)
    ax4.set_title("Rata-rata Nilai per Cluster")
    ax4.set_xlabel("Cluster")
    ax4.set_ylabel("Rata-rata Total")
    st.pyplot(fig4)

    # Pie chart komposisi
    fig5, ax5 = plt.subplots()
    data["Cluster"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax5)
    ax5.set_ylabel("")
    ax5.set_title("Komposisi Kelompok Siswa")
    st.pyplot(fig5)

    st.success("✅ Analisis dan segmentasi selesai dilakukan.")

else:
    st.info("Silakan upload file Excel untuk memulai analisis.")