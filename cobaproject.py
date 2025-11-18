
import streamlit as st
import numpy as np
import pandas as pd

# opsional: untuk p-value
try:
    from scipy import stats
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

st.set_page_config(page_title="Uji Dua Rata-rata", page_icon="📊", layout="wide")
st.title("Uji Dua Rata-rata")

st.caption("Aplikasi ini mengikuti alur flowchart uji dua rata-rata (independen & dependen).")

# ---------------------------
# Fungsi bantu parsing data
# ---------------------------
def parse_data(teks):
    """Mengubah string '1, 2, 3' menjadi list float [1,2,3]."""
    return [float(x.strip()) for x in teks.split(",") if x.strip() != ""]

def hitung_pvalue(stat, df=None, jenis="dua_sisi", distribusi="t"):
    """Menghitung p-value, jika scipy tersedia."""
    if not SCIPY_OK:
        return None

    if distribusi == "z":
        if jenis == "dua_sisi":
            return 2 * stats.norm.sf(abs(stat))
        elif jenis == "lebih_besar":
            return stats.norm.sf(stat)
        else:  # lebih_kecil
            return stats.norm.cdf(stat)
    else:  # t
        if jenis == "dua_sisi":
            return 2 * stats.t.sf(abs(stat), df)
        elif jenis == "lebih_besar":
            return stats.t.sf(stat, df)
        else:
            return stats.t.cdf(stat, df)

# ---------------------------
# Sidebar: pilihan utama
# ---------------------------
st.sidebar.header("Pengaturan Uji")
jenis_uji = st.sidebar.radio(
    "Pilih jenis uji:",
    ["Uji dua rata-rata independen", "Uji dua rata-rata dependen (berpasangan)"]
)

alpha = st.sidebar.number_input("Tingkat signifikansi (α):", min_value=0.001, max_value=0.2, value=0.05, step=0.01)

alt = st.sidebar.selectbox(
    "Hipotesis alternatif (H1):",
    ["μ1 ≠ μ2", "μ1 > μ2", "μ1 < μ2"]
)

if alt == "μ1 ≠ μ2":
    jenis_uji_sisi = "dua_sisi"
elif alt == "μ1 > μ2":
    jenis_uji_sisi = "lebih_besar"
else:
    jenis_uji_sisi = "lebih_kecil"

# ---------------------------
# UJI INDEPENDEN
# ---------------------------
if jenis_uji == "Uji dua rata-rata independen":
    st.header("Uji Dua Rata-rata Sampel Independen")

    st.markdown("### Input Data")
    col1, col2 = st.columns(2)
    with col1:
        data1_str = st.text_area("Data sampel pertama (X₁), pisahkan dengan koma:", "10, 12, 9, 11, 10")
    with col2:
        data2_str = st.text_area("Data sampel kedua (X₂), pisahkan dengan koma:", "8, 9, 7, 10, 9")

    var_diketahui = st.radio(
        "Apakah varians populasi diketahui?",
        ["Tidak (gunakan uji t)", "Ya (gunakan uji Z)"]
    )

    if var_diketahui == "Tidak (gunakan uji t)":
        asumsi_var = st.radio(
            "Asumsi varians untuk uji t independen:",
            ["Diasumsikan sama (pooled varians)", "Tidak sama (Welch)"]
        )
    else:
        asumsi_var = None

    if st.button("Hitung Uji Dua Rata-rata Independen"):
        try:
            x1 = np.array(parse_data(data1_str))
            x2 = np.array(parse_data(data2_str))

            n1, n2 = len(x1), len(x2)
            mean1, mean2 = x1.mean(), x2.mean()
            var1, var2 = x1.var(ddof=1), x2.var(ddof=1)

            summary_df = pd.DataFrame({
                "Sampel": ["X₁", "X₂"],
                "n": [n1, n2],
                "Rata-rata": [mean1, mean2],
                "Varians (s²)": [var1, var2]
            })

            st.markdown("### Ringkasan Statistik Sampel")
            st.table(summary_df)

            if var_diketahui == "Ya (gunakan uji Z)":
                st.subheader("Uji Z Dua Sampel Independen (Varians Populasi Diketahui)")
                # Untuk contoh, anggap var_pop sama dengan var sampel (bisa diganti input terpisah)
                sigma1 = st.number_input("Masukkan σ₁ (sd populasi X₁):", value=float(np.sqrt(var1)))
                sigma2 = st.number_input("Masukkan σ₂ (sd populasi X₂):", value=float(np.sqrt(var2)))

                if sigma1 <= 0 or sigma2 <= 0:
                    st.error("σ₁ dan σ₂ harus > 0")
                else:
                    se = np.sqrt(sigma1**2 / n1 + sigma2**2 / n2)
                    z_stat = (mean1 - mean2) / se

                    p_val = hitung_pvalue(z_stat, distribusi="z", jenis=jenis_uji_sisi)

                    st.write(f"Statistik uji Z = **{z_stat:.4f}**")
                    if p_val is not None:
                        st.write(f"p-value = **{p_val:.4f}**")
                        st.write(f"Tingkat signifikansi α = **{alpha}**")
                        if p_val < alpha:
                            st.success("Keputusan: Tolak H₀ (ada perbedaan rata-rata).")
                        else:
                            st.info("Keputusan: Gagal menolak H₀ (tidak cukup bukti perbedaan rata-rata).")
                    else:
                        st.warning("SciPy tidak tersedia, p-value tidak dihitung.")

            else:
                # UJI t INDEPENDEN
                if asumsi_var == "Diasumsikan sama (pooled varians)":
                    st.subheader("Uji t Dua Sampel Independen (Varians Sama)")
                    sp2 = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
                    sp = np.sqrt(sp2)
                    se = sp * np.sqrt(1/n1 + 1/n2)
                    t_stat = (mean1 - mean2) / se
                    df = n1 + n2 - 2
                else:
                    st.subheader("Uji t Dua Sampel Independen (Varians Tidak Sama / Welch)")
                    se2 = var1 / n1 + var2 / n2
                    se = np.sqrt(se2)
                    t_stat = (mean1 - mean2) / se
                    # df Welch
                    df = se2**2 / ((var1**2 / (n1**2 * (n1 - 1))) + (var2**2 / (n2**2 * (n2 - 1))))

                p_val = hitung_pvalue(t_stat, df=df, distribusi="t", jenis=jenis_uji_sisi)

                st.write(f"Statistik uji t = **{t_stat:.4f}**")
                st.write(f"Derajat bebas (df) ≈ **{df:.2f}**")
                if p_val is not None:
                    st.write(f"p-value = **{p_val:.4f}**")
                    st.write(f"Tingkat signifikansi α = **{alpha}**")
                    if p_val < alpha:
                        st.success("Keputusan: Tolak H₀ (ada perbedaan rata-rata).")
                    else:
                        st.info("Keputusan: Gagal menolak H₀ (tidak cukup bukti perbedaan rata-rata).")
                else:
                    st.warning("SciPy tidak tersedia, p-value tidak dihitung.")

        except ValueError:
            st.error("Pastikan semua input berupa angka yang dipisahkan dengan koma.")


# ---------------------------
# UJI DEPENDEN / BERPASANGAN
# ---------------------------
else:
    st.header("Uji Dua Rata-rata Dependen (Berpasangan)")

    st.markdown("### Input Data Pasangan")
    st.write("Masukkan dua deret data dengan jumlah pasangan yang sama.")

    col1, col2 = st.columns(2)
    with col1:
        data1_str = st.text_area("Data sebelum (X₁):", "10, 12, 9, 11, 10")
    with col2:
        data2_str = st.text_area("Data sesudah (X₂):", "8, 11, 7, 9, 9")

    if st.button("Hitung Uji t Berpasangan"):
        try:
            x1 = np.array(parse_data(data1_str))
            x2 = np.array(parse_data(data2_str))

            if len(x1) != len(x2):
                st.error("Jumlah data X₁ dan X₂ harus sama (pasangan).")
            else:
                d = x1 - x2
                n = len(d)
                mean_d = d.mean()
                sd_d = d.std(ddof=1)

                st.markdown("### Ringkasan Statistik Selisih (D = X₁ - X₂)")
                df_summary = pd.DataFrame({
                    "n": [n],
                    "Rata-rata D": [mean_d],
                    "Std dev D (sD)": [sd_d]
                })
                st.table(df_summary)

                se = sd_d / np.sqrt(n)
                t_stat = mean_d / se  # H0: μD = 0
                df = n - 1

                p_val = hitung_pvalue(t_stat, df=df, distribusi="t", jenis=jenis_uji_sisi)

                st.subheader("Hasil Uji t Berpasangan")
                st.write(f"Statistik uji t = **{t_stat:.4f}**")
                st.write(f"Derajat bebas (df) = **{df}**")

                if p_val is not None:
                    st.write(f"p-value = **{p_val:.4f}**")
                    st.write(f"Tingkat signifikansi α = **{alpha}**")
                    if p_val < alpha:
                        st.success("Keputusan: Tolak H₀ (ada perbedaan rata-rata antara pasangan).")
                    else:
                        st.info("Keputusan: Gagal menolak H₀ (tidak cukup bukti adanya perbedaan rata-rata).")
                else:
                    st.warning("SciPy tidak tersedia, p-value tidak dihitung.")

        except ValueError:
            st.error("Pastikan semua input berupa angka yang dipisahkan dengan koma.")
