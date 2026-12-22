"""Prototype Sistem Deteksi Dini Risiko Dropout Mahasiswa — Jaya Jaya Institut.

Jalankan secara lokal:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
DATA_PATH = BASE_DIR / "data" / "data.csv"

COURSE_MAP = {
    33: "Biofuel Production Tech",
    171: "Animation & Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}
COURSE_NAME_TO_ID = {v: k for k, v in COURSE_MAP.items()}

SELECTED_NUM = [
    "Age_at_enrollment",
    "Admission_grade",
    "Previous_qualification_grade",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
]
SELECTED_CAT = [
    "Tuition_fees_up_to_date",
    "Scholarship_holder",
    "Debtor",
    "Gender",
    "Daytime_evening_attendance",
    "Course",
]
FEATURES = SELECTED_NUM + SELECTED_CAT

st.set_page_config(
    page_title="Early Warning Dropout — Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    """Muat model joblib; jika versi sklearn berbeda di cloud, latih ulang cepat dari data.csv."""
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            _ = bundle["pipeline"]
            return bundle
        except Exception:
            pass

    df = pd.read_csv(DATA_PATH, sep=";")
    df_res = df[df["Status"].isin(["Dropout", "Graduate"])].copy()
    X = df_res[FEATURES]
    y = (df_res["Status"] == "Dropout").astype(int)

    pre = ColumnTransformer([
        ("num", StandardScaler(), SELECTED_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), SELECTED_CAT),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])
    pipe.fit(X, y)
    return {
        "pipeline": pipe,
        "threshold": 0.45,
        "features": FEATURES,
        "course_map": COURSE_MAP,
        "model_name": "LogisticRegression",
    }


def risk_tier(prob: float, threshold: float):
    if prob >= max(threshold, 0.55):
        return "RISIKO TINGGI", "error", "Prioritas bimbingan intensif & konseling segera"
    if prob >= 0.30:
        return "RISIKO SEDANG", "warning", "Perlu pemantauan berkala oleh dosen wali"
    return "RISIKO RENDAH", "success", "Performa stabil; pertahankan pendampingan reguler"


def build_recommendations(row: dict, prob: float):
    recs = []
    if row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        recs.append("**Pendampingan Finansial:** Hubungi mahasiswa untuk skema cicilan UKT, keringanan biaya, atau rujukan beasiswa darurat (faktor tunggakan memiliki rasio dropout 86,6%).")
    if row["Curricular_units_1st_sem_approved"] <= 2 or row["Curricular_units_2nd_sem_approved"] <= 2:
        recs.append("**Intervensi Akademik (Tutoring):** Jumlah mata kuliah lulus sangat rendah. Jadwalkan bimbingan belajar terstruktur dan evaluasi beban SKS bersama dosen wali.")
    if row["Curricular_units_2nd_sem_grade"] < 11.0:
        recs.append("**Evaluasi Nilai Semester:** Nilai rata-rata berada di bawah zona aman (>12,0). Lakukan diagnostik kesulitan mata kuliah inti.")
    if row["Age_at_enrollment"] >= 23 or row["Daytime_evening_attendance"] == 0:
        recs.append("**Fleksibilitas Belajar:** Mahasiswa usia dewasa / kelas malam memiliki risiko dropout lebih tinggi (42,9%–58,0%). Sediakan materi rekaman atau jadwal konsultasi fleksibel.")
    if row["Scholarship_holder"] == 0 and prob >= 0.40:
        recs.append("**Akses Beasiswa:** Pertimbangkan informasi program beasiswa berbasis kebutuhan/prestasi untuk membantu retensi.")
    if not recs:
        recs.append("**Pertahankan Performa:** Tidak ditemukan sinyal risiko kritis. Lakukan *check-in* rutin setiap akhir semester.")
    return recs


def main():
    bundle = load_bundle()
    pipe = bundle["pipeline"]
    threshold = float(bundle.get("threshold", 0.45))

    # Sidebar
    with st.sidebar:
        st.title("🎓 Jaya Jaya Institut")
        st.caption("Sistem Deteksi Dini Risiko Dropout Mahasiswa")
        st.divider()
        st.markdown("**Informasi Model**")
        st.write(f"- Algoritma: `{bundle.get('model_name', 'LogisticRegression')}`")
        st.write(f"- Threshold klasifikasi: `{threshold:.2f}`")
        st.write("- Fitur input: `15 fitur utama`")
        st.write("- Evaluasi Test ROC-AUC: `0,976`")
        st.divider()
        st.info(
            "Alat ini dirancang sebagai **pendukung prioritas bimbingan akademik** "
            "oleh dosen wali & tim kemahasiswaan, bukan keputusan administratif otomatis."
        )

    st.title("🎓 Early Warning System — Prediksi Dropout Mahasiswa")
    st.markdown(
        "Deteksi dini potensi **dropout** mahasiswa **Jaya Jaya Institut** berdasarkan "
        "profil demografi, status finansial, dan performa akademik semester 1 & 2."
    )

    tab1, tab2, tab3 = st.tabs([
        "🔍 Prediksi Individu",
        "📂 Prediksi Batch (CSV)",
        "📊 Ringkasan Faktor Risiko",
    ])

    # ---------------- TAB 1: INDIVIDU ----------------
    with tab1:
        if "preset" not in st.session_state:
            st.session_state["preset"] = "high"

        pcol1, pcol2, _ = st.columns([1.2, 1.2, 2.6])
        if pcol1.button("⚠️ Isi Contoh Risiko Tinggi", use_container_width=True):
            st.session_state["preset"] = "high"
        if pcol2.button("✅ Isi Contoh Risiko Rendah", use_container_width=True):
            st.session_state["preset"] = "low"

        is_high = st.session_state["preset"] == "high"

        with st.form("student_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.subheader("1. Profil Mahasiswa")
                course_names = sorted(COURSE_NAME_TO_ID.keys())
                default_course = "Informatics Engineering" if is_high else "Nursing"
                course_name = st.selectbox("Program Studi", course_names, index=course_names.index(default_course))
                gender_lbl = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"], index=0 if is_high else 1)
                attend_lbl = st.selectbox("Waktu Kuliah", ["Kelas Pagi (Daytime)", "Kelas Malam (Evening)"], index=1 if is_high else 0)
                age = st.number_input("Usia saat Mendaftar", min_value=17, max_value=70, value=27 if is_high else 19)
                adm_grade = st.number_input("Nilai Masuk (Admission Grade, 0–200)", min_value=0.0, max_value=200.0, value=118.0 if is_high else 142.0, step=0.5)
                prev_grade = st.number_input("Nilai Pendidikan Sebelumnya (0–200)", min_value=0.0, max_value=200.0, value=120.0 if is_high else 145.0, step=0.5)

            with c2:
                st.subheader("2. Status Finansial")
                tuition_lbl = st.selectbox("Status Pembayaran UKT", ["Lunas / Tepat Waktu", "Menunggak"], index=1 if is_high else 0)
                debtor_lbl = st.selectbox("Status Tunggakan (Debtor)", ["Tidak Punya Tunggakan", "Memiliki Tunggakan"], index=1 if is_high else 0)
                scholar_lbl = st.selectbox("Penerima Beasiswa", ["Tidak", "Ya"], index=0 if is_high else 1)

            with c3:
                st.subheader("3. Performa Akademik")
                s1_enr = st.number_input("MK Diambil Sem. 1", min_value=0, max_value=30, value=6)
                s1_app = st.number_input("MK Lulus Sem. 1", min_value=0, max_value=30, value=1 if is_high else 6)
                s1_grd = st.number_input("Rata-rata Nilai Sem. 1 (0–20)", min_value=0.0, max_value=20.0, value=9.5 if is_high else 14.2, step=0.1)
                s2_enr = st.number_input("MK Diambil Sem. 2", min_value=0, max_value=30, value=6)
                s2_app = st.number_input("MK Lulus Sem. 2", min_value=0, max_value=30, value=0 if is_high else 6)
                s2_grd = st.number_input("Rata-rata Nilai Sem. 2 (0–20)", min_value=0.0, max_value=20.0, value=0.0 if is_high else 14.5, step=0.1)

            submitted = st.form_submit_button("🚀 Hitung Prediksi Risiko Dropout", type="primary", use_container_width=True)

        if submitted:
            row = {
                "Age_at_enrollment": int(age),
                "Admission_grade": float(adm_grade),
                "Previous_qualification_grade": float(prev_grade),
                "Curricular_units_1st_sem_enrolled": int(s1_enr),
                "Curricular_units_1st_sem_approved": int(s1_app),
                "Curricular_units_1st_sem_grade": float(s1_grd),
                "Curricular_units_2nd_sem_enrolled": int(s2_enr),
                "Curricular_units_2nd_sem_approved": int(s2_app),
                "Curricular_units_2nd_sem_grade": float(s2_grd),
                "Tuition_fees_up_to_date": 1 if tuition_lbl == "Lunas / Tepat Waktu" else 0,
                "Scholarship_holder": 1 if scholar_lbl == "Ya" else 0,
                "Debtor": 1 if debtor_lbl == "Memiliki Tunggakan" else 0,
                "Gender": 1 if gender_lbl == "Laki-laki" else 0,
                "Daytime_evening_attendance": 1 if attend_lbl == "Kelas Pagi (Daytime)" else 0,
                "Course": COURSE_NAME_TO_ID[course_name],
            }
            X_in = pd.DataFrame([row])[FEATURES]
            prob = float(pipe.predict_proba(X_in)[0, 1])
            tier, level, summary = risk_tier(prob, threshold)

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Dropout", f"{prob * 100:.1f}%")
            m2.metric("Kategori Risiko", tier)
            m3.metric("Prediksi Status", "Berpotensi Dropout" if prob >= threshold else "Berpotensi Lulus")

            st.progress(min(max(prob, 0.0), 1.0))
            getattr(st, level)(f"**{tier} ({prob * 100:.1f}%)** — {summary}")

            st.subheader("Rekomendasi Tindak Lanjut")
            for rec in build_recommendations(row, prob):
                st.markdown(f"- {rec}")

    # ---------------- TAB 2: BATCH CSV ----------------
    with tab2:
        st.subheader("Prediksi Massal Mahasiswa Aktif (Batch CSV)")
        st.write("Unggah file CSV (separator `;` atau `,`) yang berisi 15 kolom fitur utama untuk memprioritaskan mahasiswa yang membutuhkan bimbingan.")

        if DATA_PATH.exists():
            sample_df = pd.read_csv(DATA_PATH, sep=";").query("Status == 'Enrolled'")[FEATURES].head(10)
            st.download_button(
                "⬇️ Unduh Contoh CSV (10 Mahasiswa Aktif)",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="contoh_mahasiswa_aktif.csv",
                mime="text/csv",
            )

        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded is not None:
            try:
                raw = uploaded.getvalue().decode("utf-8")
                sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
                df_up = pd.read_csv(pd.io.common.StringIO(raw), sep=sep)
                missing = [c for c in FEATURES if c not in df_up.columns]
                if missing:
                    st.error(f"Kolom wajib belum lengkap: {', '.join(missing)}")
                else:
                    probs = pipe.predict_proba(df_up[FEATURES])[:, 1]
                    out = df_up.copy()
                    out["Probabilitas_Dropout (%)"] = (probs * 100).round(2)
                    out["Prediksi"] = ["Dropout" if p >= threshold else "Lulus" for p in probs]
                    out["Tingkat_Risiko"] = [risk_tier(p, threshold)[0] for p in probs]
                    out = out.sort_values("Probabilitas_Dropout (%)", ascending=False)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Diprediksi", len(out))
                    c2.metric("Terdeteksi Risiko Tinggi", int((out["Tingkat_Risiko"] == "RISIKO TINGGI").sum()))
                    c3.metric("Rata-rata Probabilitas", f"{out['Probabilitas_Dropout (%)'].mean():.1f}%")

                    st.dataframe(out[["Probabilitas_Dropout (%)", "Prediksi", "Tingkat_Risiko"] + FEATURES[:6]], use_container_width=True)
                    st.download_button(
                        "⬇️ Unduh Hasil Prediksi CSV",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_dropout.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Gagal memproses file CSV: {e}")

    # ---------------- TAB 3: RINGKASAN ----------------
    with tab3:
        st.subheader("Temuan Kunci Faktor Dropout (n = 4.424 Mahasiswa)")
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Mahasiswa", "4.424")
        k2.metric("Dropout Rate Keseluruhan", "32,12% (1.421)")
        k3.metric("Mahasiswa Aktif (Enrolled)", "17,95% (794)")

        st.markdown(
            """
            - **Status Pembayaran UKT (`Tuition_fees_up_to_date`):** Mahasiswa yang menunggak memiliki rasio dropout **86,6%** (n=528) dibanding **24,7%** (n=3.896) yang lancar membayar.
            - **Performa Akademik Semester 1–2:** Mahasiswa yang meluluskan **0 mata kuliah** di semester 1 mencatat dropout **79,4%** (n=718), dan nilai semester 2 sebesar **0** mencatat dropout **83,6%** (n=870).
            - **Beasiswa & Tunggakan:** Penerima beasiswa memiliki dropout jauh lebih rendah (**12,2%**, n=1.099) dibanding non-beasiswa (**38,7%**, n=3.325).
            - **Usia & Kelas Malam:** Mahasiswa usia **27–35 tahun** (58,0%) dan peserta **kelas malam** (42,9%) jauh lebih rentan dibanding usia ≤19 tahun (21,0%).
            """
        )


if __name__ == "__main__":
    main()
