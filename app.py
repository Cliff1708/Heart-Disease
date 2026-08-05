import streamlit as st
import pandas as pd 
import numpy as np 
import joblib 
st.set_page_config(
    page_title='Heart Disease Prediction App',
    page_icon='🫀',
    layout='centered'
)
MODEL_PATH = 'model.pkl'
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
try:
    model = load_model()
except Exception as e:
    st.error(
        f"Gagal memuat model. Pastikan file'{MODEL_PATH}'ada di folder"
        f"Project (satu folder dengan app.py). Error: {e}"
    )
    st.stop()
st.title('🫀 Heart Disease Prediction 🫀')
st.write('Aplikasi ini memprediksi kemungkinan resiko penyakit jantung berdasarkan parameter kilinis pasien.')
st.markdown('---')
st.subheader("Masukkan Data Klinis Pasien")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Usia (Age)", min_value=1, max_value=120, value=50, step=1
    )

    sex_label = st.selectbox(
        "Jenis Kelamin (Sex)",
        ["Laki-laki", "Perempuan"]
    )
    sex = 0 if sex_label == "Laki-laki" else 1  # M = 0, F = 1

    resting_bp = st.number_input(
        "Tekanan Darah Istirahat (RestingBP - mmHg)",
        min_value=0.0,
        max_value=300.0,
        value=120.0,
        step=1.0
    )

    cholesterol = st.number_input(
        "Kolesterol (Cholesterol - mg/dL)",
        min_value=0.0,
        max_value=600.0,
        value=200.0,
        step=1.0
    )

    fasting_bs_label = st.selectbox(
        "Gula Darah Puasa > 120 mg/dL (FastingBS)",
        ["Tidak (0)", "Ya (1)"]
    )
    fasting_bs = 1.0 if fasting_bs_label == "Ya (1)" else 0.0

with col2:
    max_hr = st.number_input(
        "Detak Jantung Maksimal (MaxHR)",
        min_value=60.0,
        max_value=220.0,
        value=150.0,
        step=1.0
    )

    ex_angina_label = st.selectbox(
        "Angina Akibat Olahraga (ExerciseAngina)",
        ["Tidak", "Ya"]
    )
    exercise_angina = 1 if ex_angina_label == "Ya" else 0

    oldpeak = st.number_input(
        "Oldpeak (ST Depression)",
        min_value=-5.0,
        max_value=10.0,
        value=0.0,
        step=0.1
    )

    st_slope_label = st.selectbox(
        "Kemiringan ST (ST_Slope)",
        ["Up (0)", "Flat (1)", "Down (2)"]
    )

    st_slope_map = {
        "Up (0)": 0,
        "Flat (1)": 1,
        "Down (2)": 2
    }

    st_slope = st_slope_map[st_slope_label]

st.markdown("---")
st.subheader("Parameter Elektrokardiogram & Nyeri Dada")

col3, col4 = st.columns(2)

with col3:
    cp_type = st.selectbox(
        "Tipe Nyeri Dada (ChestPainType)",
        [
            "ASY (Asymptomatic)",
            "ATA (Atypical Angina)",
            "NAP (Non-Anginal Pain)",
            "TA (Typical Angina)"
        ]
    )

with col4:
    ecg_type = st.selectbox(
        "ECG Istirahat (RestingECG)",
        [
            "Normal",
            "LVH (Left Ventricular Hypertrophy)",
            "ST (ST-T Wave Abnormality)"
        ]
    )
CP_CODE_MAP = {
    "ASY (Asymptomatic)": "ASY",
    "ATA (Atypical Angina)": "ATA",
    "NAP (Non-Anginal Pain)": "NAP",
    "TA (Typical Angina)": "TA",
}

ECG_CODE_MAP = {
    "Normal": "Normal",
    "LVH (Left Ventricular Hypertrophy)": "LVH",
    "ST (ST-T Wave Abnormality)": "ST",
}

cp_code = CP_CODE_MAP[cp_type]
ecg_code = ECG_CODE_MAP[ecg_type]

cp_asy = int(cp_code == "ASY")
cp_ata = int(cp_code == "ATA")
cp_nap = int(cp_code == "NAP")
cp_ta = int(cp_code == "TA")

ecg_lvh = int(ecg_code == "LVH")
ecg_normal = int(ecg_code == "Normal")
ecg_st = int(ecg_code == "ST")
input_data = {
    'Age': [float(age)],
    'Sex': [int(sex)],
    'RestingBP': [float(resting_bp)],
    'Cholesterol': [float(cholesterol)],
    'FastingBS': [float(fasting_bs)],
    'MaxHR': [float(max_hr)],
    'ExerciseAngina': [int(exercise_angina)],
    'Oldpeak': [float(oldpeak)],
    'ST_Slope': [int(st_slope)],

    'ChestPainType_ASY': [cp_asy],
    'ChestPainType_ATA': [cp_ata],
    'ChestPainType_NAP': [cp_nap],
    'ChestPainType_TA': [cp_ta],

    'RestingECG_LVH': [ecg_lvh],
    'RestingECG_Normal': [ecg_normal],
    'RestingECG_ST': [ecg_st],
}

input_df = pd.DataFrame(input_data)

with st.expander("Lihat Detail Data Input (Format Model)"):
    st.dataframe(input_df)
st.markdown("---")

if st.button("🔍 Prediksi Risiko", type="primary", use_container_width=True):
    try:
        prediction = model.predict(input_df)[0]

        try:
            prediction_proba = model.predict_proba(input_df)[0]
            prob_positive = prediction_proba[1] * 100
            has_proba = True
        except AttributeError:
            has_proba = False

        if prediction == 1:
            st.error(
                "### Hasil: Berisiko Tinggi Terkena Penyakit Jantung (Heart Disease: 1)"
            )

            if has_proba:
                st.write(f"Probabilitas risiko: **{prob_positive:.2f}%**")

            st.warning(
                "Disarankan untuk segera berkonsultasi dengan dokter spesialis "
                "kardiologi untuk pemeriksaan lebih lanjut."
            )

        else:
            st.success(
                "### Hasil: Risiko Rendah / Normal (Heart Disease: 0)"
            )

            if has_proba:
                st.write(f"Probabilitas risiko: **{prob_positive:.2f}%**")

            st.info(
                "Tetap jaga pola hidup sehat, olahraga teratur, "
                "dan konsumsi makanan bergizi."
            )

    except Exception as e:
        st.error(
            f"Terjadi kesalahan saat melakukan prediksi. "
            f"Pastikan urutan dan tipe data kolom sesuai dengan model. Error: {e}"
        )               