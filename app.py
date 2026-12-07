import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="🫀",
    layout="centered"
)

MODEL_PATH = "model.pkl"

# All visible text is translated here. Model input values and feature names
# remain unchanged so the trained model receives the same format as before.
TEXT = {
    "English": {
        "language": "🌐 Language",
        "title": "🫀 Heart Disease Prediction 🫀",
        "intro": "This application estimates the likelihood of heart disease based on the clinical parameters entered.",
        "patient_data": "Enter Patient Clinical Data",
        "age": "Age",
        "sex": "Sex",
        "male": "Male",
        "female": "Female",
        "resting_bp": "Resting Blood Pressure (RestingBP - mmHg)",
        "cholesterol": "Cholesterol (mg/dL)",
        "fasting_bs": "Fasting Blood Sugar > 120 mg/dL (FastingBS)",
        "no": "No",
        "yes": "Yes",
        "max_hr": "Maximum Heart Rate (MaxHR)",
        "exercise_angina": "Exercise-Induced Angina (ExerciseAngina)",
        "oldpeak": "Oldpeak (ST Depression)",
        "st_slope": "ST Slope (ST_Slope)",
        "up": "Up (0)",
        "flat": "Flat (1)",
        "down": "Down (2)",
        "ecg_chest": "Electrocardiogram & Chest Pain Parameters",
        "chest_pain": "Chest Pain Type (ChestPainType)",
        "asy": "ASY (Asymptomatic)",
        "ata": "ATA (Atypical Angina)",
        "nap": "NAP (Non-Anginal Pain)",
        "ta": "TA (Typical Angina)",
        "resting_ecg": "Resting ECG (RestingECG)",
        "normal": "Normal",
        "lvh": "LVH (Left Ventricular Hypertrophy)",
        "st": "ST (ST-T Wave Abnormality)",
        "input_details": "View Input Data Details (Model Format)",
        "predict": "🔍 Predict Risk",
        "high_title": "### Result: Higher Predicted Risk of Heart Disease (Heart Disease: 1)",
        "low_title": "### Result: Lower Predicted Risk of Heart Disease (Heart Disease: 0)",
        "probability": "Estimated model probability for the positive class:",
        "high_advice": "Please discuss this result with a qualified healthcare professional. Further assessment may be appropriate.",
        "low_advice": "Continue healthy habits, including regular physical activity and a balanced diet. A low model prediction does not rule out heart disease.",
        "load_error": "Could not load the model. Make sure the file 'model.pkl' is in the same folder as app.py. Error:",
        "prediction_error": "An error occurred while making the prediction. Check that the input columns and data types match the model. Error:",
        "disclaimer_title": "Important Medical Disclaimer",
        "disclaimer": "This tool is for educational purposes only. It is not a medical diagnosis and must not replace advice, diagnosis, or treatment from a qualified healthcare professional. If you have symptoms or health concerns, seek medical care.",
    },
    "Indonesia": {
        "language": "🌐 Bahasa",
        "title": "🫀 Prediksi Penyakit Jantung 🫀",
        "intro": "Aplikasi ini memperkirakan kemungkinan penyakit jantung berdasarkan parameter klinis yang dimasukkan.",
        "patient_data": "Masukkan Data Klinis Pasien",
        "age": "Usia (Age)",
        "sex": "Jenis Kelamin (Sex)",
        "male": "Laki-laki",
        "female": "Perempuan",
        "resting_bp": "Tekanan Darah Istirahat (RestingBP - mmHg)",
        "cholesterol": "Kolesterol (mg/dL)",
        "fasting_bs": "Gula Darah Puasa > 120 mg/dL (FastingBS)",
        "no": "Tidak",
        "yes": "Ya",
        "max_hr": "Detak Jantung Maksimal (MaxHR)",
        "exercise_angina": "Angina Akibat Olahraga (ExerciseAngina)",
        "oldpeak": "Oldpeak (Depresi ST)",
        "st_slope": "Kemiringan ST (ST_Slope)",
        "up": "Up (0)",
        "flat": "Flat (1)",
        "down": "Down (2)",
        "ecg_chest": "Parameter Elektrokardiogram & Nyeri Dada",
        "chest_pain": "Tipe Nyeri Dada (ChestPainType)",
        "asy": "ASY (Tanpa Gejala)",
        "ata": "ATA (Angina Atipikal)",
        "nap": "NAP (Nyeri Bukan Angina)",
        "ta": "TA (Angina Tipikal)",
        "resting_ecg": "ECG Istirahat (RestingECG)",
        "normal": "Normal",
        "lvh": "LVH (Pembesaran Ventrikel Kiri)",
        "st": "ST (Kelainan Gelombang ST-T)",
        "input_details": "Lihat Detail Data Input (Format Model)",
        "predict": "🔍 Prediksi Risiko",
        "high_title": "### Hasil: Model Memprediksi Risiko Penyakit Jantung Lebih Tinggi (Heart Disease: 1)",
        "low_title": "### Hasil: Model Memprediksi Risiko Penyakit Jantung Lebih Rendah (Heart Disease: 0)",
        "probability": "Probabilitas model untuk kelas positif:",
        "high_advice": "Silakan diskusikan hasil ini dengan tenaga kesehatan yang berkualifikasi. Pemeriksaan lebih lanjut mungkin diperlukan.",
        "low_advice": "Tetap jaga pola hidup sehat, termasuk olahraga teratur dan pola makan seimbang. Prediksi model yang rendah tidak menyingkirkan kemungkinan penyakit jantung.",
        "load_error": "Model tidak dapat dimuat. Pastikan file 'model.pkl' berada di folder yang sama dengan app.py. Error:",
        "prediction_error": "Terjadi kesalahan saat melakukan prediksi. Periksa apakah kolom input dan tipe datanya sesuai dengan model. Error:",
        "disclaimer_title": "Peringatan Medis Penting",
        "disclaimer": "Alat ini hanya untuk tujuan edukasi. Hasilnya bukan diagnosis medis dan tidak boleh menggantikan saran, diagnosis, atau perawatan dari tenaga kesehatan yang berkualifikasi. Jika memiliki gejala atau kekhawatiran tentang kesehatan, segera cari bantuan medis.",
    },
    "繁體中文": {
        "language": "🌐 語言",
        "title": "🫀 心臟疾病風險預測 🫀",
        "intro": "本應用程式根據輸入的臨床參數，估計心臟疾病的可能性。",
        "patient_data": "輸入病患臨床資料",
        "age": "年齡 (Age)",
        "sex": "性別 (Sex)",
        "male": "男性",
        "female": "女性",
        "resting_bp": "靜止血壓 (RestingBP - mmHg)",
        "cholesterol": "膽固醇 (mg/dL)",
        "fasting_bs": "空腹血糖 > 120 mg/dL (FastingBS)",
        "no": "否",
        "yes": "是",
        "max_hr": "最大心率 (MaxHR)",
        "exercise_angina": "運動誘發心絞痛 (ExerciseAngina)",
        "oldpeak": "Oldpeak（ST 段壓低）",
        "st_slope": "ST 段斜率 (ST_Slope)",
        "up": "上升 (0)",
        "flat": "平坦 (1)",
        "down": "下降 (2)",
        "ecg_chest": "心電圖與胸痛參數",
        "chest_pain": "胸痛類型 (ChestPainType)",
        "asy": "ASY（無症狀）",
        "ata": "ATA（非典型心絞痛）",
        "nap": "NAP（非心絞痛型胸痛）",
        "ta": "TA（典型心絞痛）",
        "resting_ecg": "靜止心電圖 (RestingECG)",
        "normal": "正常",
        "lvh": "LVH（左心室肥厚）",
        "st": "ST（ST-T 波異常）",
        "input_details": "查看輸入資料詳細內容（模型格式）",
        "predict": "🔍 預測風險",
        "high_title": "### 結果：模型預測心臟疾病風險較高 (Heart Disease: 1)",
        "low_title": "### 結果：模型預測心臟疾病風險較低 (Heart Disease: 0)",
        "probability": "模型預測為陽性類別的機率：",
        "high_advice": "請與合格的醫療專業人員討論此結果，並評估是否需要進一步檢查。",
        "low_advice": "請維持健康生活習慣，包括規律運動及均衡飲食。模型預測風險較低並不代表完全排除心臟疾病。",
        "load_error": "無法載入模型。請確認 'model.pkl' 與 app.py 位於同一資料夾。錯誤：",
        "prediction_error": "預測時發生錯誤。請確認輸入欄位及資料型態符合模型要求。錯誤：",
        "disclaimer_title": "重要醫療聲明",
        "disclaimer": "本工具僅供教育用途，結果不構成醫療診斷，也不能取代合格醫療專業人員提供的建議、診斷或治療。如有症狀或健康疑慮，請尋求醫療協助。",
    },
}

language = st.sidebar.selectbox(
    "🌐 Language / 語言 / Bahasa",
    ["English", "Indonesia", "繁體中文"],
    index=0,
)
t = TEXT[language]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"{t['load_error']} {e}")
    st.stop()


st.title(t["title"])
st.write(t["intro"])
st.markdown("---")
st.subheader(t["patient_data"])

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        t["age"], min_value=1, max_value=120, value=50, step=1
    )

    sex_label = st.selectbox(t["sex"], [t["male"], t["female"]])
    # Preserve the model's original encoding: M = 0, F = 1.
    sex = 0 if sex_label == t["male"] else 1

    resting_bp = st.number_input(
        t["resting_bp"],
        min_value=0.0,
        max_value=300.0,
        value=120.0,
        step=1.0,
    )

    cholesterol = st.number_input(
        t["cholesterol"],
        min_value=0.0,
        max_value=600.0,
        value=200.0,
        step=1.0,
    )

    fasting_bs_label = st.selectbox(
        t["fasting_bs"], [f"{t['no']} (0)", f"{t['yes']} (1)"]
    )
    fasting_bs = 1.0 if fasting_bs_label == f"{t['yes']} (1)" else 0.0

with col2:
    max_hr = st.number_input(
        t["max_hr"],
        min_value=60.0,
        max_value=220.0,
        value=150.0,
        step=1.0,
    )

    exercise_angina_label = st.selectbox(
        t["exercise_angina"], [t["no"], t["yes"]]
    )
    exercise_angina = 1 if exercise_angina_label == t["yes"] else 0

    oldpeak = st.number_input(
        t["oldpeak"],
        min_value=-5.0,
        max_value=10.0,
        value=0.0,
        step=0.1,
    )

    st_slope_options = [t["up"], t["flat"], t["down"]]
    st_slope_label = st.selectbox(t["st_slope"], st_slope_options)
    st_slope_map = {
        t["up"]: 0,
        t["flat"]: 1,
        t["down"]: 2,
    }
    st_slope = st_slope_map[st_slope_label]

st.markdown("---")
st.subheader(t["ecg_chest"])

col3, col4 = st.columns(2)

with col3:
    cp_options = [t["asy"], t["ata"], t["nap"], t["ta"]]
    cp_type = st.selectbox(t["chest_pain"], cp_options)

with col4:
    ecg_options = [t["normal"], t["lvh"], t["st"]]
    ecg_type = st.selectbox(t["resting_ecg"], ecg_options)

# Translate the visible labels back to the exact original model categories.
cp_code_map = {
    t["asy"]: "ASY",
    t["ata"]: "ATA",
    t["nap"]: "NAP",
    t["ta"]: "TA",
}
ecg_code_map = {
    t["normal"]: "Normal",
    t["lvh"]: "LVH",
    t["st"]: "ST",
}

cp_code = cp_code_map[cp_type]
ecg_code = ecg_code_map[ecg_type]

cp_asy = int(cp_code == "ASY")
cp_ata = int(cp_code == "ATA")
cp_nap = int(cp_code == "NAP")
cp_ta = int(cp_code == "TA")

ecg_lvh = int(ecg_code == "LVH")
ecg_normal = int(ecg_code == "Normal")
ecg_st = int(ecg_code == "ST")

# Keep the original feature names and order expected by model.pkl.
input_data = {
    "Age": [float(age)],
    "Sex": [int(sex)],
    "RestingBP": [float(resting_bp)],
    "Cholesterol": [float(cholesterol)],
    "FastingBS": [float(fasting_bs)],
    "MaxHR": [float(max_hr)],
    "ExerciseAngina": [int(exercise_angina)],
    "Oldpeak": [float(oldpeak)],
    "ST_Slope": [int(st_slope)],
    "ChestPainType_ASY": [cp_asy],
    "ChestPainType_ATA": [cp_ata],
    "ChestPainType_NAP": [cp_nap],
    "ChestPainType_TA": [cp_ta],
    "RestingECG_LVH": [ecg_lvh],
    "RestingECG_Normal": [ecg_normal],
    "RestingECG_ST": [ecg_st],
}

input_df = pd.DataFrame(input_data)

with st.expander(t["input_details"]):
    st.dataframe(input_df)

st.markdown("---")

if st.button(t["predict"], type="primary", use_container_width=True):
    try:
        prediction = model.predict(input_df)[0]

        try:
            prediction_proba = model.predict_proba(input_df)[0]
            prob_positive = prediction_proba[1] * 100
            has_proba = True
        except (AttributeError, IndexError):
            has_proba = False

        if prediction == 1:
            st.error(t["high_title"])
            if has_proba:
                st.write(f"{t['probability']} **{prob_positive:.2f}%**")
            st.warning(t["high_advice"])
        else:
            st.success(t["low_title"])
            if has_proba:
                st.write(f"{t['probability']} **{prob_positive:.2f}%**")
            st.info(t["low_advice"])

    except Exception as e:
        st.error(f"{t['prediction_error']} {e}")

st.markdown("---")
st.subheader(t["disclaimer_title"])
st.caption(t["disclaimer"])
