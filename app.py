import streamlit as st
import pandas as pd
import joblib

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Stroke Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f8fafc;
    }

    .hero {
        padding: 30px;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f766e, #155e75);
        color: white;
        text-align: center;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 42px;
        margin-bottom: 8px;
    }

    .hero p {
        font-size: 18px;
        margin: 0;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 12px;
        color: #134e4a;
    }

    .info-card {
        padding: 20px;
        border-radius: 15px;
        background-color: white;
        border: 1px solid #e2e8f0;
        margin-bottom: 20px;
    }

    .result-card {
        padding: 25px;
        border-radius: 18px;
        text-align: center;
        margin-top: 25px;
    }

    .low-risk {
        background-color: #ecfdf5;
        border: 2px solid #10b981;
    }

    .high-risk {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
    }

    .footer {
        text-align: center;
        color: #64748b;
        font-size: 14px;
        padding: 25px;
        margin-top: 35px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# LOAD MODEL AND SCALER
# ============================================================

try:
    model = joblib.load("stroke_prediction_model.pkl")
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    st.error("Unable to load the trained model or scaler.")
    st.exception(e)
    st.stop()

# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🏥 Stroke Prediction System</h1>
        <p>Machine Learning Based Stroke Risk Prediction</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    "Enter the patient's information below to estimate stroke risk "
    "using the trained machine learning model."
)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📌 About the Project")

    st.write(
        "This application uses machine learning to estimate stroke "
        "risk from selected patient characteristics."
    )

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("**Task:** Stroke Risk Classification")
    st.write("**Dataset:** Healthcare Stroke Dataset")
    st.write("**Records:** 5,110")
    st.write("**Input Features:** 10")
    st.write("**Class Balancing:** SMOTE")
    st.write("**Scaling:** StandardScaler")
    st.write("**Deployment:** Streamlit")

    st.divider()

    st.subheader("📋 Input Features")

    st.write(
        """
        • Gender  
        • Age  
        • Hypertension  
        • Heart Disease  
        • Ever Married  
        • Work Type  
        • Residence Type  
        • Average Glucose Level  
        • BMI  
        • Smoking Status
        """
    )

# ============================================================
# PATIENT INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">👤 Patient Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male", "Other"]
    )

with col2:
    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=1.0
    )

with col3:
    ever_married = st.selectbox(
        "Ever Married",
        ["No", "Yes"]
    )

# ============================================================
# HEALTH INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">❤️ Health Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    hypertension = st.selectbox(
        "Hypertension",
        ["No", "Yes"]
    )

with col2:
    heart_disease = st.selectbox(
        "Heart Disease",
        ["No", "Yes"]
    )

with col3:
    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0,
        step=0.1
    )

# ============================================================
# LIFESTYLE & DEMOGRAPHIC INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">🏠 Lifestyle & Demographic Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    work_type = st.selectbox(
        "Work Type",
        [
            "Private",
            "Self-employed",
            "Govt_job",
            "children",
            "Never_worked"
        ]
    )

with col2:
    residence_type = st.selectbox(
        "Residence Type",
        ["Urban", "Rural"]
    )

with col3:
    smoking_status = st.selectbox(
        "Smoking Status",
        [
            "never smoked",
            "formerly smoked",
            "smokes",
            "Unknown"
        ]
    )

# ============================================================
# CLINICAL INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">🧪 Clinical Information</div>',
    unsafe_allow_html=True
)

avg_glucose_level = st.number_input(
    "Average Glucose Level",
    min_value=0.0,
    max_value=300.0,
    value=100.0,
    step=0.1
)

# ============================================================
# PREDICTION
# ============================================================

st.divider()

predict_button = st.button(
    "🔍 Predict Stroke Risk",
    type="primary",
    use_container_width=True
)

if predict_button:

    # ========================================================
    # CATEGORY ENCODING
    # ========================================================

    gender_map = {
        "Female": 0,
        "Male": 1,
        "Other": 2
    }

    hypertension_map = {
        "No": 0,
        "Yes": 1
    }

    heart_disease_map = {
        "No": 0,
        "Yes": 1
    }

    ever_married_map = {
        "No": 0,
        "Yes": 1
    }

    work_type_map = {
        "Govt_job": 0,
        "Never_worked": 1,
        "Private": 2,
        "Self-employed": 3,
        "children": 4
    }

    residence_map = {
        "Rural": 0,
        "Urban": 1
    }

    smoking_map = {
        "Unknown": 0,
        "formerly smoked": 1,
        "never smoked": 2,
        "smokes": 3
    }

    # ========================================================
    # CREATE INPUT DATAFRAME
    # ========================================================

    input_data = pd.DataFrame({
        "gender": [gender_map[gender]],
        "age": [age],
        "hypertension": [hypertension_map[hypertension]],
        "heart_disease": [heart_disease_map[heart_disease]],
        "ever_married": [ever_married_map[ever_married]],
        "work_type": [work_type_map[work_type]],
        "Residence_type": [residence_map[residence_type]],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "smoking_status": [smoking_map[smoking_status]]
    })

    # ========================================================
    # SCALE INPUT
    # ========================================================

    input_scaled = scaler.transform(input_data)

    # ========================================================
    # MAKE PREDICTION
    # ========================================================

    prediction = model.predict(input_scaled)

    # ========================================================
    # PREDICTION PROBABILITY
    # ========================================================

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]

    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    st.markdown("---")

    if prediction[0] == 1:

        st.markdown(
            """
            <div class="result-card high-risk">
                <h2>⚠️ Higher Predicted Stroke Risk</h2>
                <p>
                The machine learning model predicts that the patient
                may be at higher risk of stroke.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class="result-card low-risk">
                <h2>✅ Lower Predicted Stroke Risk</h2>
                <p>
                The machine learning model predicts that the patient
                is unlikely to have a stroke based on the provided inputs.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ========================================================
    # PROBABILITY
    # ========================================================

    if probability is not None:

        st.subheader("📊 Model Prediction Probability")

        probability_percentage = probability * 100

        st.progress(float(probability))

        st.metric(
            "Predicted Stroke Probability",
            f"{probability_percentage:.2f}%"
        )

    # ========================================================
    # PATIENT SUMMARY
    # ========================================================

    st.subheader("📋 Patient Input Summary")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:

        st.write(f"**Gender:** {gender}")
        st.write(f"**Age:** {age:.0f}")
        st.write(f"**Hypertension:** {hypertension}")
        st.write(f"**Heart Disease:** {heart_disease}")
        st.write(f"**Ever Married:** {ever_married}")

    with summary_col2:

        st.write(f"**Work Type:** {work_type}")
        st.write(f"**Residence Type:** {residence_type}")
        st.write(f"**Average Glucose Level:** {avg_glucose_level:.1f}")
        st.write(f"**BMI:** {bmi:.1f}")
        st.write(f"**Smoking Status:** {smoking_status}")

# ============================================================
# MEDICAL DISCLAIMER
# ============================================================

st.markdown("---")

st.warning(
    """
    ⚠️ **Medical Disclaimer**

    This application is intended for educational and academic purposes only.
    It is not a medical diagnostic tool and should not replace professional
    medical advice, diagnosis, or treatment.
    """
)

# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <strong>Stroke Prediction System</strong><br>
        Machine Learning Project • Python • Scikit-learn • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)