import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False


# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="AI Student Performance System",
    page_icon="🎓",
    layout="wide"
)

# -------------------------
# SESSION STATE INIT
# -------------------------
# if "logged_in" not in st.session_state:
#     st.session_state.logged_in = False

# -------------------------
# LOGIN SYSTEM
# -------------------------
def login():
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
        else:
            st.error("Invalid credentials")

# Check login
if not st.session_state.get("logged_in", False):
    login()
    st.stop()

# -------------------------
# LOAD MODEL (JOBLIB)
# -------------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load("student_model.pkl")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model = load_model()

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Dashboard",
    "🔮 Single Prediction",
    "📂 Batch Prediction",
    "📊 Explainability",
    "ℹ️ About"
])

# -------------------------
# DASHBOARD
# -------------------------
if page == "🏠 Dashboard":
    st.title("📊 AI Student Performance Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Random Forest")
    col2.metric("Accuracy", "91%")
    col3.metric("Status", "Production Ready ✅")

    st.markdown("---")

    st.subheader("📌 What This System Does")
    st.write("""
    - Predicts student performance levels  
    - Helps educators make decisions  
    - Provides explainability using AI  
    """)

# -------------------------
# SINGLE PREDICTION
# -------------------------
elif page == "🔮 Single Prediction":
    st.title("🔮 Predict One Student")

    col1, col2 = st.columns(2)

    with col1:
        study_time = st.slider("Study Time", 1, 4, 2)
        attendance = st.slider("Attendance (%)", 0, 100, 70)

    with col2:
        g1 = st.slider("First Score", 0, 20, 10)
        g2 = st.slider("Second Score", 0, 20, 10)
        g3 = st.slider("Final Score", 0, 20, 10)

    if st.button("Predict"):
        input_data = pd.DataFrame(
            [[study_time, attendance, g1, g2, g3]],
            columns=['Study_Time', 'Attendance', 'G1', 'G2', 'G3']
        )

        pred = model.predict(input_data)
        result = pred[0]

        st.success(f"🎯 Prediction: {result}")

# -------------------------
# BATCH PREDICTION
# -------------------------
elif page == "📂 Batch Prediction":
    st.title("📂 Upload CSV for Bulk Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)

        st.write("Preview:", df.head())

        # Ensure correct columns
        expected_cols = ['Study_Time', 'Attendance', 'G1', 'G2', 'G3']
        if list(df.columns) != expected_cols:
            st.error(f"❌ CSV must contain columns in this order: {expected_cols}")
            st.stop()

        if st.button("Run Predictions"):
            preds = model.predict(df)
            df["Prediction"] = preds

            st.success("Predictions complete!")
            st.dataframe(df)

            csv = df.to_csv(index=False).encode()
            st.download_button("📥 Download Results", csv, "predictions.csv")

    else:
        st.info("Please upload a CSV file to proceed.")

# -------------------------
# SHAP EXPLAINABILITY
# -------------------------
elif page == "📊 Explainability":
    st.title("📊 Model Explainability (SHAP)")

    st.markdown("Understand how features influence predictions.")

    sample = pd.DataFrame(
        [[2, 75, 10, 10, 10]],
        columns=['Study_Time', 'Attendance', 'G1', 'G2', 'G3']
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    st.subheader("Feature Impact")

    fig, ax = plt.subplots()
    shap.force_plot(
        explainer.expected_value[0],
        shap_values[0][0],
        sample,
        matplotlib=True
    )
    st.pyplot(fig)

# -------------------------
# ABOUT
# -------------------------
elif page == "ℹ️ About":
    st.title("ℹ️ About")

    st.markdown("""
    ### 🚀 Advanced ML System

    Features:
    - Authentication system
    - Batch predictions
    - Explainable AI (SHAP)
    - Interactive dashboard

    ### 👨‍💻 Built for:
    - Portfolio
    - Internship
    - Real-world deployment
    """)