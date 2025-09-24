import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# -------------------------------
# Train the model
# -------------------------------
@st.cache_resource
def train_model():
    data = load_breast_cancer()
    feature_idx = [0, 1, 2, 3, 4]  # Using 5 features
    X, y = data.data[:, feature_idx], data.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(X_scaled, y)

    selected_features = [data.feature_names[i] for i in feature_idx]
    return model, scaler, selected_features, data.target_names

# Load model
model, scaler, selected_features, target_names = train_model()

# -------------------------------
# App title
# -------------------------------
st.title("🧬 Cancer Detection App")
st.write("This app predicts whether a breast tumor is **benign** or **malignant** using 5 features.")

# -------------------------------
# User input
# -------------------------------
st.sidebar.header("Enter Patient Data")

def user_input_features():
    inputs = []
    defaults = [14.0, 19.0, 90.0, 600.0, 0.1]  # average values
    for i, feature in enumerate(selected_features):
        value = st.sidebar.number_input(f"{feature}", value=defaults[i], format="%.4f")
        inputs.append(value)
    return np.array(inputs).reshape(1, -1)

user_data = user_input_features()

# Prediction for single patient
if st.button("🔍 Predict (Single Patient)"):
    scaled_data = scaler.transform(user_data)
    prediction = model.predict(scaled_data)[0]
    proba = model.predict_proba(scaled_data)[0][prediction]
    result = target_names[prediction]

    st.subheader("✅ Prediction Result")
    st.write(f"The tumor is **{result.upper()}** with confidence **{proba*100:.2f}%**")

    if result == "malignant":
        st.error("⚠️ Malignant tumor detected! Please consult a doctor.")
    else:
        st.success("💚 Benign tumor detected.")

# -------------------------------
# Bulk prediction via CSV
# -------------------------------
st.sidebar.header("Upload CSV for Bulk Prediction")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df_upload = pd.read_csv(uploaded_file)
    st.write("📂 Uploaded Dataset:", df_upload.head())

    # Scale and predict
    scaled_data = scaler.transform(df_upload[selected_features])
    predictions = model.predict(scaled_data)
    df_upload['Prediction'] = [target_names[p] for p in predictions]

    st.subheader("📊 Bulk Prediction Results")
    st.dataframe(df_upload)

    # Bar chart
    st.subheader("📈 Prediction Distribution")
    counts = df_upload['Prediction'].value_counts()
    fig, ax = plt.subplots()
    counts.plot(kind="bar", color=["green", "red"], ax=ax)
    ax.set_title("Benign vs Malignant Predictions")
    ax.set_ylabel("Number of Patients")
    st.pyplot(fig)

    # Confidence histogram
    st.subheader("📉 Confidence Score Distribution")
    probs = model.predict_proba(scaled_data)
    df_upload['Confidence'] = probs.max(axis=1)
    fig2, ax2 = plt.subplots()
    ax2.hist(df_upload['Confidence'], bins=10, color="skyblue", edgecolor="black")
    ax2.set_title("Confidence Levels of Predictions")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Frequency")
    st.pyplot(fig2)

    # Download button
    csv_out = df_upload.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Results CSV", csv_out, "bulk_predictions.csv", "text/csv")
