import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("rf_model.pkl")

st.set_page_config(page_title="Predictive Maintenance App")
st.title("🔧 Predictive Maintenance for Smart Manufacturing")

# File uploader
uploaded_file = st.file_uploader("Upload your CMAPSS-style CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # Load data
        df = pd.read_csv(uploaded_file)
        st.subheader("📊 Uploaded Data Preview")
        st.write(df.head())

        # Check required columns
        required_columns = ['cycle', 'sensor1', 'sensor2', 'sensor3']
        if not all(col in df.columns for col in required_columns):
            st.error(f"Missing one or more required columns: {required_columns}")
        else:
            # Make predictions
            X = df[required_columns]
            predictions = model.predict(X)
            df["prediction"] = predictions

            st.subheader("✅ Prediction Results")
            st.write(df[["cycle", "sensor1", "sensor2", "sensor3", "prediction"]])
            

            # Optional: Download results
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Results as CSV", csv, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"An error occurred while processing the file: {e}")
else:
    st.info("👈 Upload a CSV file to start.")
