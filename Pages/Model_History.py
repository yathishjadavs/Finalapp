import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Training History", layout="wide")
st.title("📑 Model Training History")

history_path = "models/training_history.csv"  # <-- fixed path to match training page

if os.path.exists(history_path):
    history_df = pd.read_csv(history_path)
    st.write("### 📈 Training Performance Over Time")
    st.dataframe(history_df, use_container_width=True)

    st.subheader("📊 Metrics Overview")
    st.line_chart(history_df[["MAE", "R²"]])
else:
    st.warning("⚠️ No training history found yet. Retrain a model first.")
