import streamlit as st
import pandas as pd
import joblib
import os
from io import BytesIO

st.set_page_config(page_title="Predict Demand", layout="wide")
st.title("🍽️ Predict Food Demand")

model_path = "canteen_model.pkl"
if not os.path.exists(model_path):
    st.warning("⚠️ No trained model found. Please retrain a model first.")
else:
    model = joblib.load(model_path)

    weekday = st.selectbox("Day of the Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    weekday_idx = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(weekday)
    attendance = st.slider("Expected Attendance", 50, 500, 220)
    is_festival = st.checkbox("Is it a festival today?", value=False)
    weather = st.radio("Weather Condition", ["Sunny", "Cloudy", "Rainy"])
    is_weekend = 1 if weekday in ["Saturday", "Sunday"] else 0

    input_data = {
        "Weekday": weekday_idx,
        "Is_Weekend": is_weekend,
        "Is_Festival": int(is_festival),
        "Attendance": attendance,
        "Weather_Cloudy": 1 if weather == "Cloudy" else 0,
        "Weather_Rainy": 1 if weather == "Rainy" else 0,
        "Weather_Sunny": 1 if weather == "Sunny" else 0,
    }

    if st.button("🔍 Predict Demand"):
        food_columns = [col for col in model.feature_names_in_ if col.startswith("Food_Item_")]
        predictions = {}

        for food in food_columns:
            row = input_data.copy()
            for f in food_columns:
                row[f] = 1 if f == food else 0
            df_row = pd.DataFrame([row])
            pred = model.predict(df_row)[0]
            food_name = food.replace("Food_Item_", "")
            predictions[food_name] = round(pred)

        sorted_predictions = dict(sorted(predictions.items(), key=lambda x: x[1], reverse=True))

        # Convert to DataFrame
        pred_df = pd.DataFrame(list(sorted_predictions.items()), columns=["Food Item", "Predicted Servings"])

        st.subheader("📊 Predicted Demand Bar Chart")
        st.bar_chart(pred_df.set_index("Food Item"))

        st.subheader("📋 Predicted Demand Table")
        st.dataframe(pred_df, use_container_width=True)

        # CSV Download
        buffer = BytesIO()
        pred_df.to_csv(buffer, index=False)
        buffer.seek(0)

        st.download_button(
            label="📥 Download Predictions as CSV",
            data=buffer,
            file_name="predicted_demand.csv",
            mime="text/csv"
        )
