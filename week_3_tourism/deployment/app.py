import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "tourism_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")

st.set_page_config(page_title="Tourism Package Prediction", page_icon="🌴")
st.title("Tourism Package Purchase Prediction")
st.write("Estimate whether a customer is likely to purchase a Wellness Tourism Package.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run the GitHub Actions training workflow first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    metadata = json.load(f)

feature_names = metadata["feature_names"]
st.caption("Enter the customer information below. The prediction is an estimate, not a guarantee.")

# Inputs based on the dataset's common value ranges.
input_values = {}
numeric_defaults = {
    "Age": (18, 80, 35),
    "CityTier": (1, 3, 1),
    "NumberOfPersonVisiting": (1, 10, 2),
    "PreferredPropertyStar": (3, 5, 3),
    "NumberOfTrips": (0, 30, 3),
    "Passport": (0, 1, 0),
    "OwnCar": (0, 1, 0),
    "NumberOfChildrenVisiting": (0, 5, 0),
    "MonthlyIncome": (1000, 100000, 25000),
}
categorical_options = {
    "TypeofContact": ["Company Invited", "Self Enquiry"],
    "Occupation": ["Salaried", "Small Business", "Large Business"],
    "Gender": ["Male", "Female"],
    "MaritalStatus": ["Married", "Single", "Divorced", "Unmarried"],
    "Designation": ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
    "ProductPitched": ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"],
}
for feature in feature_names:
    if feature in numeric_defaults:
        low, high, default = numeric_defaults[feature]
        input_values[feature] = st.number_input(feature, min_value=low, max_value=high, value=default)
    elif feature in categorical_options:
        input_values[feature] = st.selectbox(feature, categorical_options[feature])
    elif feature == "PitchSatisfactionScore":
        input_values[feature] = st.selectbox(feature, [1, 2, 3, 4, 5])
    elif feature == "NumberOfFollowups":
        input_values[feature] = st.number_input(feature, min_value=0, max_value=10, value=3)
    elif feature == "DurationOfPitch":
        input_values[feature] = st.number_input(feature, min_value=0, max_value=60, value=10)
    else:
        input_values[feature] = st.text_input(feature, value="")

if st.button("Predict purchase likelihood"):
    input_df = pd.DataFrame([input_values], columns=feature_names)
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    if prediction == 1:
        st.success("The model predicts that this customer is likely to purchase.")
    else:
        st.info("The model predicts that this customer is less likely to purchase.")
