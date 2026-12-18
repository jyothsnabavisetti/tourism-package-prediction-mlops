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
st.write("Estimate a customer's likelihood of purchasing a Wellness Tourism Package using information available before a sales pitch.")
if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("The trained model or metadata is not available. Run the GitHub Actions training workflow first.")
    st.stop()
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    metadata = json.load(f)
feature_names = metadata["feature_names"]
st.caption("This prediction supports customer prioritization; it is not a guarantee of purchase.")

numeric_defaults = {
    "Age": (18, 61, 37), "CityTier": (1, 3, 2),
    "NumberOfPersonVisiting": (1, 5, 2), "PreferredPropertyStar": (3, 5, 3),
    "NumberOfTrips": (1, 22, 3), "Passport": (0, 1, 0),
    "OwnCar": (0, 1, 0), "NumberOfChildrenVisiting": (0, 3, 0),
    "MonthlyIncome": (1000, 98678, 23000)
}
categorical_options = {
    "TypeofContact": ["Company Invited", "Self Enquiry"],
    "Occupation": ["Free Lancer", "Large Business", "Salaried", "Small Business"],
    "Gender": ["Female", "Male"],
    "MaritalStatus": ["Divorced", "Married", "Single", "Unmarried"],
    "Designation": ["AVP", "Executive", "Manager", "Senior Manager", "VP"]
}
input_values = {}
with st.form("customer_prediction_form"):
    for feature in feature_names:
        if feature in numeric_defaults:
            low, high, default = numeric_defaults[feature]
            input_values[feature] = st.number_input(feature, min_value=low, max_value=high, value=default)
        elif feature in categorical_options:
            input_values[feature] = st.selectbox(feature, categorical_options[feature])
        else:
            st.warning(f"No input control is configured for model feature: {feature}")
    submitted = st.form_submit_button("Predict purchase likelihood")
if submitted:
    input_df = pd.DataFrame([input_values], columns=feature_names)
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    if prediction == 1:
        st.success("The model predicts this customer is more likely to purchase.")
    else:
        st.info("The model predicts this customer is less likely to purchase.")
