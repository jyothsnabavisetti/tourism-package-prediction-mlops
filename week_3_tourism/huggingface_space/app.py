
import os
import json
import joblib
import pandas as pd
import gradio as gr
import spaces

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "tourism_model.joblib"))

with open(os.path.join(BASE_DIR, "model_metadata.json")) as f:
    metadata = json.load(f)

feature_names = metadata["feature_names"]

@spaces.GPU(duration=60)
def predict(
    Age, TypeofContact, CityTier, Occupation, Gender,
    NumberOfPersonVisiting, PreferredPropertyStar,
    MaritalStatus, NumberOfTrips, Passport, OwnCar,
    NumberOfChildrenVisiting, Designation, MonthlyIncome
):
    values = {
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "Designation": Designation,
        "MonthlyIncome": MonthlyIncome
    }

    input_df = pd.DataFrame([values], columns=feature_names)

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    if prediction == 1:
        message = "Customer is more likely to purchase the tourism package."
    else:
        message = "Customer is less likely to purchase the tourism package."

    return message, f"{probability:.1%}"

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age", value=37, precision=0),
        gr.Dropdown(["Company Invited", "Self Enquiry"],
                    label="Type of Contact", value="Company Invited"),
        gr.Number(label="City Tier", value=2, precision=0),
        gr.Dropdown(
            ["Free Lancer", "Large Business", "Salaried", "Small Business"],
            label="Occupation", value="Free Lancer"
        ),
        gr.Dropdown(["Female", "Male"], label="Gender", value="Female"),
        gr.Number(label="Number of Persons Visiting", value=2, precision=0),
        gr.Number(label="Preferred Property Star", value=3, precision=0),
        gr.Dropdown(
            ["Divorced", "Married", "Single", "Unmarried"],
            label="Marital Status", value="Married"
        ),
        gr.Number(label="Number of Trips", value=3, precision=0),
        gr.Radio([0, 1], label="Passport", value=0),
        gr.Radio([0, 1], label="Own Car", value=0),
        gr.Number(label="Number of Children Visiting", value=0, precision=0),
        gr.Dropdown(
            ["AVP", "Executive", "Manager", "Senior Manager", "VP"],
            label="Designation", value="AVP"
        ),
        gr.Number(label="Monthly Income", value=23000)
    ],
    outputs=[
        gr.Textbox(label="Purchase Prediction"),
        gr.Textbox(label="Estimated Purchase Probability")
    ],
    title="Tourism Package Purchase Prediction",
    description=(
        "Estimate a customer's likelihood of purchasing a Wellness "
        "Tourism Package using information available before a sales pitch. "
        "This prediction supports customer prioritization; it is not "
        "a guarantee of purchase."
    )
)

if __name__ == "__main__":
    demo.launch()
