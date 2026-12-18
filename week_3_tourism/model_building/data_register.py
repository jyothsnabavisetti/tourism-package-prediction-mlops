import pandas as pd

RAW_PATH = "week_3_tourism/data/tourism.csv"

expected_columns = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "Occupation", "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "OwnCar",
    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
    "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
    "DurationOfPitch"
]

df = pd.read_csv(RAW_PATH)
missing = [col for col in expected_columns if col not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

if "ProdTaken" not in df.columns:
    raise ValueError("Target column ProdTaken is missing.")
if not set(df["ProdTaken"].dropna().unique()).issubset({0, 1}):
    raise ValueError("ProdTaken must contain only 0 and 1.")

print("Dataset registration and validation successful.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Missing values by column:")
print(df.isnull().sum())
print("Target distribution:")
print(df["ProdTaken"].value_counts(dropna=False))
