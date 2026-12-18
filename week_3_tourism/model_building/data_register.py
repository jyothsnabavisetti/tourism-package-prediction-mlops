import pandas as pd

RAW_PATH = "week_3_tourism/data/tourism.csv"
expected_columns = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"
]

df = pd.read_csv(RAW_PATH)
missing = [col for col in expected_columns if col not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")
if df["ProdTaken"].isna().any():
    raise ValueError("ProdTaken contains missing values; resolve them before registration.")
if not set(pd.to_numeric(df["ProdTaken"], errors="coerce").unique()).issubset({0, 1}):
    raise ValueError("ProdTaken must contain only 0 and 1.")

print("Dataset registration and validation successful.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Missing values:")
print(df.isnull().sum().to_string())
print("Exact duplicate rows:", df.duplicated().sum())
print("Target distribution:")
print(df["ProdTaken"].value_counts(dropna=False).to_string())
print("Target percentage:")
print((df["ProdTaken"].value_counts(normalize=True) * 100).round(2).to_string())
