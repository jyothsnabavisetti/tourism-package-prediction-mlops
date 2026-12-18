import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "week_3_tourism/data/tourism.csv"
TARGET = "ProdTaken"
PRE_CONTACT_ONLY = True
RANDOM_STATE = 42

df = pd.read_csv(DATASET_PATH)
original_rows = len(df)
df.drop(columns=["CustomerID", "Unnamed: 0"], inplace=True, errors="ignore")
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female", "FEMALE": "Female", "MALE": "Male"})
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
missing_target = int(df[TARGET].isna().sum())
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)
rows_before_dedup = len(df)
df = df.drop_duplicates()
duplicates_removed = rows_before_dedup - len(df)

post_contact_cols = ["PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups", "DurationOfPitch"]
if PRE_CONTACT_ONLY:
    df.drop(columns=post_contact_cols, inplace=True, errors="ignore")
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
os.makedirs("artifacts", exist_ok=True)
Xtrain.to_csv("artifacts/Xtrain.csv", index=False)
Xtest.to_csv("artifacts/Xtest.csv", index=False)
ytrain.to_frame(TARGET).to_csv("artifacts/ytrain.csv", index=False)
ytest.to_frame(TARGET).to_csv("artifacts/ytest.csv", index=False)

print("Original rows:", original_rows)
print("Rows after cleaning:", len(df))
print("Rows removed for missing target:", missing_target)
print("Duplicate rows removed:", duplicates_removed)
print("Train feature shape:", Xtrain.shape, "Test feature shape:", Xtest.shape)
print("Train target distribution:")
print(ytrain.value_counts(normalize=True).round(4))
print("Test target distribution:")
print(ytest.value_counts(normalize=True).round(4))
