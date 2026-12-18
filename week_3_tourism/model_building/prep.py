import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "week_3_tourism/data/tourism.csv"
PRE_CONTACT_ONLY = True
TARGET = "ProdTaken"

df = pd.read_csv(DATASET_PATH)

# Remove identifier and accidental index columns.
df.drop(columns=["CustomerID", "Unnamed: 0"], inplace=True, errors="ignore")

# Normalize text values and common spelling variants.
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female", "FEMALE": "Female", "MALE": "Male"})

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET]).drop_duplicates()
df[TARGET] = df[TARGET].astype(int)

# Exclude variables that are only available during/after a sales pitch.
post_contact_cols = [
    "PitchSatisfactionScore", "ProductPitched",
    "NumberOfFollowups", "DurationOfPitch"
]
if PRE_CONTACT_ONLY:
    df.drop(columns=post_contact_cols, inplace=True, errors="ignore")

X = df.drop(columns=[TARGET])
y = df[TARGET]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

os.makedirs("artifacts", exist_ok=True)
Xtrain.to_csv("artifacts/Xtrain.csv", index=False)
Xtest.to_csv("artifacts/Xtest.csv", index=False)
ytrain.to_frame(TARGET).to_csv("artifacts/ytrain.csv", index=False)
ytest.to_frame(TARGET).to_csv("artifacts/ytest.csv", index=False)

print("Data preparation complete.")
print("Train shape:", Xtrain.shape, "Test shape:", Xtest.shape)
print("Target distribution in train:")
print(ytrain.value_counts(normalize=True))
