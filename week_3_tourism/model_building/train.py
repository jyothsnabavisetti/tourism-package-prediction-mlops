import os
import json
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

Xtrain = pd.read_csv("artifacts/Xtrain.csv")
Xtest = pd.read_csv("artifacts/Xtest.csv")
ytrain = pd.read_csv("artifacts/ytrain.csv").squeeze("columns")
ytest = pd.read_csv("artifacts/ytest.csv").squeeze("columns")
numeric_features = Xtrain.select_dtypes(include="number").columns.tolist()
categorical_features = Xtrain.select_dtypes(exclude="number").columns.tolist()
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features)
])
pipeline = Pipeline([("preprocessor", preprocessor), ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))])
param_grid = {
    "model__n_estimators": [150, 250],
    "model__max_depth": [None, 12],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}
# Allow filesystem tracking with MLflow 3.0.1
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

# Configure MLflow to use SQLite instead of the deprecated file store
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Tourism_Package_Prediction_CI")
search = GridSearchCV(pipeline, param_grid, scoring="f1", cv=3, n_jobs=-1)
search.fit(Xtrain, ytrain)
print("Best CV F1:", search.best_score_)
model = search.best_estimator_
pred = model.predict(Xtest)
prob = model.predict_proba(Xtest)[:, 1]
metrics = {
    "accuracy": accuracy_score(ytest, pred),
    "precision": precision_score(ytest, pred, zero_division=0),
    "recall": recall_score(ytest, pred, zero_division=0),
    "f1": f1_score(ytest, pred, zero_division=0),
    "roc_auc": roc_auc_score(ytest, prob)
}
with mlflow.start_run(run_name="RandomForest_Tuned_Production"):
    mlflow.log_params(search.best_params_)
    mlflow.log_metrics(metrics)
    signature = mlflow.models.infer_signature(Xtrain, model.predict(Xtrain))
    mlflow.sklearn.log_model(model, name="tourism_model", signature=signature, input_example=Xtrain.head(5))

os.makedirs("week_3_tourism/deployment", exist_ok=True)
joblib.dump(model, "week_3_tourism/deployment/tourism_model.joblib")
metadata = {
    "feature_names": Xtrain.columns.tolist(),
    "pre_contact_only": True,
    "best_params": search.best_params_,
    "test_metrics": metrics
}
with open("week_3_tourism/deployment/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print("Best parameters:", search.best_params_)
print("Test metrics:", metrics)
print("Model and metadata saved.")
