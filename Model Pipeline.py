import joblib
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def train_and_save_model():
    """Fetches data, trains a pipeline, and saves artifacts."""
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train.to_csv("reference_data.csv", index=False)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))
    ])

    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, "housing_model.pkl")
    print(f"Model update complete. Test MAE: {mean_absolute_error(y_test, pipeline.predict(X_test)):.4f}")


train_and_save_model()

app = FastAPI(title="Production Housing API")
model = joblib.load("housing_model.pkl")
reference_df = pd.read_csv("reference_data.csv")


class HouseFeatures(BaseModel):
    MedInc: float;
    HouseAge: float;
    AveRooms: float;
    AveBedrms: float
    Population: float;
    AveOccup: float;
    Latitude: float;
    Longitude: float


@app.post("/predict")
def predict(features: HouseFeatures):
    data_in = pd.DataFrame([features.dict()])
    return {"prediction": float(model.predict(data_in)[0])}


@app.post("/monitor/drift")
def check_drift(current_batch: list[HouseFeatures]):
    """Statistical check: Training data vs Production batch."""
    curr_df = pd.DataFrame([f.dict() for f in current_batch])
    report = {}
    is_drifting = False

    for col in reference_df.columns:
        _, p_val = ks_2samp(reference_df[col], curr_df[col])
        drift_found = p_val < 0.05
        report[col] = {"p_value": round(p_val, 4), "drift": drift_found}
        if drift_found: is_drifting = True

    return {"status": "Warning" if is_drifting else "Stable", "details": report}


@app.post("/model/retrain")
def trigger_retrain():
    """Reloads model with fresh training."""
    global model, reference_df
    train_and_save_model()
    model = joblib.load("housing_model.pkl")
    reference_df = pd.read_csv("reference_data.csv")
    return {"message": "Model retrained and reloaded in memory."}