# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pathlib

app = FastAPI(title="HealOn Model API")

MODELS_DIR = pathlib.Path("models")

# Load models lazily (first request) into dict
_loaded = {}

class PredictRequest(BaseModel):
    features: list  # numeric features in correct order

def load_model_for(dataset):
    key = f"{dataset}"
    if key in _loaded:
        return _loaded[key]
    path = MODELS_DIR / f"{dataset}_best.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model {path} not found")
    pipe = joblib.load(path)
    _loaded[key] = pipe
    return pipe

@app.post("/predict/{dataset}")
def predict(dataset: str, req: PredictRequest):
    try:
        pipe = load_model_for(dataset)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    X = np.array(req.features).reshape(1, -1)
    try:
        proba = pipe.predict_proba(X)[0,1] if hasattr(pipe, "predict_proba") else None
        pred = int(pipe.predict(X)[0])
        return {"prediction": pred, "probability": float(proba) if proba is not None else None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
