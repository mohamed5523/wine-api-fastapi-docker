from pathlib import Path

import joblib
from fastapi import FastAPI

from app.schemas import WineFeatures, WinePrediction

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "wine_model.joblib"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
classes = bundle["classes"]

app = FastAPI(title="Wine cultivar API", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=WinePrediction)
def predict(wine: WineFeatures):
    # same column order as FEATURES in src/train.py
    row = [[wine.alcohol, wine.flavanoids, wine.color_intensity, wine.proline]]
    class_id = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][class_id])
    return {"prediction": classes[class_id], "probability": round(probability, 3)}
