import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "laptop_pipeline.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
INDEX_HTML = BASE_DIR / "index.html"

_MODEL = None
_METRICS = None

def get_model():
    global _MODEL, _METRICS
    if _MODEL is None:
        _MODEL = joblib.load(MODEL_PATH)
        if METRICS_PATH.exists():
            _METRICS = json.loads(METRICS_PATH.read_text())
    return _MODEL, _METRICS

app = FastAPI(title="Laptop Price Predictor")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

@app.get("/")
def home():
    return FileResponse(INDEX_HTML)

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/metrics")
def metrics():
    _, m = get_model()
    if not m:
        return {}
    return {k: v for k, v in m.items() if k != "schema"}

@app.get("/api/schema")
def schema():
    _, m = get_model()
    return m.get("schema", {}) if m else {}

@app.post("/api/predict")
def predict(payload: dict[str, Any]):
    model, m = get_model()
    schema = m.get("schema", {})
    row = {}
    for col, meta in schema.items():
        val = payload.get(col)
        if val is None or val == "":
            val = meta["mean"] if meta["type"] == "numeric" else meta["options"][0]
        row[col] = float(val) if meta["type"] == "numeric" else str(val)
    df = pd.DataFrame([row])
    pred = float(model.predict(df)[0])
    return {"predicted_price": round(pred, 2)}