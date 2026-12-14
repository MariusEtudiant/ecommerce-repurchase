import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .data import MODELS_DIR

model = joblib.load(MODELS_DIR / "model.joblib")
meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
app = FastAPI(title="Prédiction de rachat à 90 jours")


class Customer(BaseModel):
    recency_days: int = Field(ge=0)
    tenure_days: int = Field(ge=0)
    n_orders: int = Field(ge=1)
    n_orders_90d: int = Field(ge=0)
    n_orders_365d: int = Field(ge=0)
    revenue: float
    revenue_90d: float
    avg_basket: float
    n_products: int = Field(ge=1)
    return_rate: float = Field(ge=0, le=1)
    days_between_orders: float | None = None
    is_uk: int = Field(ge=0, le=1)


@app.get("/health")
def health() -> dict:
    return {"model": meta["model"], "trained_at": meta["trained_at"], "test_roc_auc": meta["test"][meta["model"]]["roc_auc"]}


@app.post("/predict")
def predict(customers: list[Customer]) -> list[dict]:
    X = pd.DataFrame([c.model_dump() for c in customers])[meta["features"]].astype(float)
    proba = model.predict_proba(X)[:, 1]
    return [{"repurchase_90d_proba": round(float(p), 4)} for p in proba]
