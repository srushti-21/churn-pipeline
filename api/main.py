from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime
import pickle
import json
import numpy as np
import pandas as pd
import sys
sys.path.append(r"D:\projects\churn-pipeline\src")
from features import build_feature_vector, compute_days_since_last_order

app = FastAPI(title="Churn Scoring API - Fixed")

MODEL_PATH = r"D:\projects\churn-pipeline\data\outputs"

with open(f"{MODEL_PATH}\\churn_model.pkl", 'rb') as f:
    model = pickle.load(f)

with open(f"{MODEL_PATH}\\model_metadata.json", 'r') as f:
    metadata = json.load(f)

class CustomerFeatures(BaseModel):
    customer_unique_id:    str
    total_payment_value:   float
    avg_payment_value:     float | None = None
    total_installments:    float
    avg_review_score:      float | None = None
    review_count:          float
    had_undelivered_order: int
    had_carrier_issue:     int
    wrote_comment:         int
    last_order_date:       str

@app.get("/health")
def health():
    return {
        "status":        "ok",
        "model_version": "v1.0",
        "feature_lib":   "src/features.py",
        "loaded_at":     datetime.now().isoformat()
    }

@app.post("/score")
def score(customer: CustomerFeatures):

    # Single entry point — no inline feature logic ──────────
    # All fills, reference dates, and computations
    # live in src/features.py — shared with training
    feature_vector = build_feature_vector(
        total_payment_value   = customer.total_payment_value,
        avg_payment_value     = customer.avg_payment_value,
        total_installments    = customer.total_installments,
        avg_review_score      = customer.avg_review_score,
        review_count          = customer.review_count,
        had_undelivered_order = customer.had_undelivered_order,
        had_carrier_issue     = customer.had_carrier_issue,
        wrote_comment         = customer.wrote_comment,
        last_order_date       = customer.last_order_date,
    )

    churn_prob      = float(model.predict_proba(feature_vector)[0][1])
    churn_predicted = int(model.predict(feature_vector)[0])

    return {
        "customer_unique_id": customer.customer_unique_id,
        "churn_probability":  round(churn_prob, 4),
        "churn_predicted":    churn_predicted,
        "scored_at":          datetime.now().isoformat(),
        "feature_lib":        "src/features.py v1.0",
    }