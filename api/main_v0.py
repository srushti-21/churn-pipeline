from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime
import pickle
import json
import numpy as np
import pandas as pd
import os

app = FastAPI(title="Churn Scoring API")
main
MODEL_PATH = r"D:\projects\churn-pipeline\data\outputs"

# Load model + metadata at startup
with open(f"{MODEL_PATH}\\churn_model.pkl", 'rb') as f:
    model = pickle.load(f)

with open(f"{MODEL_PATH}\\model_metadata.json", 'r') as f:
    metadata = json.load(f)

class CustomerFeatures(BaseModel):
    customer_unique_id:    str
    total_payment_value:   float
    avg_payment_value:     float | None = None   # nullable — skew bug 3 fires here
    total_installments:    float
    avg_review_score:      float | None = None   # nullable — skew bug 1 fires here
    review_count:          float
    had_undelivered_order: int
    had_carrier_issue:     int
    wrote_comment:         int
    last_order_date:       str                   # skew bug 2 fires here

@app.get("/health")
def health():
    return {
        "status":         "ok",
        "model_version":  "v1.0",
        "reference_date": metadata['reference_date'],
        "loaded_at":      datetime.now().isoformat()
    }

@app.post("/score")
def score(customer: CustomerFeatures):

    # BUG 1: Serving fills null review_score with -1 ───────
    # Training filled with 0 → out of distribution
    avg_review_score = customer.avg_review_score if customer.avg_review_score is not None else -1

    # BUG 2: Serving uses datetime.now() ───────────────────
    # Training used fixed reference date 2018-10-18
    # Any customer with last_order_date in 2017-2018 will have
    # massively inflated days_since_last_order in serving
    last_order_date       = pd.to_datetime(customer.last_order_date)
    days_since_last_order = (datetime.now() - last_order_date).days

    # BUG 3: Serving fills null avg_payment_value with median -
    # Training filled with mean (158.71)
    # median will be different → feature shift for null customers
    SERVING_PAYMENT_MEDIAN = 120.0   # hardcoded - simulating a careless dev
    avg_payment_value = (
        customer.avg_payment_value
        if customer.avg_payment_value is not None
        else SERVING_PAYMENT_MEDIAN
    )

    feature_vector = np.array([[
        customer.total_payment_value,
        avg_payment_value,
        customer.total_installments,
        avg_review_score,
        customer.review_count,
        customer.had_undelivered_order,
        customer.had_carrier_issue,
        customer.wrote_comment,
    ]])

    churn_prob      = float(model.predict_proba(feature_vector)[0][1])
    churn_predicted = int(model.predict(feature_vector)[0])

    return {
        "customer_unique_id":    customer.customer_unique_id,
        "churn_probability":     round(churn_prob, 4),
        "churn_predicted":       churn_predicted,
        "scored_at":             datetime.now().isoformat(),
        # Debug info — shows what serving actually computed
        "_debug": {
            "avg_review_score_used":    avg_review_score,
            "days_since_last_order":    days_since_last_order,
            "avg_payment_value_used":   avg_payment_value,
            "reference_used":          "datetime.now()",
        }
    }