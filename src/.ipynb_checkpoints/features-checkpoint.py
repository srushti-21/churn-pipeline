import pandas as pd
import numpy as np
from datetime import datetime

# Shared constants ─────────────────────────────────────────
# These must be identical in training and serving
REVIEW_NULL_FILL    = 0        # agreed fill value for missing review scores
PAYMENT_NULL_FILL   = 158.71   # agreed fill value (mean from training data)
REFERENCE_DATE      = pd.Timestamp('2018-10-18')  # fixed - never datetime.now()

FEATURE_COLS = [
    'total_payment_value',
    'avg_payment_value',
    'total_installments',
    'avg_review_score',
    'review_count',
    'had_undelivered_order',
    'had_carrier_issue',
    'wrote_comment',
]

def compute_days_since_last_order(last_order_date: pd.Timestamp) -> int:
    """
    Always uses fixed REFERENCE_DATE.
    Never datetime.now() - that introduces daily drift.
    """
    if isinstance(last_order_date, str):
        last_order_date = pd.to_datetime(last_order_date)
    return (REFERENCE_DATE - last_order_date).days

def fill_review_score(score):
    """
    Null review score fill - agreed value: 0.
    Means: customer placed order but left no review.
    Never use -1 - model was not trained on negative scores.
    """
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return REVIEW_NULL_FILL
    return score

def fill_payment_value(value):
    """
    Null payment value fill - agreed value: training mean.
    Never use median - training used mean.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return PAYMENT_NULL_FILL
    return value

def build_feature_vector(
    total_payment_value:   float,
    avg_payment_value,            # nullable
    total_installments:    float,
    avg_review_score,             # nullable
    review_count:          float,
    had_undelivered_order: int,
    had_carrier_issue:     int,
    wrote_comment:         int,
    last_order_date:       str,
) -> np.ndarray:
    """
    Single entry point for feature computation.
    Identical logic in training and serving - no divergence possible.
    """
    return np.array([[
        float(total_payment_value),
        float(fill_payment_value(avg_payment_value)),
        float(total_installments),
        float(fill_review_score(avg_review_score)),
        float(review_count),
        int(had_undelivered_order),
        int(had_carrier_issue),
        int(wrote_comment),
    ]])