"""
Ingest        → 99,441 orders loaded
Validate      → 2 schema contracts checked, 0 violations
Featurize     → 96,096 customer feature rows built
Score         → 96,096 predictions generated
Output Gate   → churn rate shift checked against last run
Write         → churn_scores.csv written
Dead Man      → completion time checked against 3AM threshold
Log           → run record appended to run_log.json
"""

import sys
import os
sys.path.append(r"D:\projects\churn-pipeline\src")

import pandas as pd
import numpy as np
import pickle
import json
import traceback
from datetime import datetime, time
from prefect import flow, task

from schema_contracts import validate_orders, validate_payments
from features         import REFERENCE_DATE
from validation       import validate_output, log_run

# ── Config ────────────────────────────────────────────────────
DATA_PATH    = r"D:\projects\churn-pipeline\data\raw"
OUTPUT_PATH  = r"D:\projects\churn-pipeline\data\outputs"
MODEL_PATH   = r"D:\projects\churn-pipeline\data\outputs\churn_model.pkl"
DEADMAN_HOUR = 3

FEATURE_COLS_PIPELINE = [
    'total_payment_value',
    'avg_payment_value',
    'total_installments',
    'avg_review_score',
    'review_count',
    'had_undelivered_order',
    'had_carrier_issue',
    'wrote_comment',
]

# ── Tasks ─────────────────────────────────────────────────────

@task(name="ingest", retries=2, retry_delay_seconds=30)
def ingest() -> dict:
    print("[INGEST] Loading raw data...")

    orders    = pd.read_csv(f"{DATA_PATH}\\olist_orders_dataset.csv")
    payments  = pd.read_csv(f"{DATA_PATH}\\olist_order_payments_dataset.csv")
    customers = pd.read_csv(f"{DATA_PATH}\\olist_customers_dataset.csv")
    reviews   = pd.read_csv(f"{DATA_PATH}\\olist_order_reviews_dataset.csv")

    for col in [
        'order_purchase_timestamp', 'order_approved_at',
        'order_delivered_carrier_date', 'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]:
        orders[col] = pd.to_datetime(orders[col])

    print(f"[INGEST] ✓ orders={len(orders)} payments={len(payments)} reviews={len(reviews)}")
    return {
        'orders':    orders,
        'payments':  payments,
        'customers': customers,
        'reviews':   reviews,
    }


@task(name="validate_inputs", retries=1, retry_delay_seconds=10)
def validate_inputs(data: dict) -> dict:
    import pandera as pa
    print("[VALIDATE] Checking input schemas...")
    errors = []

    try:
        validate_orders(data['orders'])
        print("[VALIDATE] ✓ Orders schema passed")
    except pa.errors.SchemaErrors as e:
        errors.append(f"Orders schema: {len(e.failure_cases)} violations")
        print(f"[VALIDATE] ✗ {errors[-1]}")

    try:
        validate_payments(data['payments'])
        print("[VALIDATE] ✓ Payments schema passed")
    except pa.errors.SchemaErrors as e:
        errors.append(f"Payments schema: {len(e.failure_cases)} violations")
        print(f"[VALIDATE] ✗ {errors[-1]}")

    if errors:
        raise ValueError(f"Schema validation failed: {errors}")

    print("[VALIDATE] ✓ All schemas passed")
    return data


@task(name="featurize", retries=1, retry_delay_seconds=10)
def featurize(data: dict) -> pd.DataFrame:
    print("[FEATURIZE] Building features...")

    orders    = data['orders']
    payments  = data['payments']
    customers = data['customers']
    reviews   = data['reviews']

    orders_with_cid = orders.merge(
        customers[['customer_id', 'customer_unique_id']],
        on='customer_id', how='left'
    )

    customer_base = (
        orders_with_cid
        .groupby('customer_unique_id')
        .agg(
            total_orders          = ('order_id', 'count'),
            last_order_date       = ('order_purchase_timestamp', 'max'),
            had_undelivered_order = ('order_delivered_customer_date', lambda x: int(x.isnull().any())),
            had_carrier_issue     = ('order_delivered_carrier_date',  lambda x: int(x.isnull().any())),
        )
        .reset_index()
    )

    customer_base['days_since_last_order'] = (
        REFERENCE_DATE - customer_base['last_order_date']
    ).dt.days
    customer_base['churn_d2'] = (
        customer_base['days_since_last_order'] > 180
    ).astype(int)

    payment_agg = (
        payments
        .merge(orders_with_cid[['order_id', 'customer_unique_id']], on='order_id', how='left')
        .groupby('customer_unique_id')
        .agg(
            total_payment_value = ('payment_value', 'sum'),
            avg_payment_value   = ('payment_value', 'mean'),
            total_installments  = ('payment_installments', 'sum'),
        )
        .reset_index()
    )

    review_agg = (
        reviews
        .merge(orders_with_cid[['order_id', 'customer_unique_id']], on='order_id', how='left')
        .groupby('customer_unique_id')
        .agg(
            avg_review_score = ('review_score', 'mean'),
            review_count     = ('review_score', 'count'),
            wrote_comment    = ('review_comment_message', lambda x: int(x.notna().any())),
        )
        .reset_index()
    )

    features = (
        customer_base
        .merge(payment_agg, on='customer_unique_id', how='left')
        .merge(review_agg,  on='customer_unique_id', how='left')
    )

    features['avg_review_score']    = features['avg_review_score'].fillna(0)
    features['review_count']        = features['review_count'].fillna(0)
    features['wrote_comment']       = features['wrote_comment'].fillna(0)
    features['avg_payment_value']   = features['avg_payment_value'].fillna(features['avg_payment_value'].mean())
    features['total_payment_value'] = features['total_payment_value'].fillna(features['total_payment_value'].mean())
    features['total_installments']  = features['total_installments'].fillna(0)

    print(f"[FEATURIZE] ✓ Feature table: {features.shape}")
    return features


@task(name="score", retries=1, retry_delay_seconds=10)
def score(features: pd.DataFrame) -> pd.DataFrame:
    print("[SCORE] Scoring customers...")

    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    df_model                     = features[FEATURE_COLS_PIPELINE].dropna()
    scored                       = features.loc[df_model.index].copy()
    scored['churn_probability']  = model.predict_proba(df_model)[:, 1]
    scored['churn_predicted']    = model.predict(df_model)
    scored['scored_at']          = datetime.now().isoformat()
    scored['model_version']      = 'v1.0'

    print(f"[SCORE] ✓ Scored {len(scored)} customers")
    print(f"[SCORE]   Predicted churn rate: {scored['churn_predicted'].mean():.2%}")
    return scored


@task(name="validate_output_gate")
def validate_output_gate(scored: pd.DataFrame) -> pd.DataFrame:
    print("[OUTPUT GATE] Running output validation...")
    result = validate_output(scored)

    if result['passed']:
        print(f"[OUTPUT GATE] ✓ {result['reason']}")
    else:
        print(f"[OUTPUT GATE] ✗ BLOCKED: {result['reason']}")
        raise ValueError(f"Output validation failed: {result['reason']}")

    return scored


@task(name="write_output")
def write_output(scored: pd.DataFrame):
    print("[WRITE] Writing scored output...")

    output = scored[[
        'customer_unique_id', 'churn_d2',
        'churn_probability', 'churn_predicted',
        'scored_at', 'model_version'
    ]]
    output.to_csv(f"{OUTPUT_PATH}\\churn_scores.csv", index=False)
    print(f"[WRITE] ✓ {len(output)} rows → data/outputs/churn_scores.csv")


@task(name="dead_mans_switch")
def dead_mans_switch():
    now = datetime.now()
    if now.time() > time(DEADMAN_HOUR, 0, 0):
        print(
            f"⚠ DEAD MAN SWITCH: Pipeline completed at "
            f"{now.strftime('%H:%M:%S')} — past {DEADMAN_HOUR}AM threshold. "
            f"Investigate why pipeline ran late."
        )
    else:
        print(f"[DEADMAN] ✓ Completed at {now.strftime('%H:%M:%S')} — within window")


@task(name="log_run_result")
def log_run_result(scored: pd.DataFrame):
    record = log_run(
        status        = 'success',
        row_count     = len(scored),
        churn_rate    = float(scored['churn_predicted'].mean()),
        model_version = 'v1.0',
    )
    print(f"[LOG] ✓ Run logged at {record['run_at']}")


# ── Main Flow ─────────────────────────────────────────────────

@flow(name="churn-pipeline", log_prints=True)
def churn_pipeline():
    print("=" * 50)
    print("CHURN PIPELINE STARTING")
    print(f"Run at: {datetime.now().isoformat()}")
    print("=" * 50)

    data     = ingest()
    data     = validate_inputs(data)
    features = featurize(data)
    scored   = score(features)
    scored   = validate_output_gate(scored)
    write_output(scored)
    dead_mans_switch()
    log_run_result(scored)

    print("=" * 50)
    print("CHURN PIPELINE COMPLETE")
    print("=" * 50)
    return scored


if __name__ == "__main__":
    try:
        result = churn_pipeline()
        print(f"\n✓ Success: {len(result)} rows scored")
        print(f"  Churn rate:  {result['churn_predicted'].mean():.2%}")
        print(f"  Output:      data/outputs/churn_scores.csv")
        print(f"  Run log:     data/outputs/run_log.json")
    except Exception as e:
        print(f"\n✗ Pipeline FAILED:")
        traceback.print_exc()