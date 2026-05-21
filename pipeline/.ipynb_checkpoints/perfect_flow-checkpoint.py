import sys
import os
sys.path.append(r"D:\projects\churn-pipeline\src")

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime, time
from prefect import flow, task, get_run_logger
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from schema_contracts import validate_orders, validate_payments, validate_features
from features       import build_feature_vector, FEATURE_COLS, REFERENCE_DATE
from monitoring     import run_monitoring_report, compute_psi, PSI_THRESHOLD
from validation     import validate_output, log_run

# ── Config ────────────────────────────────────────────────────
DATA_PATH   = r"D:\projects\churn-pipeline\data\raw"
OUTPUT_PATH = r"D:\projects\churn-pipeline\data\outputs"
MODEL_PATH  = r"D:\projects\churn-pipeline\data\outputs\churn_model.pkl"
DEADMAN_HOUR = 3   # alert if pipeline hasn't completed by 3AM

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
    logger = get_run_logger()
    logger.info("Starting ingest...")

    orders      = pd.read_csv(f"{DATA_PATH}\\olist_orders_dataset.csv")
    payments    = pd.read_csv(f"{DATA_PATH}\\olist_order_payments_dataset.csv")
    customers   = pd.read_csv(f"{DATA_PATH}\\olist_customers_dataset.csv")
    reviews     = pd.read_csv(f"{DATA_PATH}\\olist_order_reviews_dataset.csv")

    date_cols = [
        'order_purchase_timestamp', 'order_approved_at',
        'order_delivered_carrier_date', 'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]
    for col in date_cols:
        orders[col] = pd.to_datetime(orders[col])

    logger.info(f"Ingested {len(orders)} orders, {len(payments)} payments")
    return {
        'orders':    orders,
        'payments':  payments,
        'customers': customers,
        'reviews':   reviews,
    }

@task(name="validate_inputs", retries=1, retry_delay_seconds=10)
def validate_inputs(data: dict) -> dict:
    logger = get_run_logger()
    logger.info("Validating input schemas...")

    import pandera as pa
    errors = []

    try:
        validate_orders(data['orders'])
        logger.info("✓ Orders schema passed")
    except pa.errors.SchemaErrors as e:
        errors.append(f"Orders schema failed: {len(e.failure_cases)} violations")
        logger.error(errors[-1])

    try:
        validate_payments(data['payments'])
        logger.info("✓ Payments schema passed")
    except pa.errors.SchemaErrors as e:
        errors.append(f"Payments schema failed: {len(e.failure_cases)} violations")
        logger.error(errors[-1])

    if errors:
        raise ValueError(f"Schema validation failed: {errors}")

    logger.info("All input schemas passed")
    return data

@task(name="featurize", retries=1, retry_delay_seconds=10)
def featurize(data: dict) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info("Building features...")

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
        .merge(orders_with_cid[['order_id','customer_unique_id']], on='order_id', how='left')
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
        .merge(orders_with_cid[['order_id','customer_unique_id']], on='order_id', how='left')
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

    logger.info(f"Feature table built: {features.shape}")
    return features

@task(name="score", retries=1, retry_delay_seconds=10)
def score(features: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info("Scoring customers...")

    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    df_model = features[FEATURE_COLS_PIPELINE].dropna()
    proba    = model.predict_proba(df_model)[:,1]
    pred     = model.predict(df_model)

    scored                     = features.loc[df_model.index].copy()
    scored['churn_probability'] = proba
    scored['churn_predicted']   = pred
    scored['scored_at']         = datetime.now().isoformat()
    scored['model_version']     = 'v1.0'

    logger.info(f"Scored {len(scored)} customers")
    logger.info(f"Predicted churn rate: {scored['churn_predicted'].mean():.2%}")
    return scored

@task(name="validate_output_gate")
def validate_output_gate(scored: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    logger.info("Running output validation gate...")

    result = validate_output(scored)

    if result['passed']:
        logger.info(f"✓ Output gate passed: {result['reason']}")
    else:
        logger.error(f"✗ Output gate FAILED: {result['reason']}")
        raise ValueError(f"Output validation failed: {result['reason']}")

    return scored

@task(name="write_output")
def write_output(scored: pd.DataFrame):
    logger = get_run_logger()
    logger.info("Writing output...")

    output = scored[[
        'customer_unique_id', 'churn_d2',
        'churn_probability', 'churn_predicted',
        'scored_at', 'model_version'
    ]]
    output.to_csv(f"{OUTPUT_PATH}\\churn_scores.csv", index=False)
    logger.info(f"Written {len(output)} rows to churn_scores.csv")

@task(name="dead_mans_switch")
def dead_mans_switch():
    """
    Fires if pipeline completes after DEADMAN_HOUR.
    In production: page on-call engineer.
    Here: log a warning.
    """
    logger    = get_run_logger()
    now       = datetime.now()
    threshold = time(DEADMAN_HOUR, 0, 0)

    if now.time() > threshold:
        msg = (
            f"⚠ DEAD MAN SWITCH: Pipeline completed at {now.strftime('%H:%M:%S')} "
            f"— past {DEADMAN_HOUR}AM threshold. "
            f"Investigate why pipeline ran late."
        )
        logger.warning(msg)
        print(msg)
    else:
        logger.info(f"✓ Dead man switch: pipeline completed at {now.strftime('%H:%M:%S')} — within window")

@task(name="log_run_result")
def log_run_result(scored: pd.DataFrame, alerts: list = []):
    logger = get_run_logger()
    record = log_run(
        status        = 'success',
        row_count     = len(scored),
        churn_rate    = float(scored['churn_predicted'].mean()),
        model_version = 'v1.0',
        auc           = None,   # AUC requires labels — not always available in production
        alerts        = alerts,
    )
    logger.info(f"Run logged: {record['run_at']}")

# ── Main Flow ─────────────────────────────────────────────────

@flow(name="churn-pipeline", log_prints=True)
def churn_pipeline():
    logger = get_run_logger()
    logger.info("="*50)
    logger.info("CHURN PIPELINE STARTING")
    l