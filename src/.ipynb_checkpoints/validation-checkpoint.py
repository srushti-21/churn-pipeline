import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

LOG_PATH = r"D:\projects\churn-pipeline\data\outputs\run_log.json"

def load_run_log() -> list:
    """Load existing run log or return empty list."""
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, 'r') as f:
            return json.load(f)
    return []

def save_run_log(log: list):
    """Save run log to disk."""
    with open(LOG_PATH, 'w') as f:
        json.dump(log, f, indent=2)

def get_last_churn_rate() -> float | None:
    """Get churn rate from the most recent successful run."""
    log = load_run_log()
    successful = [r for r in log if r.get('status') == 'success']
    if not successful:
        return None
    return successful[-1].get('predicted_churn_rate')

def validate_output(
    scored_df:        pd.DataFrame,
    churn_rate_shift_threshold: float = 0.10
) -> dict:
    """
    Output validation gate.
    Blocks write if predicted churn rate shifts >threshold from last run.
    Returns validation result dict.
    """
    current_churn_rate = scored_df['churn_predicted'].mean()
    last_churn_rate    = get_last_churn_rate()

    result = {
        'passed':              True,
        'current_churn_rate':  round(float(current_churn_rate), 4),
        'last_churn_rate':     last_churn_rate,
        'shift':               None,
        'reason':              None,
    }

    # First run — no baseline to compare against
    if last_churn_rate is None:
        result['reason'] = "First run — no baseline churn rate"
        return result

    shift = abs(current_churn_rate - last_churn_rate)
    result['shift'] = round(float(shift), 4)

    if shift > churn_rate_shift_threshold:
        result['passed'] = False
        result['reason'] = (
            f"Churn rate shifted {shift:.2%} "
            f"(threshold: {churn_rate_shift_threshold:.2%}) — "
            f"last: {last_churn_rate:.2%}, current: {current_churn_rate:.2%}"
        )
    else:
        result['reason'] = (
            f"Churn rate stable — "
            f"shift: {shift:.2%} within threshold {churn_rate_shift_threshold:.2%}"
        )

    return result

def log_run(
    status:        str,
    row_count:     int,
    churn_rate:    float,
    model_version: str,
    auc:           float | None = None,
    alerts:        list         = [],
    error:         str | None   = None,
):
    """Append a run record to the run log."""
    log = load_run_log()
    record = {
        'run_at':               datetime.now().isoformat(),
        'status':               status,
        'model_version':        model_version,
        'row_count':            row_count,
        'predicted_churn_rate': round(float(churn_rate), 4) if churn_rate else None,
        'auc':                  round(float(auc), 4) if auc else None,
        'alerts':               alerts,
        'error':                error,
    }
    log.append(record)
    save_run_log(log)
    return record