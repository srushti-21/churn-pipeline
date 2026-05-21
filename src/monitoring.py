import numpy as np
import pandas as pd
from datetime import datetime

PSI_THRESHOLD = 0.2
AUC_THRESHOLD = 0.55   # alert if AUC drops below this

def compute_psi(expected, actual, bins=10):
    breakpoints       = np.linspace(0, 100, bins + 1)
    expected_percents = np.histogram(
        expected,
        bins=np.percentile(expected, breakpoints)
    )[0] / len(expected)
    actual_percents   = np.histogram(
        actual,
        bins=np.percentile(expected, breakpoints)
    )[0] / len(actual)

    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents   = np.where(actual_percents   == 0, 0.0001, actual_percents)

    return np.sum(
        (actual_percents - expected_percents) *
        np.log(actual_percents / expected_percents)
    )

def run_monitoring_report(
    train_features:   pd.DataFrame,
    monitor_features: pd.DataFrame,
    feature_cols:     list,
    model,
    y_monitor:        pd.Series,
    week_label:       str = "current"
) -> dict:
    """
    Weekly monitoring loop.
    Computes PSI for every feature + model AUC.
    Fires alerts if thresholds breached.
    Returns full report dict.
    """
    report = {
        'week':       week_label,
        'run_at':     datetime.now().isoformat(),
        'psi':        {},
        'alerts':     [],
        'auc':        None,
        'retrain':    False,
    }

    # ── PSI check ────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"MONITORING REPORT — {week_label}")
    print(f"{'='*55}")
    print(f"{'Feature':<28} {'PSI':>8}  {'Status'}")
    print(f"{'-'*55}")

    for col in feature_cols:
        psi = compute_psi(
            train_features[col].dropna().values,
            monitor_features[col].dropna().values
        )
        report['psi'][col] = round(psi, 4)

        if psi >= PSI_THRESHOLD:
            status = "✗ DRIFT  ← ALERT"
            report['alerts'].append(f"PSI alert: {col} = {psi:.4f}")
        elif psi >= 0.1:
            status = "⚠ Monitor"
        else:
            status = "✓ Stable"

        print(f"  {col:<26} {psi:>8.4f}  {status}")

    # ── AUC check ────────────────────────────────────────────
    X_monitor = monitor_features[feature_cols].dropna()
    y_aligned = y_monitor.loc[X_monitor.index]

    if len(y_aligned.unique()) < 2:
        print(f"\n  Model AUC: NOT COMPUTABLE ← only one class in slice")
        print(f"  ⚠ Check data slice — possible all-churn or all-retained window")
        report['alerts'].append("AUC not computable: single class in monitor slice")
        report['auc'] = None
    else:
        from sklearn.metrics import roc_auc_score
        auc = round(float(roc_auc_score(
            y_aligned,
            model.predict_proba(X_monitor)[:,1]
        )), 4)
        report['auc'] = auc

        print(f"\n  Model AUC on monitor data: {auc:.4f}", end="  ")
        if auc < AUC_THRESHOLD:
            print(f"✗ BELOW THRESHOLD ({AUC_THRESHOLD}) ← ALERT")
            report['alerts'].append(f"AUC alert: {auc:.4f} < threshold {AUC_THRESHOLD}")
            report['retrain'] = True
        else:
            print(f"✓ Above threshold ({AUC_THRESHOLD})")

    # ── Alert summary ─────────────────────────────────────────
    print(f"\n  Alerts fired: {len(report['alerts'])}")
    for alert in report['alerts']:
        print(f"    ⚠ {alert}")

    if report['retrain']:
        print(f"\n  *** RETRAIN RECOMMENDED ***")
    else:
        print(f"\n  Pipeline healthy. Next check scheduled.")

    return report