# Production Churn Pipeline

A end-to-end ML pipeline built to simulate and solve real production failures.
Not a Kaggle notebook. A system that ingests, validates, featurizes, scores,
monitors, and defends itself against the failures that kill ML in production.

**Dataset:** Olist Brazilian E-commerce (100k orders, 9 relational tables)  
**Stack:** Python, XGBoost, FastAPI, Prefect, Pandera, Evidently, MLflow  
**Status:** Complete — all 5 phases implemented

---

## Why This Project Exists

Most DS projects die in production — not because the model was bad,
but because the pipeline broke silently.

This project simulates exactly that: build a working pipeline, then
deliberately break it in every way real pipelines break. Catch every failure.
Fix it. Document what you learned.

---

## Project Structure

churn-pipeline/
├── data/
│   ├── raw/                        ← Olist CSVs (not committed)
│   └── outputs/
│       ├── churn_scores.csv        ← scored customer output
│       ├── churn_model.pkl         ← trained XGBoost model
│       └── run_log.json            ← pipeline run audit log
├── notebooks/
│   ├── 00_churn_definition_experiments.ipynb
│   ├── 01_messy_data_lab.ipynb
│   ├── 02_pipeline_failure_experiments.ipynb
│   ├── 03_training_serving_skew.ipynb
│   └── 04_drift_monitoring.ipynb
├── src/
│   ├── features.py                 ← shared feature library (train + serve)
│   ├── schema_contracts.py         ← Pandera schemas
│   ├── monitoring.py               ← PSI, drift detection
│   └── validation.py               ← output validation gates + run logging
├── api/
│   ├── main.py                     ← FastAPI scoring endpoint (fixed)
│   └── main_v0.py                  ← buggy endpoint (skew bugs preserved)
├── pipeline/
│   └── prefect_flow.py             ← orchestrated production pipeline
├── figures/
│   ├── phase0_churn_comparison.png
│   ├── phase1_mnar_analysis.png
│   ├── phase3_skew_analysis.png
│   └── phase4_drift_monitoring.png
└── tests/
└── test_features.py            ← unit tests for feature functions

---

## Phase 0 — Churn Definition Experiments

**Key question:** What does churn mean? The answer changes everything.

Defined churn 3 ways on the same dataset, trained the same XGBoost model,
compared results:

| Definition | Churn Rate | AUC | What it revealed |
|---|---|---|---|
| D1 — 90 days inactive | 90.2% | 0.56 | Too aggressive — almost everyone "churns" |
| D2 — 180 days inactive | 71.1% | 0.59 | Most actionable for retention campaigns |
| D3 — One-and-done | 96.9% | 0.93 | Measures acquisition quality, not retention |

**Leakage caught twice:**
- Round 1: `days_since_last_order` directly encoded the label → AUC 1.0
- Round 2: `avg_payment_value == total_payment_value` for one-order customers → AUC 0.9999
- Leakage through proxies is harder to catch than direct leakage

**Chosen definition for rest of project:** D2 (180-day)

---

## Phase 1 — Messy Data Lab

**Key question:** Why is data missing? The reason changes what you should do.

Full null audit across all 9 Olist tables. Classified every missing value:

| Type | Column | Finding | Action |
|---|---|---|---|
| MNAR | `order_delivered_customer_date` | Missing = never delivered → +10pp churn | Encode as flag |
| MNAR | `order_delivered_carrier_date` | Missing = never shipped → +11pp churn | Encode as flag |
| MCAR | `order_approved_at` | 0.16% of data, cancelled orders, no pattern | Ignore |
| MAR | `review_comment_message` | Depends on customer engagement | Binary flag |
| MCAR | product dimensions | 2 rows, data entry error | Impute median |

**Model comparison:**

| Model | AUC | Approach |
|---|---|---|
| A — Naive imputation | 0.5892 | Fill all nulls with mean |
| B — MNAR flags | 0.5922 | Encode missingness as signal |
| Lift | +0.0031 | Small AUC, large business impact |

**Key insight:** PSI is a global metric. Business impact is local.
The 10pp churn rate difference for undelivered orders matters for
targeting — even if it barely moves AUC.

---

## Phase 2 — Data Contract Engineering

**Key question:** Does your pipeline fail loudly or silently?

Built a working pipeline, added Pandera schema contracts, then
deliberately introduced 4 upstream failures:

| Break | Without Contract | With Contract |
|---|---|---|
| Rename `order_status` → `status` | Silent — join succeeds, column lost | Loud — SchemaError on missing column |
| 40% nulls in `payment_value` | Silent — aggregates shift <1%, looks like noise | Loud — 41,535 null violations caught |
| Date format `%Y-%m-%d` → `%d/%m/%Y` | Partially silent — day≤12 corrupts quietly | Loud — dtype mismatch caught immediately |
| Double-send duplicate rows | Silent — order counts inflated | Loud — duplicate order_id check fires |

**The date format break is the most dangerous:**
Partially silent failures are worse than fully silent ones.
Some rows corrupt quietly. Others raise errors. You fix the error,
think you're done, ship corrupted features.

---

## Phase 3 — Training-Serving Skew Lab

**Key question:** Are training and serving computing features the same way?

Built a FastAPI scoring endpoint with 3 intentional skew bugs:

| Bug | Training | Serving | Impact |
|---|---|---|---|
| review null fill | `0` | `-1` | Out of distribution — model never saw -1 |
| `days_since_last_order` | Fixed ref: `2018-10-18` | `datetime.now()` | +2,750 days per customer, grows daily |
| payment null fill | `mean = 158.71` | `median = 120.0` | 25% underestimate for high-value customers |

**Mean prediction drift before fix: 0.0617**  
**Mean prediction drift after fix: 0.0000**

**Fix:** `src/features.py` — shared feature library.
Single entry point for all feature computation.
Both training and serving import from it.
Skew becomes structurally impossible.

To run the API:
```bash
uvicorn api.main:app --reload --port 8000
```

---

## Phase 4 — Drift Detection & Monitoring

**Key question:** Is your model still valid in production?

Temporal split: trained on 2016–2017, monitored on 2018.

**AUC degradation timeline:**

| Period | AUC | Status |
|---|---|---|
| Train era validation | 0.5797 | Baseline |
| Week 1 — Jan 2018 | 0.8831 | Healthy |
| Week 2 — May 2018 | 0.4983 | Below random — alert fired |
| After retraining | 0.5887 | Recovered +0.1023 |

**PSI showed all 8 features stable (PSI < 0.1) while AUC collapsed below 0.5.**

This is pure concept drift — inputs didn't change, relationships did:

| Feature | Train correlation | Monitor correlation | Delta |
|---|---|---|---|
| `avg_review_score` | -0.0004 | -0.1195 | -0.119 ⚠ |
| `avg_payment_value` | +0.0108 | -0.0178 | -0.029 |

**Rule derived:** PSI monitors input distributions. AUC monitors model validity.
You need both. PSI can be green while your model is actively inverting predictions.

---

## Phase 5 — Productionizing

**Key question:** Can this run unattended, every day, and defend itself?

Orchestrated with Prefect: