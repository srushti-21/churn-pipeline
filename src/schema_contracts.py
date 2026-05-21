import pandera as pa
from pandera import Column, DataFrameSchema, Check

# ── Contract 1: Orders table ─────────────────────────────────
orders_schema = DataFrameSchema(
    columns={
        "order_id":                      Column(str,                  nullable=False),
        "customer_id":                   Column(str,                  nullable=False),
        "order_status":                  Column(str,                  nullable=False,
                                             checks=Check.isin([
                                                 'delivered', 'shipped', 'canceled',
                                                 'unavailable', 'invoiced', 'processing',
                                                 'created', 'approved'
                                             ])),
        "order_purchase_timestamp":      Column('datetime64[ns]',     nullable=False),
        "order_approved_at":             Column('datetime64[ns]',     nullable=True),
        "order_delivered_carrier_date":  Column('datetime64[ns]',     nullable=True),
        "order_delivered_customer_date": Column('datetime64[ns]',     nullable=True),
        "order_estimated_delivery_date": Column('datetime64[ns]',     nullable=False),
    },
    strict=False
)


# ── Contract 2: Payments table ───────────────────────────────
payments_schema = DataFrameSchema(
    columns={
        "order_id":             Column(str,   nullable=False),
        "payment_sequential":   Column(int,   nullable=False),
        "payment_type":         Column(str,   nullable=False),
        "payment_installments": Column(int,   nullable=False),
        "payment_value":        Column(float, nullable=False,
                                    checks=Check.greater_than_or_equal_to(0)),
    },
    strict=False
)

# ── Contract 3: Feature table (post-featurize) ───────────────
feature_schema = DataFrameSchema(
    columns={
        "customer_unique_id":   Column(str,   nullable=False),
        "total_payment_value":  Column(float, nullable=False,
                                    checks=Check.greater_than_or_equal_to(0)),
        "avg_payment_value":    Column(float, nullable=False,
                                    checks=Check.greater_than_or_equal_to(0)),
        "avg_review_score":     Column(float, nullable=False,
                                    checks=[
                                        Check.greater_than_or_equal_to(0),
                                        Check.less_than_or_equal_to(5)
                                    ]),
        "had_undelivered_order":Column(int,   nullable=False,
                                    checks=Check.isin([0, 1])),
        "had_carrier_issue":    Column(int,   nullable=False,
                                    checks=Check.isin([0, 1])),
    },
    strict=False
)

def validate_orders(df):
    """Validate orders table. Raises SchemaError on failure."""
    return orders_schema.validate(df, lazy=True)

def validate_payments(df):
    """Validate payments table. Raises SchemaError on failure."""
    return payments_schema.validate(df, lazy=True)

def validate_features(df):
    """Validate feature table. Raises SchemaError on failure."""
    return feature_schema.validate(df, lazy=True)