"""
build_features.py · Feature engineering for ChurnGuard.

Reads raw `customers` + `daily_activity`, aggregates each customer's
history into one feature row, and writes to the `features` table.

This is the bridge between raw event data and the model. It runs as a
standalone script first (tested here), then Airflow calls it in Step 9.

USAGE:
    python features/build_features.py
        Build features for ALL customers, overwrite the features table.

    python features/build_features.py --window 30
        Only use the last N days of activity for behavioral aggregates.

DESIGN NOTE — why two layers:
    1. SQL aggregation collapses the activity log into per-customer stats.
       (Done in the DB because it's millions of rows — faster there.)
    2. A scikit-learn ColumnTransformer one-hot encodes categoricals.
       We persist the FITTED transformer so training and serving apply
       the EXACT same encoding. Skipping this is the #1 cause of
       train/serve skew in real systems.
"""
import os
import sys
import joblib
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from sqlalchemy import text

# Make the shared db helper importable regardless of where we run from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from db import get_engine  # noqa: E402

app = typer.Typer(add_completion=False)

# Where we save the fitted preprocessing pipeline so serving can reuse it
ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
ENCODER_PATH = ARTIFACT_DIR / "feature_pipeline.joblib"


def fetch_raw(engine, window: int | None) -> pd.DataFrame:
    """Aggregate the activity log into one row per customer via SQL.

    The aggregation happens in Postgres because daily_activity can be
    hundreds of thousands of rows — pulling them all into pandas would
    be slow and memory-heavy.
    """
    window_clause = (
        f"AND a.activity_date >= CURRENT_DATE - INTERVAL '{int(window)} days'"
        if window else ""
    )

    query = text(f"""
        SELECT
            c.customer_id,
            c.contract_type,
            c.payment_method,
            c.has_streaming,
            c.has_support_plan,
            c.is_churned,
            -- tenure in months from signup to today
            (CURRENT_DATE - c.signup_date) / 30                AS tenure_months,
            -- behavioral aggregates from the activity log
            COALESCE(AVG(a.monthly_charges), 0)                AS avg_monthly_charges,
            COALESCE(SUM(a.support_tickets), 0)                AS total_support_tickets,
            COALESCE(AVG(a.logins), 0)                         AS avg_logins_30d,
            COALESCE(AVG(a.gb_used), 0)                        AS avg_gb_used
        FROM customers c
        LEFT JOIN daily_activity a
               ON a.customer_id = c.customer_id {window_clause}
        GROUP BY c.customer_id, c.contract_type, c.payment_method,
                 c.has_streaming, c.has_support_plan, c.is_churned, c.signup_date
    """)

    df = pd.read_sql(query, engine)
    logger.info(f"Fetched {len(df):,} aggregated customer rows")
    return df


def encode(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """One-hot encode categoricals into the exact columns the schema expects.

    When fit=True we fit and SAVE the encoder. When fit=False (serving)
    we load the saved one so encoding is identical.
    """
    from sklearn.preprocessing import OneHotEncoder

    cat_cols = ["contract_type", "payment_method"]

    if fit:
        encoder = OneHotEncoder(
            categories=[
                ["Month-to-month", "One year", "Two year"],
                ["Credit card", "Bank transfer", "Electronic check"],
            ],
            sparse_output=False,
            handle_unknown="ignore",
        )
        encoded = encoder.fit_transform(df[cat_cols])
        joblib.dump(encoder, ENCODER_PATH)
        logger.info(f"Fitted + saved encoder to {ENCODER_PATH}")
    else:
        encoder = joblib.load(ENCODER_PATH)
        encoded = encoder.transform(df[cat_cols])

    # Map encoded columns to the exact schema column names
    out = pd.DataFrame({
        "customer_id": df["customer_id"].values,
        "tenure_months": df["tenure_months"].astype(int).values,
        "avg_monthly_charges": df["avg_monthly_charges"].round(2).values,
        "total_support_tickets": df["total_support_tickets"].astype(int).values,
        "avg_logins_30d": df["avg_logins_30d"].round(2).values,
        "avg_gb_used": df["avg_gb_used"].round(2).values,
        "contract_month_to_month": encoded[:, 0].astype(bool),
        "contract_one_year": encoded[:, 1].astype(bool),
        "contract_two_year": encoded[:, 2].astype(bool),
        "payment_credit_card": encoded[:, 3].astype(bool),
        "payment_bank_transfer": encoded[:, 4].astype(bool),
        "payment_electronic": encoded[:, 5].astype(bool),
        "has_streaming": df["has_streaming"].astype(bool).values,
        "has_support_plan": df["has_support_plan"].astype(bool).values,
        "is_churned": df["is_churned"].astype(bool).values,
    })
    return out


def write_features(engine, df: pd.DataFrame):
    """Overwrite the features table with the new snapshot.

    We TRUNCATE then INSERT so the table always reflects the latest
    aggregation — no stale rows from previous runs.
    """
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE features"))

    # pandas to_sql handles the bulk insert; append since we just truncated
    df.to_sql("features", engine, if_exists="append", index=False,
              method="multi", chunksize=2000)
    logger.success(f"Wrote {len(df):,} feature rows to the features table")


@app.command()
def build(window: int = typer.Option(None, help="Limit activity to last N days")):
    """Build features for all customers and overwrite the features table."""
    engine = get_engine()

    raw = fetch_raw(engine, window)
    if raw.empty:
        logger.error("No customer data found. Run the simulator seed first.")
        raise typer.Exit(1)

    # Guard against nulls before encoding — they'd break the model later
    null_counts = raw.isnull().sum()
    if null_counts.any():
        logger.warning(f"Nulls found, filling with 0:\n{null_counts[null_counts > 0]}")
        raw = raw.fillna(0)

    features = encode(raw, fit=True)
    write_features(engine, features)

    # Report a quick summary so the user can sanity-check
    churn_rate = features["is_churned"].mean()
    logger.info(
        f"Feature summary: {len(features):,} rows, "
        f"{features.shape[1] - 1} feature columns, "
        f"churn rate {churn_rate:.1%}"
    )


if __name__ == "__main__":
    app()
