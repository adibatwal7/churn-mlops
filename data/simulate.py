"""
simulate.py · Synthetic data generator for ChurnGuard.

Generates customers and their daily activity. Churn is NOT random:
it follows a risk formula so the downstream model has real signal to learn.

USAGE:
    python data/simulate.py seed --customers 10000 --days 90
        Create N customers and backfill `days` of daily activity.

    python data/simulate.py tick
        Append ONE new day of activity (used by Airflow on a schedule).

    python data/simulate.py drift --feature monthly_charges --shift 1.4
        Append one day but artificially inflate a feature (to test drift).
"""
import os
import random
from datetime import date, timedelta

import numpy as np
import typer
from faker import Faker
from loguru import logger
from sqlalchemy import text

from db import get_engine

app = typer.Typer(add_completion=False)
fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = ["Credit card", "Bank transfer", "Electronic check"]


# ─────────────────────────────────────────────────────────────
# CHURN RISK FORMULA
# This is the heart of the simulator. We compute a churn PROBABILITY
# from a customer's profile + behavior, then sample the outcome.
# A real model will later learn to recover this relationship.
# ─────────────────────────────────────────────────────────────
def churn_probability(
    contract_type: str,
    avg_logins: float,
    support_tickets: int,
    tenure_months: int,
    monthly_charges: float,
    has_support_plan: bool,
) -> float:
    """Return a churn probability in [0, 1] from behavioral signals.

    Uses a steep sigmoid so behavior strongly determines the outcome,
    giving a learnable signal (AUC ~0.85) while keeping ~25% churn.
    """
    z = -2.0  # intercept

    z += {"Month-to-month": 2.2, "One year": 0.2, "Two year": -1.2}[contract_type]

    if avg_logins < 3:
        z += 2.5
    elif avg_logins < 8:
        z += 0.8

    z += min(support_tickets * 0.25, 1.8)

    if tenure_months < 3:
        z += 1.2
    elif tenure_months > 24:
        z -= 1.2

    if monthly_charges > 90:
        z += 0.9

    if has_support_plan:
        z -= 0.7

    prob = 1.0 / (1.0 + np.exp(-z))
    return float(np.clip(prob, 0.01, 0.98))


def make_customer(signup: date) -> dict:
    """Generate one customer profile."""
    contract = random.choices(CONTRACT_TYPES, weights=[0.55, 0.25, 0.20])[0]
    return {
        "customer_id": "USR-" + str(fake.unique.random_number(digits=6, fix_len=True)),
        "signup_date": signup,
        "contract_type": contract,
        "payment_method": random.choice(PAYMENT_METHODS),
        "has_streaming": random.random() < 0.45,
        "has_support_plan": random.random() < 0.30,
    }


def daily_behavior(customer: dict, drift_feature: str | None = None,
                   drift_shift: float = 1.0) -> dict:
    """Generate one day of activity for a customer.

    `drift_feature`/`drift_shift` let us artificially skew a feature
    later to test the drift detector (Step 10).
    """
    base_charges = {
        "Month-to-month": 75, "One year": 65, "Two year": 58
    }[customer["contract_type"]]

    charges = max(20, np.random.normal(base_charges, 15))
    logins = max(0, int(np.random.poisson(7)))
    tickets = int(np.random.poisson(0.3))
    gb = max(0, np.random.normal(40, 20))

    # Apply artificial drift if requested
    if drift_feature == "monthly_charges":
        charges *= drift_shift
    elif drift_feature == "logins":
        logins = int(logins * drift_shift)

    return {
        "logins": logins,
        "support_tickets": tickets,
        "monthly_charges": round(charges, 2),
        "gb_used": round(gb, 2),
    }


@app.command()
def seed(customers: int = 10000, days: int = 90):
    """Create customers and backfill `days` of daily activity."""
    engine = get_engine()
    today = date.today()
    start = today - timedelta(days=days)

    logger.info(f"Generating {customers} customers over {days} days...")

    cust_rows = []
    activity_rows = []

    for _ in range(customers):
        # Signup somewhere in the last 3 years
        signup = today - timedelta(days=random.randint(30, 1095))
        cust = make_customer(signup)

        # Track aggregate behavior to decide churn at the end
        tot_logins, tot_tickets, tot_charges, n_days = 0, 0, 0.0, 0

        # Only generate activity from max(signup, window_start)
        first_active = max(signup, start)
        cur = first_active
        while cur <= today:
            beh = daily_behavior(cust)
            activity_rows.append({
                "customer_id": cust["customer_id"],
                "activity_date": cur,
                **beh,
            })
            tot_logins += beh["logins"]
            tot_tickets += beh["support_tickets"]
            tot_charges += beh["monthly_charges"]
            n_days += 1
            cur += timedelta(days=1)

        # Decide churn from averaged behavior
        avg_logins = tot_logins / max(n_days, 1)
        avg_charges = tot_charges / max(n_days, 1)
        tenure_months = (today - signup).days // 30
        p = churn_probability(
            cust["contract_type"], avg_logins, tot_tickets,
            tenure_months, avg_charges, cust["has_support_plan"],
        )
        churned = random.random() < p
        cust["is_churned"] = churned
        cust["churn_date"] = (
            today - timedelta(days=random.randint(0, 30)) if churned else None
        )
        cust_rows.append(cust)

    # Bulk insert
    _insert_customers(engine, cust_rows)
    _insert_activity(engine, activity_rows)

    churn_rate = sum(c["is_churned"] for c in cust_rows) / len(cust_rows)
    logger.success(
        f"Seeded {len(cust_rows)} customers, "
        f"{len(activity_rows):,} activity rows. "
        f"Churn rate: {churn_rate:.1%}"
    )


@app.command()
def tick(drift_feature: str = typer.Option(None), drift_shift: float = 1.0):
    """Append ONE new day of activity for all active customers."""
    engine = get_engine()
    today = date.today()

    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT customer_id, contract_type, has_support_plan "
            "FROM customers WHERE is_churned = FALSE"
        ))
        customers = [dict(r._mapping) for r in result]

    activity_rows = []
    for cust in customers:
        beh = daily_behavior(cust, drift_feature, drift_shift)
        activity_rows.append({
            "customer_id": cust["customer_id"],
            "activity_date": today,
            **beh,
        })

    _insert_activity(engine, activity_rows)
    label = f" (drift: {drift_feature} x{drift_shift})" if drift_feature else ""
    logger.success(f"Appended {len(activity_rows)} activity rows for {today}{label}")


@app.command()
def drift(feature: str = "monthly_charges", shift: float = 1.4):
    """Convenience wrapper: append one day with an artificial drift."""
    tick(drift_feature=feature, drift_shift=shift)


# ─────────────────────────────────────────────────────────────
# Insert helpers — use ON CONFLICT to stay idempotent
# ─────────────────────────────────────────────────────────────
def _insert_customers(engine, rows):
    stmt = text("""
        INSERT INTO customers
          (customer_id, signup_date, contract_type, payment_method,
           has_streaming, has_support_plan, is_churned, churn_date)
        VALUES
          (:customer_id, :signup_date, :contract_type, :payment_method,
           :has_streaming, :has_support_plan, :is_churned, :churn_date)
        ON CONFLICT (customer_id) DO NOTHING
    """)
    with engine.begin() as conn:
        conn.execute(stmt, rows)


def _insert_activity(engine, rows):
    stmt = text("""
        INSERT INTO daily_activity
          (customer_id, activity_date, logins, support_tickets,
           monthly_charges, gb_used)
        VALUES
          (:customer_id, :activity_date, :logins, :support_tickets,
           :monthly_charges, :gb_used)
        ON CONFLICT (customer_id, activity_date) DO NOTHING
    """)
    # Insert in batches to avoid huge single statements
    BATCH = 5000
    with engine.begin() as conn:
        for i in range(0, len(rows), BATCH):
            conn.execute(stmt, rows[i:i + BATCH])


if __name__ == "__main__":
    app()
