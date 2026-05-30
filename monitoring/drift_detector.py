"""
drift_detector.py · Data drift detection for ChurnGuard.

Compares the feature distribution the model was TRAINED on (reference)
against RECENT incoming data (current). When a feature's distribution
shifts too far, the model's assumptions no longer hold and it should
be retrained.

We use PSI (Population Stability Index), the industry-standard metric:
it bins each feature and measures how much probability mass moved
between bins.

PSI interpretation (the standard banking/ML convention):
    PSI < 0.10           no significant shift        → fine
    0.10 <= PSI < 0.20   moderate shift              → warn
    PSI >= 0.20          significant shift            → critical, retrain

USAGE:
    python monitoring/drift_detector.py
        Compare last 7 days vs the training reference, write alerts.

    python monitoring/drift_detector.py --current-days 14
        Use a 14-day current window.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from db import get_engine  # noqa: E402

app = typer.Typer(add_completion=False)

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
# Snapshot of the training distribution, written at train time.
REFERENCE_PATH = ARTIFACT_DIR / "reference_distribution.json"

# Numeric features we monitor for drift. Categorical/boolean drift is
# less common and handled separately if needed.
MONITORED_FEATURES = [
    "monthly_charges", "logins", "support_tickets", "gb_used",
]

WARN_THRESHOLD = 0.10
CRITICAL_THRESHOLD = 0.20


# ─────────────────────────────────────────────────────────────
# PSI computation
# ─────────────────────────────────────────────────────────────
def compute_psi(reference: np.ndarray, current: np.ndarray,
                bins: int = 10) -> float:
    """Population Stability Index between two 1-D distributions.

    We bin using the REFERENCE quantiles (so bins are fixed at the
    moment of training), then compare the fraction of `current` data
    falling in each bin to the reference fractions.
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Quantile-based bin edges from the reference distribution
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.quantile(reference, quantiles)
    edges = np.unique(edges)  # collapse duplicate edges (low-variance features)
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf  # catch out-of-range values

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # Convert to proportions; add a tiny epsilon to avoid log(0) / div-by-0
    eps = 1e-6
    ref_pct = ref_counts / ref_counts.sum() + eps
    cur_pct = cur_counts / cur_counts.sum() + eps

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def classify(psi: float) -> str | None:
    """Map a PSI score to an alert status, or None if no alert."""
    if psi >= CRITICAL_THRESHOLD:
        return "critical"
    if psi >= WARN_THRESHOLD:
        return "warn"
    return None


# ─────────────────────────────────────────────────────────────
# Reference snapshot — call this once at training time
# ─────────────────────────────────────────────────────────────
def save_reference(engine):
    """Snapshot the current activity distribution as the reference.

    Run this whenever you (re)train, so 'reference' always reflects
    what the live model was trained on.
    """
    df = _load_activity(engine, days=None)  # all history
    reference = {f: df[f].dropna().tolist() for f in MONITORED_FEATURES}
    REFERENCE_PATH.write_text(json.dumps(reference))
    logger.success(f"Saved reference distribution ({len(df):,} rows) to {REFERENCE_PATH}")


def _load_activity(engine, days: int | None) -> pd.DataFrame:
    where = ""
    if days is not None:
        where = f"WHERE activity_date >= CURRENT_DATE - INTERVAL '{int(days)} days'"
    query = text(f"""
        SELECT monthly_charges, logins, support_tickets, gb_used
        FROM daily_activity {where}
    """)
    return pd.read_sql(query, engine)


# ─────────────────────────────────────────────────────────────
# Main drift check
# ─────────────────────────────────────────────────────────────
@app.command()
def detect(current_days: int = 7):
    """Compare recent data to the reference and write drift alerts."""
    engine = get_engine()

    if not REFERENCE_PATH.exists():
        logger.error(
            "No reference distribution found. Run with the "
            "`snapshot` command after training first."
        )
        raise typer.Exit(1)

    reference = json.loads(REFERENCE_PATH.read_text())
    current = _load_activity(engine, days=current_days)
    if current.empty:
        logger.error(f"No activity in the last {current_days} days.")
        raise typer.Exit(1)

    logger.info(f"Comparing last {current_days} days ({len(current):,} rows) "
                f"to training reference")

    alerts = []
    for feature in MONITORED_FEATURES:
        ref_arr = np.array(reference[feature], dtype=float)
        cur_arr = current[feature].to_numpy(dtype=float)
        psi = compute_psi(ref_arr, cur_arr)
        status = classify(psi)

        symbol = {"critical": "🔴", "warn": "🟠", None: "🟢"}[status]
        logger.info(f"  {symbol} {feature:18s} PSI = {psi:.4f}")

        if status:
            alerts.append({
                "feature_name": feature,
                "psi_score": round(psi, 4),
                "threshold": CRITICAL_THRESHOLD,
                "status": status,
            })

    _write_alerts(engine, alerts)

    if any(a["status"] == "critical" for a in alerts):
        logger.warning("CRITICAL drift detected — retraining recommended.")
        # Exit code 2 lets CI/CD detect 'drift → trigger retrain'
        raise typer.Exit(2)
    elif alerts:
        logger.info("Moderate drift detected — monitoring.")
    else:
        logger.success("No significant drift. Model is stable.")


@app.command()
def snapshot():
    """Save the current data distribution as the training reference."""
    save_reference(get_engine())


def _write_alerts(engine, alerts):
    if not alerts:
        return
    stmt = text("""
        INSERT INTO drift_alerts
          (feature_name, psi_score, threshold, status)
        VALUES (:feature_name, :psi_score, :threshold, :status)
    """)
    with engine.begin() as conn:
        conn.execute(stmt, alerts)
    logger.info(f"Wrote {len(alerts)} drift alert(s) to the database")


if __name__ == "__main__":
    app()
