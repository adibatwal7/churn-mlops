"""
churn_pipeline.py · The orchestration DAG for ChurnGuard.

Chains the whole pipeline into one scheduled run:

    tick (new data) → build_features → train → evaluate → drift_check

Each task just runs a CLI command you already tested by hand, so the
DAG is pure wiring — no new logic to debug. If the model improves it
gets promoted automatically; if data drifts, the drift task flags it.

WHY BashOperator (not PythonOperator):
    Your scripts already work as CLI commands. Calling them via bash
    means the DAG runs the EXACT same commands you ran manually, so
    there's no behavioral difference between manual and automated runs.
    It also keeps each task isolated in its own process — if training
    crashes, it can't corrupt the Airflow scheduler.

SCHEDULE:
    Runs daily. The `tick` task appends one new day of activity, then
    the model retrains on the updated data. This is the automated
    retraining loop that the project is built around.
"""
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

# ── Project location ─────────────────────────────────────────
# The DAG file lives in airflow/dags/, so the project root is two
# levels up. We cd there before every command so relative paths and
# the .env file resolve correctly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Use the project's virtualenv python. Adjust if your venv is elsewhere.
# This ensures Airflow tasks use the same dependencies you installed.
VENV_PYTHON = f'"{PROJECT_ROOT}/.venv/bin/python"'

CD = f'cd "{PROJECT_ROOT}" && set -a && source .env && set +a &&'


# ── Default args applied to every task ───────────────────────
default_args = {
    "owner": "churnguard",
    "retries": 1,                       # retry once on transient failure
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=30),
}


with DAG(
    dag_id="churn_pipeline",
    description="Daily churn model retraining pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",                  # run once per day
    catchup=False,                      # don't backfill missed runs
    tags=["churnguard", "mlops"],
) as dag:

    # 1. Append one new day of activity (simulates fresh data arriving)
    ingest = BashOperator(
        task_id="ingest_data",
        bash_command=f"{CD} {VENV_PYTHON} data/simulate.py tick",
    )

    # 2. Rebuild the feature table from the updated activity log
    features = BashOperator(
        task_id="build_features",
        bash_command=f"{CD} {VENV_PYTHON} features/build_features.py --window 30",
    )

    # 3. Train a new candidate model, log to MLflow, tag as 'staging'
    train = BashOperator(
        task_id="train_model",
        bash_command=f"{CD} {VENV_PYTHON} training/train.py --n-estimators 250 --max-depth 5",
    )

    # 4. Evaluate the candidate; promote to 'production' only if it
    #    clears the quality gate. Won't fail the DAG if it declines to
    #    promote (that's a valid outcome), only on a real error.
    evaluate = BashOperator(
        task_id="evaluate_and_promote",
        bash_command=f"{CD} {VENV_PYTHON} training/evaluate.py --min-auc 0.65",
    )

    # 5. Check for data drift against the training reference.
    #    drift_detector exits 2 on critical drift; we treat that as a
    #    warning, not a DAG failure, so the pipeline still completes.
    drift_check = BashOperator(
        task_id="drift_check",
        bash_command=(
            f"{CD} {VENV_PYTHON} monitoring/drift_detector.py detect "
            f"--current-days 7 || true"   # don't fail the DAG on drift alert
        ),
    )

    # ── Task dependencies (the pipeline order) ───────────────
    ingest >> features >> train >> evaluate >> drift_check
