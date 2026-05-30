"""
train.py · Train the churn model and log everything to MLflow.

Reads the `features` table, trains an XGBoost classifier, logs params,
metrics, and the model artifact to MLflow, then registers the run in
the Model Registry under the "Staging" stage.

USAGE:
    python training/train.py
        Train with default hyperparameters.

    python training/train.py --n-estimators 300 --max-depth 6
        Override hyperparameters.

DESIGN NOTES:
- We bundle the FITTED feature encoder from Step 3 INTO the MLflow model
  artifact, so serving loads one self-contained object — no skew.
- Class imbalance (~28% churn) is handled with scale_pos_weight rather
  than SMOTE here: it's simpler, faster, and XGBoost-native.
- We split BEFORE any fitting to avoid data leakage.
"""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import typer
import mlflow
import mlflow.xgboost
from dotenv import load_dotenv
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from db import get_engine  # noqa: E402

load_dotenv()
app = typer.Typer(add_completion=False)

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ENCODER_PATH = ARTIFACT_DIR / "feature_pipeline.joblib"

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "churn_prediction_prod")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

# The feature columns the model trains on (everything except id + label)
FEATURE_COLS = [
    "tenure_months", "avg_monthly_charges", "total_support_tickets",
    "avg_logins_30d", "avg_gb_used",
    "contract_month_to_month", "contract_one_year", "contract_two_year",
    "payment_credit_card", "payment_bank_transfer", "payment_electronic",
    "has_streaming", "has_support_plan",
]


def load_features(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM features", engine)
    if df.empty:
        raise RuntimeError("features table is empty — run build_features.py first")
    # Booleans → ints for XGBoost
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)
    logger.info(f"Loaded {len(df):,} feature rows")
    return df


@app.command()
def train(
    n_estimators: int = 200,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    test_size: float = 0.2,
):
    """Train XGBoost, log to MLflow, register to Staging."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    engine = get_engine()
    df = load_features(engine)

    X = df[FEATURE_COLS]
    y = df["is_churned"].astype(int)

    # Stratified split preserves the churn rate in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    # Handle imbalance: weight the positive (churn) class
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    logger.info(f"Class balance — neg:{neg} pos:{pos} → scale_pos_weight={scale_pos_weight:.2f}")

    with mlflow.start_run() as run:
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "scale_pos_weight": round(scale_pos_weight, 3),
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "random_state": 42,
        }
        mlflow.log_params(params)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("n_features", len(FEATURE_COLS))

        model = xgb.XGBClassifier(**params, use_label_encoder=False)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)], verbose=False)

        # Predictions
        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        metrics = {
            "auc_roc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
        }
        mlflow.log_metrics(metrics)

        logger.info("Test metrics:")
        for k, v in metrics.items():
            logger.info(f"  {k:12s}: {v:.4f}")
        logger.info("\n" + classification_report(y_test, preds,
                     target_names=["retained", "churned"]))

        # Log feature importances as a readable artifact
        importances = pd.Series(
            model.feature_importances_, index=FEATURE_COLS
        ).sort_values(ascending=False)
        imp_path = ARTIFACT_DIR / "feature_importances.csv"
        importances.to_csv(imp_path, header=["importance"])
        mlflow.log_artifact(str(imp_path))
        logger.info(f"Top 3 features: {list(importances.head(3).index)}")

        # Bundle the encoder alongside the model so serving is self-contained
        if ENCODER_PATH.exists():
            mlflow.log_artifact(str(ENCODER_PATH), artifact_path="preprocessing")

        # Register the model to the registry, then tag it with the
        # "staging" alias. MLflow deprecated stages (Staging/Production)
        # in 2.9 in favor of aliases, which are more flexible.
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name="churn_xgb",
        )
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        # The just-registered version is the highest version number
        latest = max(
            int(mv.version)
            for mv in client.search_model_versions("name='churn_xgb'")
        )
        client.set_registered_model_alias("churn_xgb", "staging", latest)
        logger.info(f"Tagged model version {latest} with alias 'staging'")

        # Write metrics to our own DB table too (for the dashboard)
        _record_metrics(engine, run.info.run_id, metrics)

        logger.success(f"Run {run.info.run_id} logged. AUC={metrics['auc_roc']:.4f}")
        return run.info.run_id, metrics


def _record_metrics(engine, run_id, metrics):
    from sqlalchemy import text
    try:
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO model_metrics
                  (run_id, model_version, auc_roc, f1_score, precision, recall, stage)
                VALUES (:run_id, :ver, :auc, :f1, :prec, :rec, 'Staging')
            """), {
                "run_id": run_id, "ver": run_id[:8],
                "auc": metrics["auc_roc"], "f1": metrics["f1"],
                "prec": metrics["precision"], "rec": metrics["recall"],
            })
    except Exception as e:
        logger.warning(f"Could not write to model_metrics table: {e}")


if __name__ == "__main__":
    app()
