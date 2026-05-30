"""
evaluate.py · The quality gate. Decides if a "staging" model is good
enough to promote to "production".

Loads the model tagged with the "staging" alias from the MLflow
registry, checks its metrics against a threshold AND against the
current "production" model. Only promotes if it clears the bar.

USAGE:
    python training/evaluate.py
        Evaluate staging model, promote if it qualifies.

    python training/evaluate.py --min-auc 0.90 --min-improvement 0.005
        Custom gates.

NOTE ON ALIASES:
    MLflow deprecated stages (Staging/Production) in 2.9. We use
    ALIASES instead: "staging" points at the candidate, "production"
    points at whatever is live. Promotion = move the "production"
    alias to the candidate version.

PROMOTION RULES:
  1. Candidate AUC must exceed --min-auc (absolute floor).
  2. If a production model exists, candidate must beat it by at
     least --min-improvement (avoids promoting on noise).
"""
import os

import typer
import mlflow
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv
from loguru import logger

load_dotenv()
app = typer.Typer(add_completion=False)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "churn_xgb"


def _version_by_alias(client, alias: str):
    """Return the ModelVersion for an alias, or None if unset."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def _auc(client, run_id: str) -> float:
    return client.get_run(run_id).data.metrics.get("auc_roc", 0.0)


@app.command()
def evaluate(min_auc: float = 0.90, min_improvement: float = 0.005):
    """Evaluate the staging model and move the production alias if it qualifies."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    candidate = _version_by_alias(client, "staging")
    if candidate is None:
        logger.error("No model has the 'staging' alias. Run train.py first.")
        raise typer.Exit(1)

    cand_auc = _auc(client, candidate.run_id)
    logger.info(f"Staging candidate v{candidate.version} AUC = {cand_auc:.4f}")

    # Gate 1: absolute floor
    if cand_auc < min_auc:
        logger.warning(f"AUC {cand_auc:.4f} below floor {min_auc}. NOT promoting.")
        raise typer.Exit(0)

    # Gate 2: must beat current production
    current = _version_by_alias(client, "production")
    if current is not None:
        prod_auc = _auc(client, current.run_id)
        logger.info(f"Current production v{current.version} AUC = {prod_auc:.4f}")
        if cand_auc < prod_auc + min_improvement:
            logger.warning(
                f"Candidate {cand_auc:.4f} doesn't beat production "
                f"{prod_auc:.4f} by {min_improvement}. NOT promoting."
            )
            raise typer.Exit(0)

    # Promote: point the production alias at the candidate version
    client.set_registered_model_alias(MODEL_NAME, "production", candidate.version)
    logger.success(
        f"PROMOTED v{candidate.version} to production (AUC {cand_auc:.4f})"
    )


if __name__ == "__main__":
    app()
